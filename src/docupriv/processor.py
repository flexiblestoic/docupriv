from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .anonymization import Anonymizer, filter_entities_by_type
from .unique_functions import apply_unique_function_rule
from .config import AppConfig
from .detection import DetectedEntity, HybridDetector
from .word_prob_sync import sync_word_probabilities
from .audit_privacy import applied_spans_for_audit, dehydrate as dehydrate_audit, hydrate as hydrate_audit
from .ingestion import IngestionResult, IngestionService
from .markdown import MarkdownEmitter
from .reporting import ReportBuilder
from .types import AnonymizationMode


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


@dataclass
class ProcessOutputs:
    markdown_path: Path
    audit_path: Path
    mapping_path: Path | None = None  # retained for backwards compatibility alias pointing to audit_path if reversible
    debug_json_path: Path | None = None
    debug_md_path: Path | None = None

    @property
    def report_path(self) -> Path:
        return self.audit_path


def _generate_pipeline_debug_markdown(source_name: str, debug_data: dict[str, Any]) -> str:
    lines = [
        f"# Model Pipeline Debug Trace: {source_name}",
        "",
        f"- **Strategy**: `{debug_data.get('strategy', 'unknown')}`",
        f"- **Document Length**: {debug_data.get('document_length', 0):,} characters",
        "",
        "## Summary of Layers",
        "",
        "| Layer | Description | Status / Count |",
        "|---|---|---|",
    ]

    layers = debug_data.get("layers", {})

    for key in ("regex", "camembert", "moderncamembert", "openai_privacy_filter", "openai_ylod", "qwen3", "gliner", "presidio", "spacy"):
        l = layers.get(key)
        if not l:
            continue
        l_title = l.get("title", key)
        l_desc = l.get("desc", "")
        ran = l.get("ran", False) or l.get("enabled", False)
        status = f"✅ {l.get('count', 0)} detected" if ran else "⚪ Not run"
        if l.get("enabled") is False:
            status = "⚪ Disabled"
        lines.append(f"| {l_title} | {l_desc} | {status} |")

    pool = layers.get("ensemble_merged_pool", {})
    lines.append(f"| Pool fusionné | Candidats fusionnés avant consolidation | 📦 {pool.get('count', 0)} unique candidates |")

    fin = layers.get("final_consolidated", {})
    lines.append(f"| Final consolidé | Entités consolidées après fusion et seuils | 🎯 {fin.get('count', 0)} entities |")
    lines.append("")

    for layer_name in ("regex", "camembert", "moderncamembert", "openai_privacy_filter", "openai_ylod", "qwen3", "gliner", "presidio", "spacy"):
        l_info = layers.get(layer_name)
        if not l_info:
            continue
        title = l_info.get("title", layer_name)
        ents = l_info.get("entities", [])
        lines.append(f"## {title}")
        if not l_info.get("ran", True) and not l_info.get("enabled", True):
            lines.append("*Layer was disabled or not executed under current strategy.*")
        elif not ents:
            lines.append("*No entities detected by this layer.*")
        else:
            lines.append("| Text Span | Label | Confidence | Offsets | Source |")
            lines.append("|---|---|---|---|---|")
            for ent in ents:
                txt = ent.get("text", "")
                lbl = ent.get("label", "")
                conf = ent.get("confidence", 0.0)
                st = ent.get("start", 0)
                en = ent.get("end", 0)
                src = ent.get("source", layer_name)
                lines.append(f"| {txt} | {lbl} | {conf:.2f} | [{st}:{en}] | {src} |")
            lines.append("")

    fin_info = layers.get("final_consolidated", {})
    lines.append("## Final Consolidated Entities Applied")
    fin_ents = fin_info.get("entities", [])
    if not fin_ents:
        lines.append("*No entities redacted.*")
    else:
        counts_str = json.dumps(fin_info.get('counts_by_type', {}))
        lines.append(f"Total: **{len(fin_ents)}** entities. Counts by category: {counts_str}")
        lines.append("")
        lines.append("| Final Redacted Span | Label | Confidence | Offsets | Source |")
        lines.append("|---|---|---|---|---|")
        for e in fin_ents:
            clean_text = str(e.get("text", "")).replace("\r", " ").replace("\n", " ").strip()
            lines.append(f"| `{clean_text}` | **{e.get('label')}** | {e.get('confidence', 0):.2f} | [{e.get('start')}:{e.get('end')}] | {e.get('source')} |")
    lines.append("")

    return "\n".join(lines)


def _scrub_pipeline_debug_for_audit(debug_data: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``pipeline_debug`` with raw PII text removed.

    The standalone ``.pipeline_debug.json`` is an explicit debug artifact and
    keeps raw spans. The audit report, however, is a privacy-sensitive log
    surface (design rule: "No raw PII in logs") and must never carry
    raw entity text, so every ``text`` / ``span`` / ``context`` / ``reason``
    field in the embedded debug trace is replaced with ``[SCRUBBED]``.
    """
    scrubbed = copy.deepcopy(debug_data)
    layers = scrubbed.get("layers")
    if not isinstance(layers, dict):
        return scrubbed
    for layer_info in layers.values():
        if not isinstance(layer_info, dict):
            continue
        for ent in layer_info.get("entities", []):
            if isinstance(ent, dict) and "text" in ent:
                ent["text"] = "[SCRUBBED]"
        for dec in layer_info.get("decisions", []):
            if isinstance(dec, dict):
                for key in ("span", "context", "reason"):
                    if key in dec:
                        dec[key] = "[SCRUBBED]"
    return scrubbed


#: Entry-point group through which an extension may supply another detector (``lab`` edition).
DETECTOR_FACTORY_GROUP = "docupriv.detector_factory"


def _extension_detector_factory():
    """The first factory registered under ``DETECTOR_FACTORY_GROUP``, or ``None``."""
    from importlib.metadata import entry_points

    for entry in entry_points(group=DETECTOR_FACTORY_GROUP):
        try:
            return entry.load()
        except Exception as exc:  # noqa: BLE001 - an unusable extension must not stop the app
            print(f"[DocuPriv] detector extension {entry.name!r} unavailable: {type(exc).__name__}")
    return None


def build_detector(config: AppConfig) -> HybridDetector:
    """Build the detector described by ``config``.

    The release edition always uses the production pipeline (``docupriv.detection``). Outside it,
    an installed extension registered under ``DETECTOR_FACTORY_GROUP`` may provide its own
    detector. The desktop bridge preloads one at startup and hands it to ``DocumentProcessor``, so
    both must build it from the same settings.
    """
    from .edition import is_release

    if not is_release():
        factory = _extension_detector_factory()
        if factory is not None:
            return factory(config)
    return HybridDetector(
        enable_regex_safety_net=getattr(config, "enable_regex_safety_net", True),
        enable_span_hygiene=getattr(config, "enable_span_hygiene", True),
        enable_label_propagation=getattr(config, "enable_label_propagation", False),
        auto_mask_threshold=getattr(config, "auto_mask_threshold", 0.50),
        heatmap_threshold=getattr(config, "heatmap_threshold", 0.35),
        reranker_tau=getattr(config, "reranker_tau", 0.5),
        steering_proc_role_alpha=getattr(config, "steering_proc_role_alpha", -2.5),
    )


class DocumentProcessor:
    def __init__(self, config: AppConfig, detector: HybridDetector | None = None) -> None:
        self.config = config
        self.ingestion = IngestionService(config)
        self._non_ocr_ingestion = IngestionService(
            replace(config, use_ocr_fallback=False)
        )

        self._non_ocr_ingestion = IngestionService(
            replace(config, use_ocr_fallback=False)
        )

        self.detector = detector if detector is not None else build_detector(config)

        self.anonymizer = Anonymizer(
            work_dir=Path(config.work_dir),
            token_scope=config.token_scope,
        )
        self.markdown = MarkdownEmitter(write_metadata_block=config.write_metadata_block)
        self.report_builder = ReportBuilder()

    def _require_production_model(self, text: str, detection) -> None:
        """Release edition: refuse a document the production model did not process.

        Without this, a model failure would leave only the regex safety net and still write an
        "anonymized" file. Raising here writes nothing; the bridge reports ``ok: False``.
        """
        from .detection import PRODUCTION_STRATEGY
        from .edition import is_release

        # The release pipeline always runs the production model, whatever strategy a
        # configuration file names.
        strategy = PRODUCTION_STRATEGY
        if not is_release() or not text.strip() or strategy in detection.detectors_used:
            return
        reasons = "; ".join(w for w in detection.warnings if "detector unavailable" in w)
        raise RuntimeError(f"the detection model {strategy} did not run, nothing was written"
                           + (f" ({reasons})" if reasons else ""))

    def process_file(self, source_path: Path | str) -> ProcessOutputs:
        source = Path(source_path).resolve()
        suffix = source.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file extension: {suffix}. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )

        output_dir = self.config.resolve_output_path(relative_to=source.parent)
        output_dir.mkdir(parents=True, exist_ok=True)

        stem = source.stem
        mode = AnonymizationMode(self.config.mode)
        is_reversible = mode == AnonymizationMode.REVERSIBLE
        markdown_suffix = ".anonymized.md" if is_reversible else ".redacted.md"
        markdown_name = f"{stem}{markdown_suffix}"
        markdown_path = output_dir / markdown_name
        audit_path = output_dir / f"{stem}.audit.json"

        ingestion = self.ingestion.ingest(source)
        detection = self.detector.detect(ingestion.text, self.config.language)
        self._require_production_model(ingestion.text, detection)
        ingestion, detection = self._retry_gliner_without_ocr_if_needed(
            source=source,
            ingestion=ingestion,
            detection=detection,
        )

        user_overrides = []
        if audit_path.exists():
            try:
                existing_audit = hydrate_audit(
                    json.loads(audit_path.read_text(encoding="utf-8")),
                    ingestion.text,
                )
                user_overrides = [
                    ov for ov in existing_audit.get("user_overrides", [])
                    if isinstance(ov, dict) and str(ov.get("text", "")).strip()
                ]
            except Exception:
                pass
        # Types the user chose to leave in clear (settings, option A of
        # phase 2: ROLE by default). Explicit "mask" overrides below
        # still win, so a cluster can be masked again from the directory.
        entities = apply_unique_function_rule(ingestion.text, list(detection.entities), self.config.entity_types)
        entities = filter_entities_by_type(entities, self.config.entity_types)
        if user_overrides:
            whitelisted_texts = {ov["text"].lower() for ov in user_overrides if ov.get("type") == "whitelist"}
            entities = [e for e in entities if e.text.lower() not in whitelisted_texts]
            
            for ov in user_overrides:
                if ov.get("type") == "mask" and ov.get("text"):
                    target_str = ov["text"]
                    target_lower = target_str.lower()
                    new_label = ov.get("label", "CUSTOM")
                    
                    matched = False
                    for idx_e, e in enumerate(entities):
                        if e.text.lower() == target_lower:
                            entities[idx_e] = DetectedEntity(
                                label=new_label,
                                start=e.start,
                                end=e.end,
                                text=e.text,
                                confidence=1.0,
                                source="user_override",
                            )
                            matched = True
                            
                    if not matched:
                        start = 0
                        while True:
                            idx = ingestion.text.lower().find(target_lower, start)
                            if idx == -1:
                                break
                            entities.append(
                                DetectedEntity(
                                    label=new_label,
                                    start=idx,
                                    end=idx + len(target_str),
                                    text=ingestion.text[idx : idx + len(target_str)],
                                    confidence=1.0,
                                    source="user_override",
                                )
                            )
                            start = idx + len(target_str)

        transformed = self.anonymizer.apply(
            text=ingestion.text,
            entities=entities,
            mode=self.config.mode,
        )
        markdown_content = self.markdown.emit(
            source_path=source,
            language=self.config.language,
            mode=self.config.mode,
            content=transformed.text,
            entities=entities,
            replacements_applied=transformed.replacements,
        )
        markdown_path.write_text(markdown_content, encoding="utf-8")

        report = self.report_builder.build(
            source_path=source,
            input_sha256=self._sha256(source),
            output_sha256=self._sha256(markdown_path),
            mode=self.config.mode,
            token_scope=self.config.token_scope,
            ingestion=ingestion,
            detection=detection,
            anonymization=transformed,
        )
        report["detected_entities"] = [
            {
                "label": e.label,
                "start": e.start,
                "end": e.end,
                "confidence": e.confidence,
                "source": e.source,
                # Latent classes only (no raw span text: audit must stay
                # PII-free outside word_probabilities SSOT).
                "semantic": getattr(e, "semantic", None),
                # Experimental role head; null unless enabled.
                "role": getattr(e, "role", None),
            }
            for e in detection.entities
        ]
        report["applied_spans"] = applied_spans_for_audit(transformed.spans, entities)
        overridden_texts = {ov.get("text", "").strip().lower() for ov in user_overrides if ov.get("text")}
        report["heatmap_suggestions"] = [
            {
                "label": e.label,
                "start": e.start,
                "end": e.end,
                "text": e.text,
                "confidence": e.confidence,
                "source": e.source,
                "reason": getattr(e, "reason", None) or "doute modèle",
                "pii_confidence": getattr(e, "pii_confidence", None),
            }
            for e in getattr(detection, "heatmap_suggestions", [])
            if e.text.strip().lower() not in overridden_texts
        ]
        report["suspicions"] = [
            {
                "label": e.label,
                "start": e.start,
                "end": e.end,
                "text": e.text,
                "confidence": e.confidence,
                "source": e.source,
                "reason": getattr(e, "reason", None) or "doute modèle",
                "pii_confidence": getattr(e, "pii_confidence", None),
            }
            for e in getattr(detection, "suspicions", [])
            if e.text.strip().lower() not in overridden_texts
        ]
        # SSOT: word_probabilities strictly reconciled against the
        # actually applied entity spans. Never overwrite wp["word"] with
        # "[REDACTED]" — the left pane shows the original document and the
        # masking state is carried by wp["masked"] + lock badge.
        report["word_probabilities"] = sync_word_probabilities(
            getattr(detection, "word_probabilities", []),
            entities,
            ingestion.text,
        )
        report["user_overrides"] = user_overrides

        if is_reversible:
            encrypted_mapping = self.anonymizer.encrypt_mapping(transformed.mapping)
            report["mappings"] = encrypted_mapping
        else:
            report["mappings"] = None

        # Write debug files
        debug_json_path = output_dir / f"{stem}.pipeline_debug.json"
        debug_md_path = output_dir / f"{stem}.pipeline_debug.md"
        pipeline_debug_data = getattr(detection, "pipeline_debug", {})

        if not is_reversible:
            # in irreversible mode no output file may carry raw
            # source text, including the standalone debug artifacts.
            pipeline_debug_data = _scrub_pipeline_debug_for_audit(pipeline_debug_data)

        debug_json_path.write_text(
            json.dumps(pipeline_debug_data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        debug_md_content = _generate_pipeline_debug_markdown(source.name, pipeline_debug_data)
        debug_md_path.write_text(debug_md_content, encoding="utf-8")

        report["pipeline_debug"] = _scrub_pipeline_debug_for_audit(pipeline_debug_data)

        # spans are persisted as offsets, texts are rebuilt from
        # the source on read (see audit_privacy).
        report = dehydrate_audit(report, ingestion.text, self.config.mode)

        audit_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )

        return ProcessOutputs(
            markdown_path=markdown_path,
            audit_path=audit_path,
            mapping_path=audit_path if is_reversible else None,
            debug_json_path=debug_json_path,
            debug_md_path=debug_md_path,
        )

    def _retry_gliner_without_ocr_if_needed(
        self,
        *,
        source: Path,
        ingestion: IngestionResult,
        detection,
    ):
        strategy = self.config.detection_strategy
        if strategy == "llm_only":
            strategy = "gliner_only"
        if strategy != "gliner_only":
            return ingestion, detection
        if not ingestion.ocr_applied:
            return ingestion, detection
        if detection.entities:
            return ingestion, detection

        retry_ingestion = self._non_ocr_ingestion.ingest(source)
        if not retry_ingestion.text.strip():
            return ingestion, detection

        retry_detection = self.detector.detect(
            retry_ingestion.text,
            self.config.language,
        )
        if not retry_detection.entities:
            return ingestion, detection

        merged_warnings = list(ingestion.warnings)
        merged_warnings.extend(retry_ingestion.warnings)
        merged_warnings.append(
            "GLiNER-only retry used non-OCR extraction after empty OCR detection result."
        )
        return (
            IngestionResult(
                text=retry_ingestion.text,
                ocr_applied=retry_ingestion.ocr_applied,
                extractor_used=retry_ingestion.extractor_used,
                warnings=merged_warnings,
            ),
            retry_detection,
        )

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
        return digest.hexdigest()
