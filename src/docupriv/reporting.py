from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from .anonymization import AnonymizationResult
from .detection import DetectionResult
from .ingestion import IngestionResult


class ReportBuilder:
    def build(
        self,
        *,
        source_path: Path,
        input_sha256: str,
        output_sha256: str,
        mode: str,
        token_scope: str,
        ingestion: IngestionResult,
        detection: DetectionResult,
        anonymization: AnonymizationResult,
    ) -> dict[str, object]:
        return {
            "source_file": source_path.name,
            "input_sha256": input_sha256,
            "output_sha256": output_sha256,
            "processed_at_utc": datetime.now(timezone.utc).isoformat(),
            "mode": mode,
            "token_scope": token_scope,
            "ocr_applied": ingestion.ocr_applied,
            "extractor_used": ingestion.extractor_used,
            "extracted_chars": len(ingestion.text),
            "detectors": detection.detectors_used,
            "entity_counts": detection.counts(),
            "replacements_applied": anonymization.replacements,
            "entities": [
                {
                    "label": entity.label,
                    "start": entity.start,
                    "end": entity.end,
                    "confidence": entity.confidence,
                    "source": entity.source,
                }
                for entity in detection.entities
            ],
            "warnings": ingestion.warnings + detection.warnings + anonymization.warnings,
            "errors": [],
        }

