from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

from .config import DEFAULT_CONFIG_PATH, AppConfig
from .edition import current_edition, enforce_edition
from .ingestion import IngestionService
from .anonymization import MAPPING_CIPHER_LEGACY, MappingCipher, MappingDecryptionError
from .audit_privacy import applied_spans_for_audit, dehydrate as dehydrate_audit, hydrate as hydrate_audit
from .orchestration import JobOrchestrator
from .processor import SUPPORTED_EXTENSIONS, DocumentProcessor, build_detector
from .paths import resource_root

# Reversible token written by the anonymizer: ``[LABEL_NN]``.
_REVERSIBLE_TOKEN = re.compile(r"\[([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*?)_(\d+)\]")


class UiBridge:
    def __init__(self, config_path: Path | str | AppConfig = DEFAULT_CONFIG_PATH) -> None:
        if isinstance(config_path, AppConfig):
            self._config_path = str(DEFAULT_CONFIG_PATH)
            self.config = config_path
        else:
            self._config_path = str(Path(config_path))
            self.config = AppConfig.load(self._config_path)
            self.config.ensure_directories()
            self._sync_active_project()
            enforce_edition(self.config)
            self.config.save(self._config_path)
        self._processor: DocumentProcessor | None = None
        self._detector: Any = None
        self._start_lazy_model_preloading()

    def _start_lazy_model_preloading(self) -> None:
        import threading
        self._detector_lock = threading.Lock()
        self._detector_generation = 0
        self._preload_thread = threading.Thread(target=self._preload_model, args=(0,), daemon=True)
        self._preload_thread.start()

    def _get_projects_file(self) -> Path:
        work_path = Path(self.config.work_dir)
        if not work_path.is_absolute():
            config_dir = Path(self._config_path).parent.resolve()
            work_path = config_dir / work_path
        return work_path / "projects.json"

    def _sync_active_project(self) -> None:
        projects_file = self._get_projects_file()
        if projects_file.exists():
            try:
                data = json.loads(projects_file.read_text(encoding="utf-8"))
                projects = data.get("projects", [])
                active_proj = next((p for p in projects if p.get("active")), None)
                if active_proj:
                    self.config.input_dir = active_proj.get("input_dir", self.config.input_dir)
                    self.config.output_dir = active_proj.get("output_dir", self.config.output_dir)
                    for key in ["mode", "detection_strategy", "selected_models", "enable_regex_safety_net", "enable_span_hygiene", "enable_label_propagation", "enable_spacy_ner", "gliner_threshold", "gliner2_threshold", "gliner2_model", "language", "auto_mask_threshold", "heatmap_threshold", "steering_role_alpha", "steering_proc_role_alpha", "steering_job_role_alpha", "steering_patronymic_firm_alpha", "steering_public_org_alpha", "steering_firm_size_alpha", "enable_steering_filter", "enable_role_head"]:
                        if key in active_proj:
                            setattr(self.config, key, active_proj[key])
            except Exception as exc:
                print(f"Error syncing active project: {exc}")

    def _preload_model(self, generation: int = 0) -> None:
        try:
            print("[UiBridge] Preloading model on startup...")
            detector = build_detector(self.config)
            # Warm up detector model instantly
            _ = detector.detect("Warmup test entity", "en")
            with self._detector_lock:
                # Settings changed while loading: this detector was built from the old ones.
                if generation != self._detector_generation:
                    print("[UiBridge] Preloaded model discarded: settings changed meanwhile.")
                    return
                self._detector = detector
            print("[UiBridge] Model preloaded successfully.")
        except Exception as exc:
            print(f"[UiBridge] Model preloading warning: {exc}")

    def _preloaded_detector(self) -> Any:
        """Wait for the startup preload, then hand its detector to the processor.

        Without this the processor built a second detector and the model was loaded twice. Returns
        ``None`` when the preload failed or the settings changed since; the processor then builds
        its own detector.
        """
        thread = getattr(self, "_preload_thread", None)
        if thread is not None and thread.is_alive():
            print("[UiBridge] Waiting for the model preload to finish...")
            thread.join()
        return getattr(self, "_detector", None)

    def _invalidate_detector(self) -> None:
        """Drop the processor and the detector after a settings or project change."""
        lock = getattr(self, "_detector_lock", None)
        if lock is None:
            self._processor = None
            self._detector = None
            return
        with lock:
            self._detector_generation += 1
            self._processor = None
            self._detector = None


    def select_folder(self) -> str | None:
        try:
            import webview  # type: ignore

            win = webview.windows[0] if webview.windows else None
            if win is not None:
                dialog_type = getattr(webview, "FOLDER_DIALOG", 20)
                if hasattr(webview, "FileDialog") and hasattr(webview.FileDialog, "FOLDER"):
                    dialog_type = webview.FileDialog.FOLDER
                res = win.create_file_dialog(dialog_type)
                if res and len(res) > 0:
                    return str(res[0])
        except Exception as exc:
            print(f"select_folder error: {exc}")
        return None

    def select_file(self) -> str | None:
        try:
            import webview  # type: ignore

            win = webview.windows[0] if webview.windows else None
            if win is not None:
                dialog_type = getattr(webview, "OPEN_DIALOG", 10)
                if hasattr(webview, "FileDialog") and hasattr(webview.FileDialog, "OPEN"):
                    dialog_type = webview.FileDialog.OPEN

                try:
                    res = win.create_file_dialog(
                        dialog_type,
                        file_types=("PDF files (*.pdf)", "Word files (*.docx)", "All files (*.*)"),
                    )
                except Exception:
                    res = win.create_file_dialog(dialog_type)

                if res and len(res) > 0:
                    return str(res[0])
        except Exception as exc:
            print(f"select_file error: {exc}")
        return None




    def get_config(self) -> dict[str, object]:
        return {
            "input_dir": self.config.input_dir,
            "output_dir": self.config.output_dir,
            "work_dir": self.config.work_dir,
            "mode": self.config.mode,
            "token_scope": self.config.token_scope,
            "language": self.config.language,
            "entity_types": self.config.entity_types,
            "use_ocr_fallback": self.config.use_ocr_fallback,
            "min_pdf_text_chars_for_ocr": self.config.min_pdf_text_chars_for_ocr,
            "enable_spacy_ner": self.config.enable_spacy_ner,
            "enable_regex_safety_net": self.config.enable_regex_safety_net,
            "enable_span_hygiene": getattr(self.config, "enable_span_hygiene", True),
            "enable_label_propagation": getattr(self.config, "enable_label_propagation", False),
            "edition": current_edition(),
            "detection_strategy": self.config.detection_strategy,
            "selected_models": getattr(self.config, "selected_models", ["camembert", "openai"]),

            "openai_model": self.config.openai_model,
            "openai_max_tokens": getattr(self.config, "openai_max_tokens", 4096),
            "openai_token_overlap": getattr(self.config, "openai_token_overlap", 512),
            "openai_single_pass_max_tokens": getattr(self.config, "openai_single_pass_max_tokens", 8192),
            "openai_native_context": getattr(self.config, "openai_native_context", True),
            "gliner_model": self.config.gliner_model,
            "gliner_threshold": self.config.gliner_threshold,
            "gliner2_model": getattr(self.config, "gliner2_model", "fastino/gliner2-privacy-filter-PII-multi"),
            "gliner2_threshold": getattr(self.config, "gliner2_threshold", 0.5),
            "auto_mask_threshold": getattr(self.config, "auto_mask_threshold", 0.50),
            "heatmap_threshold": getattr(self.config, "heatmap_threshold", 0.35),
            "reranker_tau": getattr(self.config, "reranker_tau", 0.5),
            "llm_provider": self.config.llm_provider,
            "llm_model": self.config.llm_model,
            "llm_max_new_tokens": self.config.llm_max_new_tokens,
            "llm_model_path": self.config.llm_model_path,
            "llm_n_ctx": self.config.llm_n_ctx,
            "llm_n_threads": self.config.llm_n_threads,
            "llm_base_url": self.config.llm_base_url,
            "write_metadata_block": self.config.write_metadata_block,
            "steering_role_alpha": float(getattr(self.config, "steering_role_alpha", 0.0)),
            "steering_proc_role_alpha": float(getattr(self.config, "steering_proc_role_alpha", -2.5)),
            "steering_job_role_alpha": float(getattr(self.config, "steering_job_role_alpha", 0.0)),
            "steering_patronymic_firm_alpha": float(getattr(self.config, "steering_patronymic_firm_alpha", 0.0)),
            "steering_public_org_alpha": float(getattr(self.config, "steering_public_org_alpha", 0.0)),
            "steering_firm_size_alpha": float(getattr(self.config, "steering_firm_size_alpha", 0.0)),
            "enable_steering_filter": bool(getattr(self.config, "enable_steering_filter", False)),
            "enable_role_head": bool(getattr(self.config, "enable_role_head", False)),
        }

    def save_config(self, payload: dict[str, object]) -> dict[str, object]:
        for key, value in payload.items():
            if hasattr(self.config, key):
                if key in ("auto_mask_threshold", "heatmap_threshold"):
                    try:
                        value = max(0.0, min(1.0, float(value)))  # type: ignore[arg-type]
                    except (TypeError, ValueError):
                        continue
                elif key in ("steering_role_alpha", "steering_proc_role_alpha", "steering_job_role_alpha", "steering_patronymic_firm_alpha", "steering_public_org_alpha", "steering_firm_size_alpha"):
                    try:
                        value = max(-8.0, min(8.0, float(value)))  # type: ignore[arg-type]
                    except (TypeError, ValueError):
                        continue
                elif key in ("enable_steering_filter", "enable_role_head"):
                    value = bool(value)
                if key == "selected_models" and isinstance(value, list):
                    value = [str(m).strip().lower() for m in value if str(m).strip()]
                setattr(self.config, key, value)
        enforce_edition(self.config)
        self.config.ensure_directories()
        self.config.save(self._config_path)

        projects_file = self._get_projects_file()
        if projects_file.exists():
            try:
                data = json.loads(projects_file.read_text(encoding="utf-8"))
                projects = data.get("projects", [])
                for p in projects:
                    if p.get("active"):
                        p["mode"] = self.config.mode
                        p["detection_strategy"] = self.config.detection_strategy
                        p["selected_models"] = getattr(self.config, "selected_models", ["camembert", "openai"])
                        p["enable_regex_safety_net"] = self.config.enable_regex_safety_net
                        p["enable_label_propagation"] = getattr(self.config, "enable_label_propagation", False)
                        p["enable_spacy_ner"] = self.config.enable_spacy_ner
                        p["gliner_threshold"] = self.config.gliner_threshold
                        p["gliner2_threshold"] = getattr(self.config, "gliner2_threshold", 0.5)
                        p["language"] = self.config.language
                        p["auto_mask_threshold"] = getattr(self.config, "auto_mask_threshold", 0.50)
                        p["heatmap_threshold"] = getattr(self.config, "heatmap_threshold", 0.35)
                        p["reranker_tau"] = getattr(self.config, "reranker_tau", 0.5)
                        p["steering_role_alpha"] = getattr(self.config, "steering_role_alpha", 0.0)
                        p["steering_proc_role_alpha"] = getattr(self.config, "steering_proc_role_alpha", -2.5)
                        p["steering_job_role_alpha"] = getattr(self.config, "steering_job_role_alpha", 0.0)
                        p["steering_patronymic_firm_alpha"] = getattr(self.config, "steering_patronymic_firm_alpha", 0.0)
                        p["steering_public_org_alpha"] = getattr(self.config, "steering_public_org_alpha", 0.0)
                        p["steering_firm_size_alpha"] = getattr(self.config, "steering_firm_size_alpha", 0.0)
                        p["enable_steering_filter"] = getattr(self.config, "enable_steering_filter", False)
                        p["enable_role_head"] = getattr(self.config, "enable_role_head", False)
                projects_file.write_text(json.dumps({"projects": projects}, indent=2), encoding="utf-8")
            except Exception as exc:
                print(f"Error updating active project settings: {exc}")

        self._invalidate_detector()
        return {"ok": True, "config": self.get_config()}

    def process_file(self, source_path: str, clear_existing: bool = True) -> dict[str, object]:
        p = Path(source_path)
        if not p.is_absolute():
            candidate = Path(self.config.input_dir) / p
            if candidate.exists():
                p = candidate
                source_path = str(candidate)
        stem = p.stem
        output_path = Path(self.config.output_dir)

        if clear_existing:
            for ext in [".audit.json", ".anonymized.md", ".redacted.md"]:
                target = output_path / f"{stem}{ext}"
                if target.exists():
                    try:
                        target.unlink()
                    except Exception as exc:
                        print(f"Error unlinking {target}: {exc}")

        print(f"[UiBridge] Processing file: {source_path}")
        print(f"[UiBridge] Active strategy: {self.config.detection_strategy}")
        print(f"[UiBridge] Regex safety net enabled: {self.config.enable_regex_safety_net}")
        try:
            if getattr(self, "_processor", None) is None:
                self._processor = DocumentProcessor(self.config, detector=self._preloaded_detector())
            processor = self._processor
            outputs = processor.process_file(source_path)

            warnings: list[str] = []
            entity_count = 0
            audit_p = Path(outputs.audit_path)
            if audit_p.exists():
                try:
                    audit_data = json.loads(audit_p.read_text(encoding="utf-8"))
                    warnings = audit_data.get("warnings", [])
                    entity_count = len(audit_data.get("detected_entities", []))
                except Exception:
                    pass

            return {
                "ok": True,
                "markdown_path": str(outputs.markdown_path),
                "audit_path": str(outputs.audit_path),
                "report_path": str(outputs.audit_path),
                "mapping_path": str(outputs.mapping_path) if outputs.mapping_path else None,
                "warnings": warnings,
                "entity_count": entity_count,
            }
        except Exception as exc:
            print(f"[UiBridge] Error processing file {source_path}: {exc}")
            return {
                "ok": False,
                "error": str(exc),
            }

    def run_watch_once(self) -> dict[str, object]:

        orchestrator = JobOrchestrator(self.config)
        results = orchestrator.process_pending()
        return {
            "ok": True,
            "results": [
                {
                    "source_path": str(item.source_path),
                    "success": item.success,
                    "message": item.message,
                }
                for item in results
            ],
        }

    def _sanitize_projects(self, raw_projects: list[dict[str, Any]]) -> list[dict[str, Any]]:
        deduped: list[dict[str, Any]] = []
        seen_paths: set[str] = set()

        # Iterate in reverse to keep the most recent entries
        for proj in reversed(raw_projects):
            root = str(Path(proj.get("root_dir", proj.get("input_dir", ""))).resolve())
            if root and root in seen_paths:
                continue
            if root:
                seen_paths.add(root)
            deduped.insert(0, proj)

        if deduped:
            has_active = any(p.get("active") for p in deduped)
            if not has_active:
                deduped[0]["active"] = True

        return deduped

    def list_projects(self) -> dict[str, Any]:
        projects_file = self._get_projects_file()
        if projects_file.exists():
            try:
                data = json.loads(projects_file.read_text(encoding="utf-8"))
                raw_projects = data.get("projects", [])
                sanitized = self._sanitize_projects(raw_projects)
                if len(sanitized) != len(raw_projects):
                    projects_file.parent.mkdir(parents=True, exist_ok=True)
                    projects_file.write_text(json.dumps({"projects": sanitized}, indent=2), encoding="utf-8")
                return {"ok": True, "projects": sanitized}
            except Exception as exc:
                print(f"Error reading projects.json: {exc}")
        
        default_proj = {
            "id": "default",
            "name": "Default Project",
            "input_dir": self.config.input_dir,
            "output_dir": self.config.output_dir,
            "active": True
        }
        return {"ok": True, "projects": [default_proj]}

    def switch_project(self, project_id: str) -> dict[str, Any]:
        projects_file = self._get_projects_file()
        if not projects_file.exists():
            return {"ok": False, "error": "No projects found"}

        try:
            data = json.loads(projects_file.read_text(encoding="utf-8"))
            projects = self._sanitize_projects(data.get("projects", []))
            target = None
            for p in projects:
                if p["id"] == project_id:
                    p["active"] = True
                    target = p
                else:
                    p["active"] = False

            if target is None:
                return {"ok": False, "error": f"Project {project_id} not found"}

            projects_file.parent.mkdir(parents=True, exist_ok=True)
            projects_file.write_text(json.dumps({"projects": projects}, indent=2), encoding="utf-8")
            self.config.input_dir = target["input_dir"]
            self.config.output_dir = target["output_dir"]
            self.config.ensure_directories()
            self.config.save(self._config_path)
            self._invalidate_detector()
            return {"ok": True, "project": target}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def create_project(self, name: str, folder_path: str) -> dict[str, Any]:
        p = Path(folder_path).resolve()
        input_dir = p / "input"
        output_dir = p / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        projects_file = self._get_projects_file()
        projects_file.parent.mkdir(parents=True, exist_ok=True)
        projects = []
        if projects_file.exists():
            try:
                projects = self._sanitize_projects(json.loads(projects_file.read_text(encoding="utf-8")).get("projects", []))
            except Exception:
                pass

        target_root = str(p)
        existing = next((item for item in projects if str(Path(item.get("root_dir", item.get("input_dir", ""))).resolve()) == target_root), None)

        if existing:
            existing["name"] = name
            for item in projects:
                item["active"] = (item["id"] == existing["id"])
            target_proj = existing
        else:
            proj_id = f"proj_{len(projects) + 1}"
            target_proj = {
                "id": proj_id,
                "name": name,
                "root_dir": target_root,
                "input_dir": str(input_dir.resolve()),
                "output_dir": str(output_dir.resolve()),
                "active": True
            }
            for item in projects:
                item["active"] = False
            projects.append(target_proj)

        projects_file.write_text(json.dumps({"projects": projects}, indent=2), encoding="utf-8")
        
        self.config.input_dir = target_proj["input_dir"]
        self.config.output_dir = target_proj["output_dir"]
        self.config.ensure_directories()
        self.config.save(self._config_path)
        self._invalidate_detector()
        
        return {"ok": True, "project": target_proj}

    MAX_DOCUMENT_BYTES = 100 * 1024 * 1024

    def rename_project(self, project_id: str, new_name: str) -> dict[str, Any]:
        """Change a project's display name (the folders on disk are untouched)."""
        name = " ".join(str(new_name or "").split())
        if not name:
            return {"ok": False, "error": "Le nom du projet ne peut pas être vide."}
        if len(name) > 80:
            return {"ok": False, "error": "Le nom du projet est trop long (80 caractères au plus)."}
        projects_file = self._get_projects_file()
        if not projects_file.exists():
            return {"ok": False, "error": "No projects file found"}
        try:
            data = json.loads(projects_file.read_text(encoding="utf-8"))
            projects = self._sanitize_projects(data.get("projects", []))
            target = next((p for p in projects if p["id"] == project_id), None)
            if target is None:
                return {"ok": False, "error": f"Project {project_id} not found"}
            target["name"] = name
            tmp = projects_file.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"projects": projects}, indent=2), encoding="utf-8")
            tmp.replace(projects_file)
            return {"ok": True, "project": target, "projects": projects}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def add_document(self, filename: str, content_b64: str) -> dict[str, Any]:
        """Copy a document chosen in the UI into the active project's input folder.

        Only the base name is kept (no path can be smuggled in), the extension
        must be a supported one, and an existing file is never overwritten.
        """
        name = Path(str(filename or "").replace("\\", "/")).name.strip()
        if not name or name.startswith("."):
            return {"ok": False, "error": "Nom de fichier invalide."}
        suffix = Path(name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            return {"ok": False, "error": f"Format non pris en charge ({suffix or 'sans extension'}). Formats acceptés : {allowed}."}
        try:
            payload = base64.b64decode(str(content_b64 or ""), validate=True)
        except Exception:
            return {"ok": False, "error": "Contenu du fichier illisible."}
        if not payload:
            return {"ok": False, "error": "Le fichier est vide."}
        if len(payload) > self.MAX_DOCUMENT_BYTES:
            return {"ok": False, "error": "Fichier trop volumineux (100 Mo au plus)."}
        input_dir = Path(self.config.input_dir)
        input_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(name).stem
        target = input_dir / name
        counter = 2
        while target.exists():
            target = input_dir / f"{stem} ({counter}){suffix}"
            counter += 1
        target.write_bytes(payload)
        return {"ok": True, "filename": target.name}

    def delete_project(self, project_id: str) -> dict[str, Any]:
        projects_file = self._get_projects_file()
        if not projects_file.exists():
            return {"ok": False, "error": "No projects file found"}

        try:
            data = json.loads(projects_file.read_text(encoding="utf-8"))
            projects = self._sanitize_projects(data.get("projects", []))
            target = next((p for p in projects if p["id"] == project_id), None)
            if not target:
                return {"ok": False, "error": f"Project {project_id} not found"}

            was_active = target.get("active", False)
            projects = [p for p in projects if p["id"] != project_id]

            if was_active and projects:
                projects[0]["active"] = True
                self.config.input_dir = projects[0]["input_dir"]
                self.config.output_dir = projects[0]["output_dir"]
                self.config.ensure_directories()
                self.config.save(self._config_path)

            projects_file.parent.mkdir(parents=True, exist_ok=True)
            projects_file.write_text(json.dumps({"projects": projects}, indent=2), encoding="utf-8")

            return {"ok": True, "projects": projects}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def list_input_files(self) -> dict[str, Any]:
        input_path = Path(self.config.input_dir)
        output_path = Path(self.config.output_dir)
        if not input_path.exists():
            return {"ok": True, "files": []}
            
        files_info = []
        for file_p in input_path.iterdir():
            if file_p.is_file() and file_p.suffix.lower() in SUPPORTED_EXTENSIONS:
                stem = file_p.stem
                audit_file = output_path / f"{stem}.audit.json"
                anon_file = output_path / f"{stem}.anonymized.md"
                redact_file = output_path / f"{stem}.redacted.md"
                
                status = "Pending"
                stats = None
                if (anon_file.exists() or redact_file.exists()) and audit_file.exists():
                    status = "Anonymized"
                    try:
                        audit_data = json.loads(audit_file.read_text(encoding="utf-8"))
                        stats = audit_data.get("entities_detected", {})
                    except Exception:
                        pass
                
                files_info.append({
                    "name": file_p.name,
                    "path": str(file_p.resolve()),
                    "size": file_p.stat().st_size,
                    "status": status,
                    "stats": stats
                })
        return {"ok": True, "files": files_info}

    def _repo_root(self) -> Path:
        return resource_root()

    def _decrypt_mappings(self, audit_data: dict[str, Any], audit_path: Path | None = None) -> dict[str, str]:
        """Read a document's mapping table with the first key that opens it.

        A table in the legacy ``xor-stream-v1`` format is rewritten as AES-GCM
        when ``audit_path`` is given (temporary file, then rename).
        """
        mappings = audit_data.get("mappings")
        if not isinstance(mappings, dict) or "payload_b64" not in mappings or "nonce_b64" not in mappings:
            return {}
        key_candidates: list[Path] = []
        if getattr(self.config, "output_dir", None):
            key_candidates.append(Path(self.config.output_dir) / "mapping.key")
        if hasattr(self.config, "work_dir") and self.config.work_dir:
            key_candidates.append(Path(self.config.work_dir) / "mapping.key")
        repo_root = self._repo_root()
        key_candidates.extend([
            repo_root / ".docupriv" / "mapping.key",
            repo_root / ".docupriv" / "keys" / "mapping.key",
            repo_root / "projects" / "LegalCase2026" / "mapping.key",
            repo_root / "projects" / "LegalCase2026" / "output" / "mapping.key",
        ])
        for p in key_candidates:
            if not p.exists():
                continue
            try:
                key_bytes = p.read_bytes()
                decrypted = MappingCipher.decrypt_with_key(key_bytes, mappings)
            except MappingDecryptionError:
                continue
            if mappings.get("cipher", MAPPING_CIPHER_LEGACY) == MAPPING_CIPHER_LEGACY and audit_path is not None:
                self._upgrade_mapping_file(audit_path, audit_data, decrypted, key_bytes)
            return decrypted
        return {}

    @staticmethod
    def _upgrade_mapping_file(audit_path: Path, audit_data: dict[str, Any], table: dict[str, str], key: bytes) -> None:
        """Best effort: never leave the audit file unreadable."""
        try:
            upgraded = dict(audit_data)
            cipher = MappingCipher.__new__(MappingCipher)
            cipher.key_path, cipher.key = None, key
            upgraded["mappings"] = cipher.encrypt_mapping(table)
            tmp = audit_path.with_suffix(audit_path.suffix + ".tmp")
            tmp.write_text(json.dumps(upgraded, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(audit_path)
        except Exception:
            pass

    def get_document_details(self, filename: str) -> dict[str, Any]:
        input_path = Path(self.config.input_dir) / filename
        output_path = Path(self.config.output_dir)
        stem = input_path.stem
        
        original_text = self._reingest_original_text(filename)

        audit_file = output_path / f"{stem}.audit.json"
        anon_file = output_path / f"{stem}.anonymized.md"
        redact_file = output_path / f"{stem}.redacted.md"
        debug_json_file = output_path / f"{stem}.pipeline_debug.json"
        debug_md_file = output_path / f"{stem}.pipeline_debug.md"
        
        audit_data = {}
        if audit_file.exists():
            try:
                audit_data = json.loads(audit_file.read_text(encoding="utf-8"))
            except Exception:
                pass

        # Show (and export) the file produced by the latest run: after a mode
        # switch both outputs may exist, and the stale one must not win.
        latest_mode = str(audit_data.get("mode") or self.config.mode)
        preferred = redact_file if latest_mode == "irreversible" else anon_file
        fallback = anon_file if preferred is redact_file else redact_file
        target_output = preferred if preferred.exists() else fallback
        output_text = ""
        output_name = ""
        if target_output.exists():
            output_text = target_output.read_text(encoding="utf-8")
            output_name = target_output.name

        pipeline_debug = audit_data.get("pipeline_debug", {})
        if not pipeline_debug and debug_json_file.exists():
            try:
                pipeline_debug = json.loads(debug_json_file.read_text(encoding="utf-8"))
            except Exception:
                pass

        pipeline_debug_md = ""
        if debug_md_file.exists():
            try:
                pipeline_debug_md = debug_md_file.read_text(encoding="utf-8")
            except Exception:
                pass
                
        auto_mask_thr = float(getattr(self.config, "auto_mask_threshold", 0.50))
        heatmap_thr = float(getattr(self.config, "heatmap_threshold", 0.35))
        # texts are stored as offsets; rebuild them in memory only.
        audit_data = hydrate_audit(audit_data, original_text, self._decrypt_mappings(audit_data, audit_file))
        raw_suggestions = audit_data.get("heatmap_suggestions", [])
        filtered_suggestions = [
            s for s in raw_suggestions
            if heatmap_thr <= float(s.get("confidence", 0.0)) < auto_mask_thr
        ]

        decrypted_mappings = self._decrypt_mappings(audit_data)
        if decrypted_mappings:
            audit_data["decrypted_mappings"] = decrypted_mappings
            audit_data["replacements"] = [
                {"original": orig, "replacement": tok, "label": tok.strip("[]").split("_")[0]}
                for tok, orig in decrypted_mappings.items()
            ]

        return {
            "ok": True,
            "filename": filename,
            "original_text": original_text,
            "anonymized_content": output_text,
            "output_filename": output_name,
            "output_mode": latest_mode if output_name else "",
            "audit": audit_data,
            "heatmap_suggestions": filtered_suggestions,
            "suspicions": audit_data.get("suspicions", []),
            "word_probabilities": audit_data.get("word_probabilities", []),
            "pipeline_debug": pipeline_debug,
            "pipeline_debug_md": pipeline_debug_md,
            "clusters": self._clusters_with_status(filename),
        }


    def export_definitive(self, filename: str) -> dict[str, Any]:
        """Return the irreversible ("definitive") version of the produced file. phase 2: irreversible becomes an export choice. Every
        reversible token (``[PERSON_01]``) is replaced by its category
        (``[REDACTED:PERSON]``), so the exported text cannot be linked back
        to the correspondence table. Nothing is written to disk: the working
        version and its encrypted table stay unchanged on this machine.
        """
        details = self.get_document_details(filename)
        text = str(details.get("anonymized_content") or "")
        if not text:
            return {"ok": False, "error": "Aucun fichier produit : lancez d'abord l'anonymisation."}
        stem = Path(filename).stem
        result = {"ok": True, "filename": f"{stem}.redacted.md"}
        if details.get("output_mode") == "irreversible":
            return {**result, "text": text}

        mapping = (details.get("audit") or {}).get("decrypted_mappings") or {}
        for token in sorted(mapping, key=len, reverse=True):
            label = token.strip("[]").rsplit("_", 1)[0] or "CUSTOM"
            text = text.replace(token, f"[REDACTED:{label}]")
        # Sweep tokens absent from the table (e.g. unreadable table): same format.
        text = _REVERSIBLE_TOKEN.sub(lambda m: f"[REDACTED:{m.group(1)}]", text)
        return {**result, "text": text}

    def get_pipeline_debug(self, filename: str) -> dict[str, Any]:
        output_path = Path(self.config.output_dir)
        stem = Path(filename).stem
        debug_json_file = output_path / f"{stem}.pipeline_debug.json"
        debug_md_file = output_path / f"{stem}.pipeline_debug.md"
        audit_file = output_path / f"{stem}.audit.json"

        debug_data: dict[str, Any] = {}
        if debug_json_file.exists():
            try:
                debug_data = json.loads(debug_json_file.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"[UiBridge] Error reading {debug_json_file}: {exc}")
        elif audit_file.exists():
            try:
                audit_data = json.loads(audit_file.read_text(encoding="utf-8"))
                debug_data = audit_data.get("pipeline_debug", {})
            except Exception:
                pass

        md_content = ""
        if debug_md_file.exists():
            try:
                md_content = debug_md_file.read_text(encoding="utf-8")
            except Exception:
                pass

        return {
            "ok": True,
            "filename": filename,
            "pipeline_debug": debug_data,
            "pipeline_debug_md": md_content,
        }

    def _reingest_original_text(self, filename: str) -> str:
        source_path = Path(self.config.input_dir) / filename
        if not source_path.exists():
            return ""
        try:
            stat = source_path.stat()
            service = getattr(self, "ingestion_service", None) or IngestionService(self.config)
            key = (str(source_path.resolve()), stat.st_mtime_ns, stat.st_size, id(service),
                   getattr(self.config, "use_ocr_fallback", None))
            cached = getattr(self, "_source_text_cache", None)
            if cached and cached[0] == key:
                return cached[1]
            text = service.ingest(source_path).text
            self._source_text_cache = (key, text)
            return text
        except Exception as exc:
            print(f"[UiBridge] Failed to re-ingest original text for {filename}: {exc}")
            return ""

    def _write_audit(self, audit_file: Path, audit_data: dict[str, Any], filename: str) -> None:
        """Persist the audit report with span texts replaced by offsets."""
        safe = dehydrate_audit(audit_data, self._reingest_original_text(filename), self.config.mode)
        audit_file.parent.mkdir(parents=True, exist_ok=True)
        audit_file.write_text(json.dumps(safe, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    def _reapply_overrides_fast(self, filename: str) -> None:
        output_path = Path(self.config.output_dir)
        stem = Path(filename).stem
        audit_file = output_path / f"{stem}.audit.json"
        
        if not audit_file.exists():
            return
            
        try:
            original_text = self._reingest_original_text(filename)
            if not original_text:
                return
            audit_data = hydrate_audit(
                json.loads(audit_file.read_text(encoding="utf-8")), original_text
            )

            raw_entities = audit_data.get("detected_entities")
            if not raw_entities:
                raw_entities = [e for e in audit_data.get("entities", []) if e.get("source") != "user_override"]
                audit_data["detected_entities"] = raw_entities

            from .detection import DetectedEntity
            from .anonymization import Anonymizer
            from .markdown import MarkdownEmitter
            from .types import AnonymizationMode

            entities = [
                DetectedEntity(
                    label=e["label"],
                    start=e["start"],
                    end=e["end"],
                    text=original_text[e["start"]:e["end"]],
                    confidence=e.get("confidence", 1.0),
                    source=e.get("source", "detector"),
                    semantic=e.get("semantic"),
                    role=e.get("role"),
                )
                for e in raw_entities
            ]

            from .anonymization import filter_entities_by_type
            from .unique_functions import apply_unique_function_rule

            entities = apply_unique_function_rule(original_text, entities, self.config.entity_types)
            entities = filter_entities_by_type(entities, self.config.entity_types)

            user_overrides = audit_data.get("user_overrides", [])
            if user_overrides:
                whitelisted_texts = []
                replacements = audit_data.get("replacements_applied", [])
                if not isinstance(replacements, list):
                    replacements = []
                for ov in user_overrides:
                    if ov.get("type") == "whitelist" and ov.get("text"):
                        w_raw = ov["text"].strip()
                        if w_raw:
                            whitelisted_texts.append(w_raw.lower())
                            w_clean = w_raw.strip("[] ").lower()
                            for item in replacements:
                                if isinstance(item, dict):
                                    tok = str(item.get("token") or item.get("target") or item.get("replacement") or "").strip("[] ").lower()
                                    orig = item.get("original") or item.get("text")
                                    if orig and (tok == w_clean or w_clean in tok or tok in w_clean):
                                        if orig.lower() not in whitelisted_texts:
                                            whitelisted_texts.append(orig.lower())

                def is_whitelisted(txt: str) -> bool:
                    t_norm = txt.strip().lower()
                    t_compact = t_norm.replace(" ", "")
                    if not t_compact:
                        return False
                    for w in whitelisted_texts:
                        w_norm = w.strip().lower()
                        w_compact = w_norm.replace(" ", "")
                        if not w_compact:
                            continue
                        if w_norm in t_norm or t_norm in w_norm or w_compact in t_compact or t_compact in w_compact:
                            return True
                    return False

                entities = [e for e in entities if not is_whitelisted(e.text)]
                
                for ov in user_overrides:
                    if ov.get("type") == "mask" and ov.get("text"):
                        target_str = ov["text"]
                        if is_whitelisted(target_str):
                            continue
                        target_lower = target_str.strip().lower()
                        if not target_lower:
                            continue
                        new_label = ov.get("label", "CUSTOM")

                        for idx_e, e in enumerate(entities):
                            if e.text.lower() == target_lower or target_lower in e.text.lower():
                                entities[idx_e] = DetectedEntity(
                                    label=new_label,
                                    start=e.start,
                                    end=e.end,
                                    text=e.text,
                                    confidence=1.0,
                                    source="user_override",
                                )

                        # document-wide boundary-safe propagation —
                        # cover every occurrence of the term, not just the
                        # spans the detector happened to catch.
                        from .clustering import find_all_occurrences

                        covered = {(e.start, e.end) for e in entities}
                        for span_start, span_end in find_all_occurrences(original_text, target_str):
                            if (span_start, span_end) in covered:
                                continue
                            entities.append(
                                DetectedEntity(
                                    label=new_label,
                                    start=span_start,
                                    end=span_end,
                                    text=original_text[span_start:span_end],
                                    confidence=1.0,
                                    source="user_override",
                                )
                            )
                            covered.add((span_start, span_end))

            anonymizer = Anonymizer(
                work_dir=Path(self.config.work_dir),
                token_scope=self.config.token_scope,
            )
            mode = AnonymizationMode(self.config.mode)
            is_reversible = mode == AnonymizationMode.REVERSIBLE

            sorted_entities = anonymizer._select_non_overlapping(entities)

            transformed = anonymizer.apply(
                text=original_text,
                entities=sorted_entities,
                mode=self.config.mode,
            )

            markdown_emitter = MarkdownEmitter(write_metadata_block=self.config.write_metadata_block)
            source_path = Path(self.config.input_dir) / filename
            markdown_content = markdown_emitter.emit(
                source_path=source_path,
                language=self.config.language,
                mode=self.config.mode,
                content=transformed.text,
                entities=sorted_entities,
                replacements_applied=transformed.replacements,
            )

            markdown_name = f"{stem}.anonymized.md" if is_reversible else f"{stem}.redacted.md"
            markdown_path = output_path / markdown_name
            markdown_path.write_text(markdown_content, encoding="utf-8")

            audit_data["entities"] = [
                {
                    "label": e.label,
                    "start": e.start,
                    "end": e.end,
                    "confidence": e.confidence,
                    "source": e.source,
                    "semantic": getattr(e, "semantic", None),
                    "role": getattr(e, "role", None),
                }
                for e in sorted_entities
            ]
            
            replacements_list = []
            semantic_by_original = {}
            role_by_original = {}
            for e in sorted_entities:
                if getattr(e, "semantic", None):
                    semantic_by_original.setdefault(e.text, e.semantic)
                if getattr(e, "role", None):
                    role_by_original.setdefault(e.text, e.role)
            if transformed.mapping:
                for token, original in transformed.mapping.items():
                    replacements_list.append({
                        "original": original,
                        "token": token,
                        "target": token,
                        "semantic": semantic_by_original.get(original),
                        "role": role_by_original.get(original),
                    })
            else:
                for e in sorted_entities:
                    replacements_list.append({
                        "original": e.text,
                        "start": e.start,
                        "end": e.end,
                        "token": f"[REDACTED:{e.label}]",
                        "target": f"[REDACTED:{e.label}]",
                        "label": e.label,
                        "semantic": getattr(e, "semantic", None),
                        "role": getattr(e, "role", None),
                    })
            audit_data["replacements_applied"] = replacements_list
            audit_data["applied_spans"] = applied_spans_for_audit(transformed.spans, sorted_entities)

            if is_reversible:
                audit_data["mappings"] = anonymizer.encrypt_mapping(transformed.mapping)
            else:
                audit_data["mappings"] = None

            if "heatmap_suggestions" in audit_data and isinstance(audit_data["heatmap_suggestions"], list):
                overridden_texts = {ov.get("text", "").strip().lower() for ov in user_overrides if ov.get("text")}
                audit_data["heatmap_suggestions"] = [
                    s for s in audit_data["heatmap_suggestions"]
                    if str(s.get("text", "")).strip().lower() not in overridden_texts
                ]
            if "suspicions" in audit_data and isinstance(audit_data["suspicions"], list):
                audit_data["suspicions"] = [
                    s for s in audit_data["suspicions"]
                    if str(s.get("text", "")).strip().lower() not in overridden_texts
                ]

            # SSOT: re-synchronize word_probabilities against the
            # actually applied spans whenever overrides change, so the left
            # pane lock badges agree 100% with the right pane output.
            from .word_prob_sync import sync_word_probabilities as _sync_wps

            audit_data["word_probabilities"] = _sync_wps(
                audit_data.get("word_probabilities", []),
                sorted_entities,
                original_text,
            )

            self._write_audit(audit_file, audit_data, filename)
        except Exception as exc:
            print(f"[_reapply_overrides_fast] error for {filename}: {exc}")

    def add_custom_override(self, filename: str, override_type: str, text: str, label: str = "CUSTOM") -> dict[str, Any]:
        output_path = Path(self.config.output_dir)
        stem = Path(filename).stem
        audit_file = output_path / f"{stem}.audit.json"
        
        audit_file, audit_data = self._read_audit_file(filename)
        overrides = audit_data.get("user_overrides", [])
        # Remove any existing conflicting overrides for the same text
        overrides = [ov for ov in overrides if ov.get("text", "").lower() != text.lower()]
        new_override = {
            "type": override_type,  # "mask" or "whitelist"
            "text": text,
            "label": label
        }
        overrides.append(new_override)
        audit_data["user_overrides"] = overrides
        
        self._write_audit(audit_file, audit_data, filename)
        
        # Trigger fast in-memory re-anonymization without model reloading
        self._reapply_overrides_fast(filename)

        return self.get_document_details(filename)

    def remove_custom_override(self, filename: str, text: str) -> dict[str, Any]:
        output_path = Path(self.config.output_dir)
        stem = Path(filename).stem
        audit_file = output_path / f"{stem}.audit.json"
        
        audit_file, audit_data = self._read_audit_file(filename)
        texts_to_whitelist = [text]
        replacements = audit_data.get("replacements_applied", [])
        if isinstance(replacements, list):
            clean_target = text.strip("[] ").lower()
            for item in replacements:
                if isinstance(item, dict):
                    tok = str(item.get("token") or item.get("target") or item.get("replacement") or "").strip("[] ").lower()
                    orig = item.get("original") or item.get("text")
                    if orig and (tok == clean_target or clean_target in tok or tok in clean_target):
                        if orig not in texts_to_whitelist:
                            texts_to_whitelist.append(orig)

        overrides = audit_data.get("user_overrides", [])
        for w_txt in texts_to_whitelist:
            w_lower = w_txt.strip().lower()
            overrides = [
                ov for ov in overrides
                if not (ov.get("type") == "mask" and (w_lower in ov.get("text", "").lower() or ov.get("text", "").lower() in w_lower))
            ]
            overrides.append({
                "type": "whitelist",
                "text": w_txt,
                "label": "WHITELIST"
            })

        audit_data["user_overrides"] = overrides
        
        self._write_audit(audit_file, audit_data, filename)
        
        # Trigger fast in-memory re-anonymization without model reloading
        self._reapply_overrides_fast(filename)

        return self.get_document_details(filename)

    # --- entity clusters & document-wide propagation -----------

    def _read_audit_file(self, filename: str) -> tuple[Path, dict[str, Any]]:
        output_path = Path(self.config.output_dir)
        stem = Path(filename).stem
        audit_file = output_path / f"{stem}.audit.json"
        audit_data: dict[str, Any] = {}
        if audit_file.exists():
            try:
                audit_data = json.loads(audit_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        if audit_data:
            audit_data = hydrate_audit(
                audit_data,
                self._reingest_original_text(filename),
                self._decrypt_mappings(audit_data),
            )
        return audit_file, audit_data

    def _entities_for_clustering(self, filename: str) -> list[dict[str, Any]]:
        """Detector spans (text resolved from source) + manual overrides."""
        _, audit_data = self._read_audit_file(filename)
        raw = audit_data.get("detected_entities") or []
        original_text = self._reingest_original_text(filename)
        records: list[dict[str, Any]] = []
        for e in raw:
            if not isinstance(e, dict):
                continue
            try:
                start, end = int(e.get("start", 0) or 0), int(e.get("end", 0) or 0)
            except (TypeError, ValueError):
                continue
            text = str(e.get("text", "") or "")
            if not text and original_text and 0 <= start < end <= len(original_text):
                text = original_text[start:end]
            if not text.strip():
                continue
            records.append({
                "text": text,
                "label": str(e.get("label", "CUSTOM")),
                "start": start,
                "end": end,
                "confidence": float(e.get("confidence", 1.0) or 0.0),
                "source": str(e.get("source", "detector")),
                "role": e.get("role") if isinstance(e.get("role"), dict) else None,
            })
        seen = {(r["label"].upper(), r["text"].strip().lower()) for r in records}
        for ov in audit_data.get("user_overrides", []) or []:
            if not isinstance(ov, dict) or not str(ov.get("text", "")).strip():
                continue
            key = (str(ov.get("label", "CUSTOM")).upper(), str(ov["text"]).strip().lower())
            if key in seen:
                continue
            seen.add(key)
            records.append({
                "text": str(ov["text"]).strip(),
                "label": str(ov.get("label", "CUSTOM")),
                "start": 0,
                "end": 0,
                "confidence": 1.0,
                "source": "user_override",
            })
        return records

    def _clusters_with_status(self, filename: str) -> list[dict[str, Any]]:
        try:
            from .clustering import cluster_entities
        except Exception as exc:
            print(f"[UiBridge] clustering unavailable: {exc}")
            return []
        try:
            _, audit_data = self._read_audit_file(filename)
            clusters = cluster_entities(self._entities_for_clustering(filename))
            whitelisted = {
                str(ov.get("text", "")).strip().lower()
                for ov in audit_data.get("user_overrides", []) or []
                if isinstance(ov, dict) and ov.get("type") == "whitelist" and str(ov.get("text", "")).strip()
            }
            masked = {
                str(ov.get("text", "")).strip().lower()
                for ov in audit_data.get("user_overrides", []) or []
                if isinstance(ov, dict) and ov.get("type") == "mask" and str(ov.get("text", "")).strip()
            }
            from .anonymization import type_left_in_clear

            def in_clear(variant: dict[str, Any]) -> bool:
                text = str(variant.get("text", "")).strip().lower()
                if text in whitelisted:
                    return True
                # Type left in clear in the settings, unless masked again.
                return text not in masked and type_left_in_clear(
                    str(variant.get("label", "")), self.config.entity_types
                )

            for cluster in clusters:
                variants = cluster.get("variants", [])
                if not variants:
                    cluster["status"] = "active"
                    continue
                ignored = sum(1 for v in variants if in_clear(v))
                if ignored >= len(variants):
                    cluster["status"] = "ignored"
                elif ignored > 0:
                    cluster["status"] = "partial"
                else:
                    cluster["status"] = "active"
            return clusters
        except Exception as exc:
            print(f"[UiBridge] _clusters_with_status error for {filename}: {exc}")
            return []

    def get_entity_clusters(self, filename: str) -> dict[str, Any]:
        """Return variant clusters for the Entity Directory (center pane)."""
        try:
            return {"ok": True, "filename": filename,
                    "clusters": self._clusters_with_status(filename)}
        except Exception as exc:
            return {"ok": False, "filename": filename, "error": str(exc)}

    def toggle_cluster(self, filename: str, cluster_key: str, action: str) -> dict[str, Any]:
        """Bulk mask/ignore every variant of a cluster, document-wide.

        ``action``: "mask" (aliases: "masquer", "hide") or "ignore"
        (aliases: "ignorer", "whitelist", "show"). Each variant text is
        stored as an override and re-applied with boundary-safe
        propagation, so all occurrences across the document follow.
        """
        from .clustering import build_toggle_overrides

        norm_action = (action or "").strip().lower()
        if norm_action in ("masquer", "hide", "show_masked", "mask"):
            norm_action = "mask"
        elif norm_action in ("ignorer", "whitelist", "show", "unmask", "ignore"):
            norm_action = "ignore"
        else:
            return {"ok": False, "error": f"Unknown cluster action: {action!r}"}

        clusters = self._clusters_with_status(filename)
        target = next((c for c in clusters if c.get("key") == cluster_key), None)
        if target is None:
            return {"ok": False, "error": f"Cluster {cluster_key!r} not found"}

        new_overrides = build_toggle_overrides(target, action=norm_action)
        new_texts = {ov["text"].strip().lower() for ov in new_overrides}

        audit_file, audit_data = self._read_audit_file(filename)
        overrides = [ov for ov in audit_data.get("user_overrides", []) or []
                     if not (isinstance(ov, dict)
                             and str(ov.get("text", "")).strip().lower() in new_texts)]
        overrides.extend(new_overrides)
        audit_data["user_overrides"] = overrides
        try:
            self._write_audit(audit_file, audit_data, filename)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

        self._reapply_overrides_fast(filename)
        details = self.get_document_details(filename)
        details["toggled_cluster"] = cluster_key
        details["toggled_action"] = norm_action
        return details

    def add_manual_selection(self, filename: str, text: str, label: str = "CUSTOM") -> dict[str, Any]:
        """Mask an arbitrary user-selected span, propagated document-wide."""
        cleaned = (text or "").strip()
        if not cleaned:
            return {"ok": False, "error": "Empty selection: nothing to mask"}
        return self.add_custom_override(filename, "mask", cleaned, label or "CUSTOM")

    def get_llm_runtime_status(self) -> dict[str, Any]:
        try:
            import gliner  # type: ignore

            _ = gliner
        except Exception as exc:
            return {
                "provider": "gliner",
                "ready": False,
                "reason": f"gliner missing: {exc}",
            }
        return {
            "provider": "gliner",
            "ready": True,
            "reason": "ready (model download occurs on first use)",
        }


