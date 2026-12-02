from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .types import AnonymizationMode, EntityType, Language, TokenScope


DEFAULT_CONFIG_PATH = Path("docupriv.config.json")


def get_documents_dir(subfolder: str) -> str:
    docs = Path.home() / "Documents"
    return str(docs / subfolder)


@dataclass(slots=True)
class AppConfig:
    input_dir: str = field(default_factory=lambda: get_documents_dir("input"))
    output_dir: str = field(default_factory=lambda: get_documents_dir("output"))
    work_dir: str = ".docupriv"
    mode: str = AnonymizationMode.REVERSIBLE.value
    token_scope: str = TokenScope.DOCUMENT.value
    language: str = Language.AUTO.value
    # Entity types that are masked. ROLE (functions such as "Gérant") is left
    # in clear by default so the LLM keeps "who does what" without identities
    # (roles stay in clear); names and companies stay masked.
    entity_types: list[str] = field(
        default_factory=lambda: [
            entity.value for entity in EntityType if entity is not EntityType.ROLE
        ]
    )
    use_ocr_fallback: bool = True
    min_pdf_text_chars_for_ocr: int = 20
    enable_spacy_ner: bool = True
    enable_regex_safety_net: bool = True
    enable_span_hygiene: bool = True
    enable_label_propagation: bool = False
    detection_strategy: str = "qwen3_bi_0.6b_v9_long"
    selected_models: list[str] = field(
        default_factory=lambda: ["camembert", "openai"]
    )

    gliner_model: str = "urchade/gliner_multi-v2.1"
    gliner_threshold: float = 0.4
    gliner2_model: str = "fastino/gliner2-privacy-filter-PII-multi"
    gliner2_threshold: float = 0.5
    auto_mask_threshold: float = 0.50
    heatmap_threshold: float = 0.35
    reranker_tau: float = 0.5
    openai_model: str = "openai/privacy-filter"
    openai_max_tokens: int = 4096
    openai_token_overlap: int = 512
    openai_single_pass_max_tokens: int = 8192
    openai_native_context: bool = True
    llm_provider: str = "hf_transformers"

    llm_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    llm_max_new_tokens: int = 256
    llm_model_path: str = "models/qwen3-0.6b.gguf"
    llm_n_ctx: int = 4096
    llm_n_threads: int = 4
    llm_base_url: str = "http://127.0.0.1:11434"
    write_metadata_block: bool = True
    steering_role_alpha: float = 0.0
    steering_proc_role_alpha: float = -2.5
    steering_job_role_alpha: float = 0.0
    steering_patronymic_firm_alpha: float = 0.0
    steering_public_org_alpha: float = 0.0
    steering_firm_size_alpha: float = 0.0
    enable_steering_filter: bool = False
    # experimental role head (layer 12 of qwen3_bi_0.6b_v9_long).
    # Off by default; only annotates entities, never changes masking.
    enable_role_head: bool = False

    def __post_init__(self) -> None:
        # thresholds are user-selectable 0-100%; clamp so stale or
        # hand-edited configs cannot break tiering (heatmap <= auto assumed).
        for attr in ("auto_mask_threshold", "heatmap_threshold"):
            try:
                value = float(getattr(self, attr))
            except (TypeError, ValueError):
                value = 0.50 if attr == "auto_mask_threshold" else 0.35
            object.__setattr__(self, attr, max(0.0, min(1.0, value)))

        models = getattr(self, "selected_models", None)
        if not isinstance(models, list) or not models:
            object.__setattr__(self, "selected_models", ["camembert", "openai"])
        else:
            cleaned = [str(m).strip().lower() for m in models if str(m).strip()]
            object.__setattr__(self, "selected_models", cleaned or ["camembert", "openai"])

    @classmethod
    def load(cls, path: Path | str = DEFAULT_CONFIG_PATH) -> "AppConfig":
        config_path = Path(path)
        if not config_path.exists():
            return cls()
        try:
            with config_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            valid_keys = {f for f in cls.__dataclass_fields__}
            filtered_data = {k: v for k, v in data.items() if k in valid_keys}
            return cls(**filtered_data)
        except Exception as exc:
            print(f"[AppConfig] Error loading config from {path}: {exc}")
            return cls()

    def save(self, path: Path | str = DEFAULT_CONFIG_PATH) -> Path:
        config_path = Path(path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with config_path.open("w", encoding="utf-8") as handle:
            json.dump(asdict(self), handle, indent=2, ensure_ascii=True)
            handle.write("\n")
        return config_path

    def resolve_input_path(self, relative_to: Path | None = None) -> Path:
        p = Path(self.input_dir)
        if not p.is_absolute():
            if relative_to is not None:
                return relative_to / p
            return Path.home() / "Documents" / self.input_dir
        return p

    def resolve_output_path(self, relative_to: Path | None = None) -> Path:
        p = Path(self.output_dir)
        if relative_to is not None:
            if not p.is_absolute():
                return relative_to / p
            # An absolute output_dir is always honoured: the desktop UI reads results from
            # config.output_dir, so writing elsewhere (the former "Documents" redirect to
            # <source>/output) left the result panel empty.
            return p
        if not p.is_absolute():
            return Path.home() / "Documents" / self.output_dir
        return p



    def ensure_directories(self) -> None:
        self.resolve_input_path().mkdir(parents=True, exist_ok=True)
        self.resolve_output_path().mkdir(parents=True, exist_ok=True)
        Path(self.work_dir).mkdir(parents=True, exist_ok=True)
