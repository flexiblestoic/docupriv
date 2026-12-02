"""Edition switch: ``release`` (end users) versus ``lab`` (research).

``DOCUPRIV_EDITION`` is read from the process environment first, then from a
``.env`` file (current directory or repository root). The default is
``release`` so that a missing setting yields the safe, single-model product.
"""
from __future__ import annotations

import os
from pathlib import Path

from .paths import resource_root

PRODUCTION_STRATEGY = "qwen3_bi_0.6b_v9_long"
PRODUCTION_MODELS = ["camembert", "openai"]  # AppConfig default, unused by the production strategy
_EDITIONS = ("release", "lab")
_LOCKED_DEFAULTS = {
    "detection_strategy": PRODUCTION_STRATEGY,
    "selected_models": list(PRODUCTION_MODELS),
    "enable_steering_filter": False,
    # every occurrence and variant of a masked entity is masked.
    "enable_label_propagation": True,
    "steering_role_alpha": 0.0,
    "steering_proc_role_alpha": -2.5,
    "steering_job_role_alpha": 0.0,
    "steering_patronymic_firm_alpha": 0.0,
    "steering_public_org_alpha": 0.0,
    "steering_firm_size_alpha": 0.0,
}


def _read_dotenv_value(key: str) -> str | None:
    root = resource_root()
    for path in (Path(".env"), root / ".env"):
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                name, _, value = line.partition("=")
                if name.strip() == key:
                    return value.strip().strip("'\"")
        except OSError:
            continue
    return None


def current_edition() -> str:
    raw = os.environ.get("DOCUPRIV_EDITION") or _read_dotenv_value("DOCUPRIV_EDITION") or "release"
    raw = raw.strip().lower()
    return raw if raw in _EDITIONS else "release"


def is_release() -> bool:
    return current_edition() == "release"


def enforce_edition(config: object) -> None:
    """In ``release``, reset every engine setting to the production value."""
    if not is_release():
        return
    for key, value in _LOCKED_DEFAULTS.items():
        setattr(config, key, list(value) if isinstance(value, list) else value)
