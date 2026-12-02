"""Where DocuPriv reads its bundled resources and writes user data.

Two locations are kept apart:

- **Resources** (read only): models, frontend build, mechanistic assets. In development they live
  in the repository; in the packaged application (PyInstaller, ``sys.frozen``) they live in the
  application folder (``sys._MEIPASS``), which may be read only.
- **Data home** (read/write): configuration, projects, ``mapping.key``, logs. ``DOCUPRIV_HOME``
  overrides it. Otherwise the packaged application uses the per-user data folder of the platform
  (``%APPDATA%\\DocuPriv`` on Windows), and development keeps the current directory (``None``).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "DocuPriv"


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def resource_root() -> Path:
    """Repository root in development, application folder once packaged."""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parent.parent.parent


def platform_data_home() -> Path:
    """Per-user data folder of the current platform."""
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / APP_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / APP_NAME.lower()


def data_home() -> Path | None:
    """``DOCUPRIV_HOME``, else the platform folder when packaged, else ``None`` (current directory)."""
    override = os.environ.get("DOCUPRIV_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    if is_frozen():
        return platform_data_home()
    return None
