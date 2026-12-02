from __future__ import annotations

from pathlib import Path

from .config import DEFAULT_CONFIG_PATH
from .ui_bridge import UiBridge
from .paths import resource_root


def launch_ui(config_path: Path | str = DEFAULT_CONFIG_PATH) -> int:
    try:
        import webview  # type: ignore
    except ImportError:
        print("pywebview is required for the desktop UI. Install: pip install pywebview")
        return 1

    # Suppress pythonnet/clr_loader noise on Windows exit if registered
    try:
        import atexit
        exithandlers = getattr(atexit, "_exithandlers", [])
        for handler_tuple in list(exithandlers):
            fn = handler_tuple[0]
            if "pythonnet" in str(fn) or "clr_loader" in str(fn):
                atexit.unregister(fn)
    except Exception:
        pass

    bridge = UiBridge(config_path)
    repo_root = resource_root()
    # The React frontend is the only UI (the legacy ui/index.html was removed).
    ui_path = repo_root / "frontend" / "dist" / "index.html"
    if not ui_path.exists():
        print(f"[DocuPriv] UI assets not found: {ui_path}. Build the frontend first (make frontend-build).")
        return 1
    window = webview.create_window(
        "DocuPriv - Local-First Legal Anonymization Workspace",
        url=ui_path.as_uri(),
        js_api=bridge,
        width=1280,
        height=820,
        min_size=(960, 640),
    )

    def on_closed() -> None:
        print("[DocuPriv] Desktop interface closed cleanly.")

    if hasattr(window, "events") and hasattr(window.events, "closed"):
        window.events.closed += on_closed

    try:
        webview.start(http_server=True, debug=False)
    except (KeyboardInterrupt, SystemExit):
        print("[DocuPriv] Application shutdown requested.")
        return 0
    except Exception as exc:
        print(f"[DocuPriv] Error during UI execution: {exc}")
        return 1

    return 0 if window is not None else 1

