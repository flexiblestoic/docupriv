"""Entry point of the packaged desktop application.

Run before anything else is imported, it:

1. locks the product settings: ``release`` edition and the ONNX INT8 production model, whatever a
   ``.env`` file in the data folder says;
2. forces offline mode for the Hugging Face libraries (no download, no Hub check);
3. moves every write (configuration, projects, ``mapping.key``) to the user data folder
   (``docupriv.paths.data_home``) by making it the working directory;
4. keeps a crash report in ``<data home>/logs/error.log`` without document text.

``python -m docupriv.desktop`` runs the same path from a development checkout.
"""
from __future__ import annotations

import os
import sys

_LOCKED_ENV = {
    "DOCUPRIV_EDITION": "release",
    "DOCUPRIV_MODEL_FORMAT": "onnx_int8",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


def _prepare_environment() -> "os.PathLike[str]":
    os.environ.update(_LOCKED_ENV)
    from docupriv.paths import data_home, platform_data_home

    home = data_home() or platform_data_home()
    (home / "logs").mkdir(parents=True, exist_ok=True)
    os.chdir(home)
    # A windowed executable has no console: sys.stdout/sys.stderr are None and any library that
    # writes to them would crash. Progress messages are dropped (they can name files);
    # DOCUPRIV_LOG=1 keeps them in logs/console.log for support.
    if sys.stdout is None or sys.stderr is None or os.environ.get("DOCUPRIV_LOG") == "1":
        target = home / "logs" / "console.log" if os.environ.get("DOCUPRIV_LOG") == "1" else os.devnull
        stream = open(target, "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = stream
    return home


def _write_crash_report(home, exc: BaseException) -> None:
    import datetime
    import traceback

    try:
        with open(home / "logs" / "error.log", "a", encoding="utf-8") as handle:
            handle.write(f"--- {datetime.datetime.now().isoformat(timespec='seconds')}\n")
            # Type and stack only: an exception message may quote document text.
            handle.write(f"{type(exc).__module__}.{type(exc).__qualname__}\n")
            handle.write("".join(traceback.format_tb(exc.__traceback__)))
    except OSError:
        pass


_SELFTEST_TEXT = (
    "Entre la société LOGITRANS EUROPE SAS, représentée par M. Jean CARON, gérant, demeurant "
    "15 rue de la Paix, 75001 Paris, et Mme Béatrice MOREAU, avocate au barreau de Paris, "
    "il est convenu ce qui suit. IBAN FR76 3000 6000 0112 3456 7890 189.\n"
)
_SELFTEST_MUST_MASK = ("Jean CARON", "MOREAU", "FR76 3000 6000 0112 3456 7890 189")


def run_selftest(home) -> int:
    """Anonymize a synthetic contract without the window; write ``logs/selftest.json``.

    Checks that the packaged model loads (integrity check included), that detection runs and that
    the names and the IBAN of the sample are masked. Everything happens in a temporary folder that
    is deleted afterwards; only the summary (no document text) is kept. Exit code 0 = success.
    """
    import json
    import tempfile
    import time
    from pathlib import Path

    report: dict[str, object] = {"ok": False}
    started = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="docupriv-selftest-") as tmp:
            os.chdir(tmp)
            source = Path(tmp) / "contrat_test.txt"
            source.write_text(_SELFTEST_TEXT, encoding="utf-8")
            from docupriv.ui_bridge import UiBridge

            bridge = UiBridge(Path(tmp) / "docupriv.config.json")
            result = bridge.process_file(str(source))
            output = Path(str(result.get("markdown_path") or ""))
            masked_text = output.read_text(encoding="utf-8") if output.is_file() else ""
            leaks = [needle for needle in _SELFTEST_MUST_MASK if needle in masked_text]
            report.update(
                ok=bool(result.get("ok")) and bool(masked_text) and not leaks,
                entity_count=result.get("entity_count"),
                unmasked_samples=len(leaks),
                strategy=bridge.config.detection_strategy,
                # The sample is synthetic, so its warnings and error can be kept verbatim: they
                # name the failing component (e.g. a production model that did not load).
                warnings=list(result.get("warnings") or []),
                # The release build ships without PyTorch; true here means a code path
                # still imports it.
                torch_loaded="torch" in sys.modules,
            )
            if result.get("error"):
                report["processing_error"] = str(result["error"])
            os.chdir(home)
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        os.chdir(home)
        report["error"] = f"{type(exc).__module__}.{type(exc).__qualname__}"
        _write_crash_report(home, exc)
    report["seconds"] = round(time.perf_counter() - started, 1)
    (home / "logs" / "selftest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if report["ok"] else 1


def main() -> int:
    home = _prepare_environment()
    try:
        if "--selftest" in sys.argv[1:]:
            return run_selftest(home)
        from docupriv.ui_app import launch_ui

        return launch_ui(home / "docupriv.config.json")
    except BaseException as exc:  # noqa: BLE001 - last resort before the process exits
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        _write_crash_report(home, exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
