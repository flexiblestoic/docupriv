from __future__ import annotations

import argparse
from pathlib import Path

from .config import DEFAULT_CONFIG_PATH, AppConfig
from .orchestration import JobOrchestrator
from .processor import DocumentProcessor
from .ui_app import launch_ui


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docupriv")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to config JSON file.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("init", help="Initialize default config and directories.")

    process = subparsers.add_parser("process", help="Process a single file.")
    process.add_argument("file", help="Path to input document (.pdf, .docx).")

    watch = subparsers.add_parser(
        "watch",
        help="Watch input folder and process new/updated files.",
    )
    watch.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Polling interval in seconds.",
    )
    watch.add_argument(
        "--once",
        action="store_true",
        help="Run one scan cycle and exit.",
    )
    subparsers.add_parser("ui", help="Launch desktop UI (pywebview + React).")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    config_path = Path(args.config)
    if args.command == "init":
        config = AppConfig.load(config_path)
        config.ensure_directories()
        config.save(config_path)
        print(f"Initialized config at {config_path}")
        return 0

    if args.command == "process":
        config = AppConfig.load(config_path)
        processor = DocumentProcessor(config)
        outputs = processor.process_file(args.file)
        print(f"Markdown: {outputs.markdown_path}")
        print(f"Report:   {outputs.report_path}")
        if outputs.mapping_path is not None:
            print(f"Mapping:  {outputs.mapping_path}")
        return 0

    if args.command == "watch":
        config = AppConfig.load(config_path)
        config.ensure_directories()
        orchestrator = JobOrchestrator(config)
        return orchestrator.watch(interval_seconds=args.interval, once=args.once)

    if args.command == "ui":
        return launch_ui(config_path)

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
