from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from .config import AppConfig
from .processor import DocumentProcessor, SUPPORTED_EXTENSIONS


@dataclass(slots=True)
class JobResult:
    source_path: Path
    success: bool
    message: str


class JobOrchestrator:
    def __init__(
        self,
        config: AppConfig,
        processor: DocumentProcessor | None = None,
    ) -> None:
        self.config = config
        self.processor = processor or DocumentProcessor(config)
        self.state_path = Path(config.work_dir) / "watch-state.json"
        self.state = self._load_state()

    def process_pending(self) -> list[JobResult]:
        input_dir = self.config.resolve_input_path()
        input_dir.mkdir(parents=True, exist_ok=True)

        results: list[JobResult] = []
        for source in sorted(input_dir.iterdir()):
            if not source.is_file():
                continue
            if source.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            signature = self._file_signature(source)
            prev = self.state.get(str(source))
            if prev == signature:
                continue
            try:
                self.processor.process_file(source)
                self.state[str(source)] = signature
                results.append(JobResult(source, True, "processed"))
            except Exception as exc:
                results.append(JobResult(source, False, str(exc)))
        self._save_state()
        return results

    def watch(self, *, interval_seconds: float = 2.0, once: bool = False) -> int:
        while True:
            results = self.process_pending()
            for result in results:
                status = "OK" if result.success else "ERROR"
                print(f"[{status}] {result.source_path.name}: {result.message}")
            if once:
                return 0
            time.sleep(interval_seconds)

    def _load_state(self) -> dict[str, str]:
        if not self.state_path.exists():
            return {}
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(
            json.dumps(self.state, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )

    def _file_signature(self, path: Path) -> str:
        stat = path.stat()
        return f"{int(stat.st_mtime_ns)}:{stat.st_size}"

