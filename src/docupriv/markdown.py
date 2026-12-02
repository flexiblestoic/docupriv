from __future__ import annotations

from pathlib import Path

from .detection import DetectedEntity


class MarkdownEmitter:
    def __init__(self, *, write_metadata_block: bool = True) -> None:
        self.write_metadata_block = write_metadata_block

    def emit(
        self,
        *,
        source_path: Path,
        language: str,
        mode: str,
        content: str,
        entities: list[DetectedEntity],
        replacements_applied: int,
    ) -> str:
        return self._normalize(content) + "\n"

    def _normalize(self, text: str) -> str:
        if not text.strip():
            return "[NO_TEXT_EXTRACTED]"
        lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
        normalized: list[str] = []
        previous_blank = False
        for line in lines:
            is_blank = line.strip() == ""
            if is_blank and previous_blank:
                continue
            normalized.append(line)
            previous_blank = is_blank
        return "\n".join(normalized).strip()

    def _entity_table(self, entities: list[DetectedEntity]) -> list[str]:
        header = [
            "| Label | Start | End | Confidence | Source |",
            "|---|---:|---:|---:|---|",
        ]
        if not entities:
            return header + ["| none | 0 | 0 | 0.00 | n/a |"]
        rows = [
            f"| {entity.label} | {entity.start} | {entity.end} | {entity.confidence:.2f} | {entity.source} |"
            for entity in entities
        ]
        return header + rows

