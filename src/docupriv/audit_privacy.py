"""Keep raw source text out of the persisted audit report.

The audit report (``<stem>.audit.json``) sits next to the anonymized output
and may be shared with it. The design requires "No raw PII stored in
irreversible mode", yet the review workflow needs span texts (suggestions,
suspicions, per-word probabilities, user overrides, replaced originals).

The rule implemented here: on disk, a span is described by its character
offsets into the ingested source text, never by its text. Texts are rebuilt
in memory from the re-ingested source when the report is read (``hydrate``).
The source document is needed anyway to review or reprocess a file, so no
capability is lost while the source is available.

Scope per mode:

- irreversible: every text field listed above is removed before writing.
- reversible: only ``replacements_applied[].original`` is removed, because
  it duplicated in clear the mapping that is otherwise stored encrypted. The
  other review fields keep their text in reversible mode (unchanged
  behavior, see the decision log).

A SHA-256 of the ingested text is stored so that stale offsets (source file
edited after processing) are detected instead of silently producing wrong
texts; in that case the affected texts are left empty.
"""

from __future__ import annotations

import copy
import hashlib
from typing import Any

from .types import AnonymizationMode

STORAGE_MARKER = "offsets_v1"


def source_fingerprint(source_text: str) -> str:
    return hashlib.sha256(source_text.encode("utf-8")).hexdigest()


def _is_irreversible(mode: str | None) -> bool:
    try:
        return AnonymizationMode(mode) == AnonymizationMode.IRREVERSIBLE
    except ValueError:
        return False


def _items(audit: dict[str, Any], key: str) -> list[dict[str, Any]]:
    """Dict entries of a list field; the field may also be a count or absent."""
    value = audit.get(key)
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _span(item: dict[str, Any]) -> tuple[int, int] | None:
    try:
        start, end = int(item.get("start")), int(item.get("end"))
    except (TypeError, ValueError):
        return None
    if 0 <= start < end:
        return start, end
    return None


def _locate(source_text: str, text: str) -> tuple[int, int] | None:
    """First case-insensitive occurrence of ``text`` in the source."""
    needle = (text or "").strip()
    if not needle or not source_text:
        return None
    idx = source_text.lower().find(needle.lower())
    if idx < 0:
        return None
    return idx, idx + len(needle)


def applied_spans_for_audit(spans: list[dict[str, Any]], entities: list[Any]) -> list[dict[str, Any]]:
    """Spans replaced in the output, with the experimental role of each.

    Offsets, label and token only: the span text is rebuilt by ``hydrate``.
    """
    role_by_span = {(e.start, e.end): getattr(e, "role", None) for e in entities}
    return [
        {**span, "role": role_by_span.get((span["start"], span["end"]))}
        for span in spans
    ]


def dehydrate(audit: dict[str, Any], source_text: str, mode: str | None) -> dict[str, Any]:
    """Return the copy of ``audit`` that may be written to disk."""
    out = copy.deepcopy(audit)
    irreversible = _is_irreversible(mode)
    out.pop("decrypted_mappings", None)
    out.pop("replacements", None)

    replacements = out.get("replacements_applied")
    if isinstance(replacements, list):
        for item in replacements:
            if not isinstance(item, dict):
                continue
            original = item.pop("original", None)
            item.pop("text", None)
            if _span(item) is None and original:
                located = _locate(source_text, original)
                if located:
                    item["start"], item["end"] = located

    for item in _items(out, "applied_spans"):
        item.pop("text", None)

    if irreversible:
        for key in ("heatmap_suggestions", "suspicions"):
            for item in _items(out, key):
                if isinstance(item, dict):
                    item.pop("text", None)
        for wp in _items(out, "word_probabilities"):
            if isinstance(wp, dict):
                wp.pop("word", None)
        kept: list[dict[str, Any]] = []
        for ov in _items(out, "user_overrides"):
            if not isinstance(ov, dict):
                continue
            text = str(ov.get("text", "") or "")
            located = _span(ov) or _locate(source_text, text)
            if located:
                ov = {k: v for k, v in ov.items() if k != "text"}
                ov["start"], ov["end"] = located
            elif text:
                # Text absent from the source (for example a replacement token
                # such as "[PERSON_1]" whitelisted from the result pane): it is
                # not source content, so it is kept as is.
                pass
            else:
                continue
            kept.append(ov)
        out["user_overrides"] = kept

    out["text_storage"] = STORAGE_MARKER
    out["source_text_sha256"] = source_fingerprint(source_text) if source_text else None
    return out


def hydrate(
    audit: dict[str, Any],
    source_text: str,
    decrypted_mapping: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Return an in-memory copy of ``audit`` with texts rebuilt from the source."""
    out = copy.deepcopy(audit)
    if out.get("text_storage") != STORAGE_MARKER:
        return out  # legacy report: texts were stored inline
    stored_hash = out.get("source_text_sha256")
    usable = bool(source_text) and (not stored_hash or stored_hash == source_fingerprint(source_text))
    if not usable and source_text:
        warnings = out.setdefault("warnings", [])
        message = "Source text changed since processing: stored offsets are stale; reprocess the document."
        if message not in warnings:
            warnings.append(message)

    def text_at(item: dict[str, Any]) -> str:
        span = _span(item)
        if not usable or span is None or span[1] > len(source_text):
            return ""
        return source_text[span[0]:span[1]]

    for item in _items(out, "replacements_applied"):
        if not isinstance(item, dict) or item.get("original"):
            continue
        token = item.get("token") or item.get("target")
        if decrypted_mapping and token in decrypted_mapping:
            item["original"] = decrypted_mapping[token]
        else:
            item["original"] = text_at(item)
    for key in ("heatmap_suggestions", "suspicions", "applied_spans"):
        for item in _items(out, key):
            if isinstance(item, dict) and "text" not in item:
                item["text"] = text_at(item)
    for wp in _items(out, "word_probabilities"):
        if isinstance(wp, dict) and "word" not in wp:
            wp["word"] = text_at(wp)
    for ov in _items(out, "user_overrides"):
        if isinstance(ov, dict) and "text" not in ov:
            ov["text"] = text_at(ov)
    return out
