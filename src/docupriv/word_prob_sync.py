"""Single Source of Truth reconciliation for word-level PII probabilities.

The left pane ("Document original") renders ``word_probabilities`` while the
right pane renders the anonymized output. The only source of truth for
whether a word is masked is the list of *actually applied* entity spans
(post ``_select_non_overlapping`` + post ``user_overrides``). This helper
reconciles the two so ``wp["masked"]`` agrees 100% with the right pane.


"""

from __future__ import annotations

from typing import Any


def _entity_span(entity: Any) -> tuple[int, int, Any]:
    """Return (start, end, label) for a DetectedEntity or a dict."""
    if isinstance(entity, dict):
        start = int(entity.get("start", 0) or 0)
        end = int(entity.get("end", 0) or 0)
        label = entity.get("label")
    else:
        start = int(getattr(entity, "start", 0) or 0)
        end = int(getattr(entity, "end", 0) or 0)
        label = getattr(entity, "label", None)
    return start, end, label


def sync_word_probabilities(
    word_probabilities: list[dict[str, Any]],
    applied_entities: list[Any],
    original_text: str | None = None,
) -> list[dict[str, Any]]:
    """Reconcile ``word_probabilities`` against actually applied spans.

    - Copies each ``wp`` dict (never mutates the input).
    - If ``original_text`` is provided and ``wp["word"] == "[REDACTED]"``
      (or starts with ``"[REDACTED"`` for legacy ``"[REDACTED:LABEL]"``
      variants), restores the original word via
      ``original_text[wp["start"]:wp["end"]]``.
    - A word is masked iff its span overlaps an applied entity span:
      ``max(e_start, w_start) < min(e_end, w_end)``.
    - On overlap: ``wp["masked"] = True`` and ``wp["label"]`` is set to the
      overlapping entity's label (largest overlap wins).
    - Otherwise: ``wp["masked"] = False`` and the pre-existing label is
      preserved (heatmap/suggestion signal) — never overwritten with
      ``"[REDACTED]"``.
    - ``wp["word"]`` always keeps the original word text.
    """
    spans: list[tuple[int, int, Any]] = [
        _entity_span(e) for e in (applied_entities or [])
    ]

    synced: list[dict[str, Any]] = []
    for wp in word_probabilities or []:
        wp_copy = dict(wp)

        w_start = int(wp_copy.get("start", 0) or 0)
        w_end = int(wp_copy.get("end", 0) or 0)

        # Restore original word text if a previous stage corrupted it.
        word = wp_copy.get("word")
        if isinstance(word, str) and word.startswith("[REDACTED"):
            if original_text is not None and 0 <= w_start < w_end <= len(original_text):
                wp_copy["word"] = original_text[w_start:w_end]

        best_label: Any = None
        best_overlap = 0
        for e_start, e_end, e_label in spans:
            overlap = min(e_end, w_end) - max(e_start, w_start)
            if overlap > 0 and overlap > best_overlap:
                best_overlap = overlap
                best_label = e_label
            elif overlap > 0 and best_overlap == 0:
                # Zero-length init fallback (first hit wins when equal).
                best_overlap = overlap
                best_label = e_label

        if best_overlap > 0:
            wp_copy["masked"] = True
            wp_copy["label"] = best_label
        else:
            wp_copy["masked"] = False
            # Preserve a pre-existing label (model signal for heatmap);
            # ensure the key exists for UI consistency.
            if "label" not in wp_copy:
                wp_copy["label"] = None

        synced.append(wp_copy)

    return synced
