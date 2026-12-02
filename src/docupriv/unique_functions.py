"""Unique functions: keep the function in clear, mask the place.

"le bâtonnier de Paris" designates one person without naming them. When the
user leaves ROLE in clear (option A), the place or court that makes
the function unique is masked as ADDRESS while the function stays readable.

The rule is deterministic and independent of the model, so it still works
when the model misses the place or returns the whole phrase as one ROLE span.
"""
from __future__ import annotations

import re

from .detection import DetectedEntity

_FUNCTIONS = (
    r"bâtonnier(?:\s+du\s+barreau)?",
    r"maire",
    r"préfet(?:e)?",
    r"sous-préfet(?:e)?",
    r"procureur(?:e)?\s+de\s+la\s+République(?:\s+près\s+le\s+tribunal\s+judiciaire)?",
    r"président(?:e)?\s+du\s+tribunal\s+(?:judiciaire|de\s+commerce|administratif|de\s+proximité|paritaire\s+des\s+baux\s+ruraux)",
    r"président(?:e)?\s+du\s+conseil\s+de\s+prud'hommes",
    r"président(?:e)?\s+de\s+la\s+cour\s+d'appel",
    r"premier\s+président(?:e)?\s+de\s+la\s+cour\s+d'appel",
    r"greffier(?:ère)?\s+en\s+chef\s+du\s+tribunal\s+(?:judiciaire|de\s+commerce)",
)
_PLACE = r"[A-ZÉÈÀÂÊÎÔÛÇ][\wÀ-ÿ'’]*(?:(?:-(?:(?:de|du|en|sur|sous|lès|la|le)-)?|\s+(?:de|du|des|la|le|les|sur|sous|en|lès)\s+|\s+)[A-ZÉÈÀÂÊÎÔÛÇ][\wÀ-ÿ'’]*)*"
_RULE = re.compile(
    rf"(?P<function>(?i:\b(?:{'|'.join(_FUNCTIONS)})))\s+(?P<link>(?i:d'|de\s+la\s+|de\s+|du\s+|des\s+))(?P<place>{_PLACE})",
    re.UNICODE,
)
_SOURCE = "unique_function_rule"


def mask_unique_function_places(text: str, entities: list[DetectedEntity]) -> list[DetectedEntity]:
    """Return ``entities`` with the place of each unique function masked.

    - An existing ROLE span covering function and place is cut back to the
      function alone.
    - A place already covered by another entity is not added twice.
    - Otherwise the place is added as an ADDRESS entity.
    """
    result = list(entities)
    for match in _RULE.finditer(text):
        p_start, p_end = match.start("place"), match.end("place")
        f_end = match.end("function")
        next_result: list[DetectedEntity] = []
        place_covered = False
        for ent in result:
            overlaps_place = ent.start < p_end and ent.end > p_start
            if ent.label == "ROLE" and overlaps_place and ent.start <= match.start("function") + 1:
                # Whole phrase labelled ROLE: keep only the function.
                next_result.append(
                    DetectedEntity(
                        label="ROLE",
                        start=ent.start,
                        end=max(f_end, ent.start + 1),
                        text=text[ent.start : max(f_end, ent.start + 1)],
                        confidence=ent.confidence,
                        source=ent.source,
                    )
                )
            elif overlaps_place and ent.label != "ROLE":
                place_covered = True
                next_result.append(ent)
            else:
                next_result.append(ent)
        result = next_result
        if not place_covered:
            result.append(
                DetectedEntity(
                    label="ADDRESS",
                    start=p_start,
                    end=p_end,
                    text=text[p_start:p_end],
                    confidence=0.9,
                    source=_SOURCE,
                    reason="lieu d'une fonction unique",
                )
            )
    return sorted(result, key=lambda e: (e.start, e.end))


def apply_unique_function_rule(
    text: str, entities: list[DetectedEntity], enabled_types: list[str] | None
) -> list[DetectedEntity]:
    """Apply the rule only when ROLE is left in clear (otherwise the whole span is masked anyway)."""
    from .anonymization import type_left_in_clear

    if not type_left_in_clear("ROLE", enabled_types):
        return list(entities)
    return mask_unique_function_places(text, entities)
