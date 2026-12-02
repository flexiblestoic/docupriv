"""Entity detection of the DocuPriv application.

The production pipeline combines three layers:

1. ``RegexDetector``: deterministic patterns (e-mail, phone, IBAN, SIREN/SIRET);
2. ``ProductionDetector``: the fine-tuned token-classification model (Qwen3 0.6B, bidirectional
   attention, nine entity classes), run with ONNX Runtime from ``models/onnx_v9_long``;
3. post-processing: span clean-up, de-duplication, a small logistic reranker, confidence
   thresholds and, optionally, propagation of each label to every exact occurrence.

``HybridDetector`` assembles them and returns a ``DetectionResult``: the entities to mask, the
borderline ones to review, per-word scores for the interface and a description of each layer.
The model is fail-closed: if it cannot run, ``ProductionModelUnavailable`` is raised and the
document is not written.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


# Small NumPy assets (steering vector, finance probe) shipped inside the package.
_MECH_ASSETS = Path(__file__).resolve().parent / "mechanistic" / "assets"

#: Name of the production strategy and of the entities its model emits.
PRODUCTION_STRATEGY = "qwen3_bi_0.6b_v9_long"


class ProductionModelUnavailable(RuntimeError):
    """The production detector could not run: the document must not be written (fail closed)."""


@dataclass(slots=True)
class DetectedEntity:
    label: str
    start: int
    end: int
    text: str
    confidence: float
    source: str
    reason: str | None = None
    pii_confidence: float | None = None
    # Latent semantic signature emitted by the foundation model during
    # inference: routes HUD sub-pills without surface patterns.
    # Serialized as a plain dict (e.g. {"personRole": "lawyer"}).
    semantic: dict | None = None
    # Experimental role annotation, only when ``enable_role_head``
    # is on: {"predicted", "unprotected_probability", "unmask_suggested",
    # "tau", "experimental"}. Never changes masking; it only lets the
    # reviewer choose to reveal an entity.
    role: dict | None = None


@dataclass(slots=True)
class DetectionResult:
    entities: list[DetectedEntity] = field(default_factory=list)
    detectors_used: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    heatmap_suggestions: list[DetectedEntity] = field(default_factory=list)
    suspicions: list[DetectedEntity] = field(default_factory=list)
    word_probabilities: list[dict[str, object]] = field(default_factory=list)
    pipeline_debug: dict[str, object] = field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entity in self.entities:
            counts[entity.label] = counts.get(entity.label, 0) + 1
        return counts


class EntityDetector(Protocol):
    name: str

    def detect(self, text: str, language: str) -> list[DetectedEntity]:
        ...


class RegexDetector:
    name = "regex"

    EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
    DOMAIN_PATTERN = re.compile(
        r"\b(?:https?://)?(?:www\.)?[a-zA-Z0-9-]+\.(?:fr|com|org|net|io|co|eu|gouv\.fr)\b",
        re.IGNORECASE,
    )
    SIRET_PATTERN = re.compile(
        r"\b(?:SIRET|Siret|siret|SIREN|Siren|siren)\s*[:.]?\s*(\d[\d\s]{8,16}\d)\b"
    )
    IBAN_PATTERN = re.compile(r"\b[A-Z]{2}\d{2}(?:[\s.-]?[A-Z0-9]{4}){4,6}\b")
    PHONE_PATTERN = re.compile(r"(?<!\w)(?:(?:\+33\s?|0)[1-9](?:[\s.-]?\d{2}){4})(?!\d)")

    def detect(self, text: str, language: str) -> list[DetectedEntity]:
        del language
        entities: list[DetectedEntity] = []

        for match in self.EMAIL_PATTERN.finditer(text):
            entities.append(
                DetectedEntity(
                    label="EMAIL",
                    start=match.start(),
                    end=match.end(),
                    text=match.group(0),
                    confidence=1.0,
                    source=self.name,
                )
            )

        for match in self.DOMAIN_PATTERN.finditer(text):
            if "@" in text[max(0, match.start() - 1) : match.end()]:
                continue
            entities.append(
                DetectedEntity(
                    label="IDENTIFIER",
                    start=match.start(),
                    end=match.end(),
                    text=match.group(0),
                    confidence=0.95,
                    source=self.name,
                )
            )

        for match in self.SIRET_PATTERN.finditer(text):
            num_group = match.group(1) if match.groups() else match.group(0)
            start = match.start(1) if match.groups() else match.start()
            end = match.end(1) if match.groups() else match.end()
            entities.append(
                DetectedEntity(
                    label="IDENTIFIER",
                    start=start,
                    end=end,
                    text=num_group,
                    confidence=0.99,
                    source=self.name,
                )
            )

        for match in self.IBAN_PATTERN.finditer(text):
            entities.append(
                DetectedEntity(
                    label="IBAN",
                    start=match.start(),
                    end=match.end(),
                    text=match.group(0),
                    confidence=0.98,
                    source=self.name,
                )
            )

        for match in self.PHONE_PATTERN.finditer(text):
            entities.append(
                DetectedEntity(
                    label="PHONE",
                    start=match.start(),
                    end=match.end(),
                    text=match.group(0),
                    confidence=0.95,
                    source=self.name,
                )
            )

        return entities


def _snap_to_word_boundaries(text: str, start: int, end: int) -> tuple[int, int]:
    # Strip any leading and trailing whitespace within the span before snapping
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return start, end

    WORD_CHAR = re.compile(r"[\w\u00C0-\u024F]")
    new_start = start
    while new_start > 0 and WORD_CHAR.match(text[new_start - 1]):
        new_start -= 1
    if new_start > 1 and text[new_start - 1] in "-'" and WORD_CHAR.match(text[new_start - 2]):
        new_start -= 1
        while new_start > 0 and WORD_CHAR.match(text[new_start - 1]):
            new_start -= 1

    new_end = end
    while new_end < len(text) and WORD_CHAR.match(text[new_end]):
        new_end += 1
    if new_end < len(text) - 1 and text[new_end] in "-'" and WORD_CHAR.match(text[new_end + 1]):
        new_end += 1
        while new_end < len(text) and WORD_CHAR.match(text[new_end]):
            new_end += 1

    return new_start, new_end


def _is_heatmap_word_candidate(word: str) -> bool:
    """reject pure punctuation/markdown symbols.

    Returns True iff `word` contains at least one alphanumeric character
    after stripping whitespace and punctuation/markdown delimiters.
    """
    if not word or not word.strip():
        return False
    stripped = word.strip(".,;:!?\"'«»()[]{}<>…–—-_/#@*`~|")
    return any(ch.isalnum() for ch in stripped)



_ADDRESS_LEADING_NUMBER_REGEX = re.compile(
    r"(?P<num>\d{1,4}(?:[ \t]*(?:bis|ter|quater|[a-zA-Z]))?)"
    r"(?:[ \t]+(?P<street>(?:rue|avenue|av\.?|boulevard|bd\.?|all[eé]e|impasse|place|quai|chemin|cours|square|voie|route|faubourg|chauss[eé]e)(?:[ \t]+(?:de|du|des|de[ \t]+la|d[\'’]))?))?"
    r"[ \t]*\Z",
    re.IGNORECASE,
)


def _expand_address_leading_number(
    entities: list[DetectedEntity], source_text: str
) -> list[DetectedEntity]:
    """Backward-expand ADDRESS spans over a dropped leading number/roadway.

    CamemBERT argmax decoding frequently labels the street/city tail of a French
    address while leaving `O` on the leading `" 15"` / `" rue"` tokens
    (sub-threshold address probability, ~0.35 vs `O` ~0.64). When the characters
    immediately preceding an ADDRESS span end with a bare building number or a
    number + street word (whitespace-abutted, no comma/newline crossing), the
    span start is pulled back to include it. ADDRESS-only; everything else
    passes through untouched. A final adjacent-merge absorbs any same-label
    overlap the expansion creates.
    """
    expanded: list[DetectedEntity] = []
    for entity in entities:
        if entity.label != "ADDRESS" or entity.start <= 0:
            expanded.append(entity)
            continue
        match = _ADDRESS_LEADING_NUMBER_REGEX.search(source_text[:entity.start])
        if match is None:
            expanded.append(entity)
            continue
        new_start = match.start("num")
        if new_start == entity.start:
            expanded.append(entity)
            continue
        if new_start > 0 and source_text[new_start - 1].isalnum():
            # Digit run glued to a preceding word (e.g. trailing half of a
            # 5-digit postcode like 75001) — not a building number.
            expanded.append(entity)
            continue
        expanded.append(DetectedEntity(
            label=entity.label,
            start=new_start,
            end=entity.end,
            text=source_text[new_start:entity.end],
            confidence=entity.confidence,
            source=entity.source,
            reason=entity.reason,
            pii_confidence=entity.pii_confidence,
        ))
    return _merge_adjacent_entities(expanded, source_text)


def _merge_adjacent_entities(entities: list[DetectedEntity], source_text: str) -> list[DetectedEntity]:
    if not entities:
        return []
    sorted_entities = sorted(entities, key=lambda e: (e.start, e.end))
    merged: list[DetectedEntity] = []
    current = sorted_entities[0]

    for nxt in sorted_entities[1:]:
        gap = source_text[current.end:nxt.start]
        is_same = (nxt.label == current.label)
        is_touching = (nxt.start <= current.end or gap.strip() == "")
        is_address_bridge = (
            is_same
            and current.label == "ADDRESS"
            and len(gap) <= 40
            and "\n" not in gap
            and "." not in gap
            and ";" not in gap
            and bool(re.match(r"^[ \t]*[A-ZÀ-ÖØ-ßa-zà-öø-ÿ0-9\-\'’ ]+[,]?[ \t]*$", gap))
            and not any(w in gap.lower().split() for w in ("et", "ou", "avec", "dans", "pour", "par", "qui", "que", "est", "sont", "le", "la", "les"))
        )
        if is_same and (is_touching or is_address_bridge):
            new_end = max(current.end, nxt.end)
            new_text = source_text[current.start:new_end]
            new_conf = max(current.confidence, nxt.confidence)
            merged_pii = None
            if current.pii_confidence is not None or nxt.pii_confidence is not None:
                candidates = [c for c in (current.pii_confidence, nxt.pii_confidence) if c is not None]
                merged_pii = max(candidates) if candidates else None
                if merged_pii is not None:
                    new_conf = merged_pii
            current = DetectedEntity(
                label=current.label,
                start=current.start,
                end=new_end,
                text=new_text,
                confidence=new_conf,
                source=current.source,
                reason=current.reason or nxt.reason,
                pii_confidence=merged_pii if merged_pii is not None else (current.pii_confidence or nxt.pii_confidence),
            )
        else:
            merged.append(_trim_entity_whitespace(current, source_text))
            current = nxt
    merged.append(_trim_entity_whitespace(current, source_text))
    return [e for e in merged if e.start < e.end]



def _trim_entity_whitespace(entity: DetectedEntity, source_text: str) -> DetectedEntity:
    start, end = entity.start, entity.end
    while start < end and source_text[start].isspace():
        start += 1
    while end > start and source_text[end - 1].isspace():
        end -= 1
    if start == entity.start and end == entity.end:
        return entity
    return DetectedEntity(
        label=entity.label,
        start=start,
        end=end,
        text=source_text[start:end],
        confidence=entity.confidence,
        source=entity.source,
        reason=entity.reason,
        pii_confidence=entity.pii_confidence,
    )

_FIELD_LABELS = frozenset({
    "rib/iban", "rib", "iban", "nom et signature", "nom", "signature",
})

# Leading tokens that are glued French function words / field nouns, never the
# start of a real PII span. Stripped only from the left while >1 token remains.
_LEADING_STRIP = frozenset({
    "chez", "est", "suis", "sont", "le", "la", "les", "l", "d", "de", "des",
    "du", "au", "aux", "et", "l'adresse", "adresse", "dossier", "bancaire",
    "référence", "reference", "numéro", "numero", "client", "contact",
    "dr", "docteur", "docteure", "professeur", "professeure", "maître",
    "maitre", "monsieur", "madame", "mme", "mlle", "mle", "m", "m.",
    "me", "me.", "mtre",
})

# A real French postal address carries a street indicator or a digit. A lone
# token without either is a bare city mention, not a sensitive address.
_STREET_WORDS = frozenset({
    "rue", "avenue", "av", "boulevard", "bd", "chemin", "impasse", "place",
    "route", "quai", "allée", "allee", "cedex",
})
# An IBAN is SEPA-shaped: 2 letters + 2 check digits + BBAN. The finetune
# backbone fires IBAN on any ID-like string (IDCARDNUM, JURITEXT citations);
# anything not shaped like an IBAN is dropped, not relabeled.
_IBAN_SHAPE = re.compile(r"[A-Z]{2}[0-9]{2}[A-Z0-9]{4,}")

# Bare salutations, honorifics, table headers and role nouns that NER layers
# emit as PERSON at high confidence ('Élément'/'Montant' @0.99 on markdown
# tables). A lone honorific identifies nobody; multi-word spans never match.
_PERSON_STOP = frozenset({
    "madame", "monsieur", "élément", "element", "montant", "total",
    "maître", "maitre", "m", "mme", "mlle", "docteur", "docteure",
    "responsable", "me", "me.", "mtre",
})



#: Sources whose ADDRESS spans are trusted even as a single word (fine-tuned models).
_BACKBONE_SOURCES = frozenset({PRODUCTION_STRATEGY})


def _trim_edge_parenthesis(entity: DetectedEntity, source_text: str) -> DetectedEntity | None:
    """Repair a value span that swallowed the bracket around it, else ``None`` (drop).

    The finance probe works on Qwen tokens, and `` (`` is one token: in "Dollars ($1,000,000)"
    it returns ``($1,000,000`` (0.99). Dropping it as bracket garbage left the amount
    in clear. Only an unmatched bracket at the very edge is removed, and only when what remains
    holds a digit (amount, number, date); word spans such as ``(avocat`` or ``avocat) Adresse``
    are still dropped as segmentation garbage.
    """
    start, end = entity.start, entity.end
    while start < end:
        span = source_text[start:end]
        opens, closes = span.count("("), span.count(")")
        if opens == closes:
            break
        if opens > closes and span[0] == "(":
            start += 1
        elif closes > opens and span[-1] == ")":
            end -= 1
        else:
            return None
        while start < end and source_text[start].isspace():
            start += 1
        while end > start and source_text[end - 1].isspace():
            end -= 1
    span = source_text[start:end]
    if not span or span.count("(") != span.count(")") or not any(ch.isdigit() for ch in span):
        return None
    import dataclasses

    return dataclasses.replace(entity, start=start, end=end, text=span)  # keeps semantic/role fields


def _apply_span_hygiene(
    entities: list[DetectedEntity],
    source_text: str,
    backbone_sources: frozenset[str] = _BACKBONE_SOURCES,
) -> list[DetectedEntity]:
    """Deterministic span cleanup before dedupe/judge.

    Drops field-label spans ('RIB/IBAN'), garbage spans with unbalanced
    brackets, and bare-city ADDRESS spans; strips glued leading function
    words ('chez Notaires...' -> 'Notaires...'). Offsets always re-sliced
    from ``source_text`` so ``text == source[start:end]`` holds.
    """
    cleaned: list[DetectedEntity] = []
    for entity in entities:
        span = source_text[entity.start:entity.end]
        norm = " ".join(span.split()).lower().rstrip(" :")
        if not norm or norm in _FIELD_LABELS:
            continue
        if span.count("(") != span.count(")"):
            trimmed = _trim_edge_parenthesis(entity, source_text)
            if trimmed is None:
                continue
            entity = trimmed
            span = source_text[entity.start:entity.end]
            norm = " ".join(span.split()).lower().rstrip(" :")
        if entity.label == "PERSON" and norm in _PERSON_STOP:
            continue
        if entity.label == "ADDRESS":
            words = norm.split()
            # The fine-tuned backbone gets the benefit of the doubt on shaped
            # spans (e.g. openai_finetune ADDRESS 'Gerville' @0.99); the drop
            # targets generic-layer slop, not tuned-model calls.
            is_backbone = (entity.source or "").split("+")[0] in backbone_sources
            if (
                not is_backbone
                and len(words) == 1
                and not any(ch.isdigit() for ch in norm)
                and norm not in _STREET_WORDS
            ):
                continue
        kept = [
            (m.group(0), entity.start + m.start(), entity.start + m.end())
            for m in re.finditer(r"\S+", span)
        ]
        lo = 0
        while (
            len(kept) - lo > 1
            and kept[lo][0].lower().rstrip(" :") in _LEADING_STRIP
        ):
            lo += 1
        if lo >= len(kept):
            continue
        new_start = kept[lo][1]
        new_end = kept[-1][2]
        if entity.label == "IBAN":
            stripped = re.sub(r"[\s.\-]", "", source_text[new_start:new_end]).upper()
            if not _IBAN_SHAPE.fullmatch(stripped):
                continue
        if new_start == entity.start and new_end == entity.end:
            cleaned.append(entity)
        else:
            cleaned.append(DetectedEntity(
                label=entity.label,
                start=new_start,
                end=new_end,
                text=source_text[new_start:new_end],
                confidence=entity.confidence,
                source=entity.source,
                reason=entity.reason,
                pii_confidence=entity.pii_confidence,
            ))

    return cleaned
_RERANKER_LABELS = (
    "PERSON", "ORGANIZATION", "ADDRESS", "EMAIL", "PHONE", "IBAN",
    "IDENTIFIER", "DATE", "ROLE",
)
_RERANKER_SOURCES = (
    "camembert", "openai_privacy_filter", "openai_finetune", "gliner",
    "regex", "presidio", "spacy",
)

# Logistic reranker weights, embedded as a literal (no runtime dependency). Feature order:
# confidence, votes, token count, label one-hots (order above), source one-hots (order above),
# then digit / "@" / single token / lowercase start / parenthesis flags.
_RERANKER_COEF = (
    2.8698, 0.0014, 0.0692,  # conf, votes, ntoks
    -0.8713, 0.5480, -0.8886, -0.4290, 0.2765, -0.8621, 0.5995, 0.7200,
    0.9083,  # label one-hots, PERSON..ROLE order
    1.6607, 0.0000, -0.0406, -1.6188, 0.0000, 0.0000, 0.0000,  # sources
    1.1377, 0.7381, -0.3355, 0.4061, 0.0613,  # digit, @, single, lower, paren
)
_RERANKER_INTERCEPT = -1.3073


def reranker_score(
    label: str,
    source: str | None,
    confidence: float,
    text: str,
    votes: int,
) -> float:
    """P(PII | candidate) under the pinned logreg reranker."""
    import math

    toks = text.lower().split()
    feats = [confidence, float(votes), float(len(toks))]
    feats += [1.0 if label == lab else 0.0 for lab in _RERANKER_LABELS]
    base = (source or "").split("+")[0]
    feats += [1.0 if base == src else 0.0 for src in _RERANKER_SOURCES]
    feats += [
        float(any(ch.isdigit() for ch in text)),
        float("@" in text),
        float(len(toks) == 1),
        float(bool(text) and text[0].islower()),
        float(bool(re.search(r"[\(\)]", text))),
    ]
    z = _RERANKER_INTERCEPT + sum(c * f for c, f in zip(_RERANKER_COEF, feats))
    return 1.0 / (1.0 + math.exp(-z))



def _build_suspicions(
    raw_entities: list[DetectedEntity],
    masked: set[tuple[str, int, int]],
    floor: float = 0.35,
    cap: int = 8,
) -> list[DetectedEntity]:
    """Grey-tier suspicions: union of raw layer pools minus anything
    touching an already-masked span, ranked by reranker score, capped.

    Overlap (not just exact dupes) is excluded: greying a sub-span of redacted
    text adds no review value and keeps raw PII variants out of the audit
    (CONCEPT §13). Regex spans need no special-casing: pattern-exact hits are
    masked, so the overlap rule already excludes them.
    """
    votes: Counter[tuple[int, int]] = Counter()
    for e in raw_entities:
        votes[(e.start, e.end)] += 1
    scored: list[tuple[float, DetectedEntity]] = []
    seen: set[tuple[str, int, int]] = set()
    for e in raw_entities:
        key = (e.label, e.start, e.end)
        if e.confidence < floor or key in masked or key in seen:
            continue
        if any(max(e.start, m_start) < min(e.end, m_end) for (_, m_start, m_end) in masked):
            continue
        seen.add(key)
        n_votes = votes[(e.start, e.end)]
        if n_votes >= 2:
            e.reason = "rejet consensus"
        else:
            e.reason = "doute modèle"
        scored.append((
            reranker_score(e.label, e.source, e.confidence, e.text, n_votes),
            e,
        ))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [e for _, e in scored[:cap]]


# De-duplication preferences: for these labels, a span from an "expert" source wins an overlap
# against a non-expert one. Only the sources of this pipeline are listed.
_CONTEXT_EXPERT_LABELS = frozenset({"PERSON", "ORGANIZATION", "ROLE"})
_STRUCTURED_EXPERT_LABELS = frozenset({"DATE", "ADDRESS", "PHONE", "EMAIL", "IDENTIFIER"})
_CONTEXT_EXPERT_SOURCES: frozenset[str] = frozenset()
_STRUCTURED_EXPERT_SOURCES = frozenset({"regex"})


def dedupe_entities(
    entities: list[DetectedEntity],
    *,
    context_expert_sources: frozenset[str] = _CONTEXT_EXPERT_SOURCES,
    structured_expert_sources: frozenset[str] = _STRUCTURED_EXPERT_SOURCES,
    backbone: frozenset[str] = frozenset(),
) -> list[DetectedEntity]:
    """Resolve overlapping spans: one entity per region, the most reliable one.

    Regex spans win over model spans; otherwise a span replaces an overlapping one only when its
    confidence is clearly higher (``backbone`` sources are harder to displace), or when it comes
    from an expert source for its label.
    """
    if not entities:
        return []

    # Sort by start asc, length desc, confidence desc
    sorted_entities = sorted(
        entities,
        key=lambda e: (e.start, -(e.end - e.start), -e.confidence),
    )

    def _displace_gap(existing: DetectedEntity, incoming: DetectedEntity) -> float:
        if existing.source in backbone and incoming.source not in backbone:
            return 0.30
        return 0.15

    def _expert_prefers(incoming: DetectedEntity, existing: DetectedEntity) -> bool:
        inc_src = (incoming.source or "").split("+")[0]
        ex_src = (existing.source or "").split("+")[0]
        if incoming.label in _CONTEXT_EXPERT_LABELS and existing.label != incoming.label:
            return inc_src in context_expert_sources and ex_src not in context_expert_sources
        if incoming.label in _STRUCTURED_EXPERT_LABELS and existing.label != incoming.label:
            return inc_src in structured_expert_sources and ex_src not in structured_expert_sources
        if incoming.label == existing.label:
            incam = inc_src in context_expert_sources
            excam = ex_src in context_expert_sources
            instr = inc_src in structured_expert_sources
            exstr = ex_src in structured_expert_sources
            if incoming.label in _CONTEXT_EXPERT_LABELS and incam and not excam:
                return True
            if incoming.label in _STRUCTURED_EXPERT_LABELS and instr and not exstr:
                return True
        return False

    results: list[DetectedEntity] = []
    for entity in sorted_entities:
        overlap = False
        for i, existing in enumerate(results):
            # Same character bounds
            if entity.start == existing.start and entity.end == existing.end:
                if entity.source == "regex" and existing.source != "regex":
                    results[i] = entity
                elif entity.confidence > existing.confidence + _displace_gap(existing, entity):
                    results[i] = entity
                elif _expert_prefers(entity, existing) and entity.confidence + 0.15 >= existing.confidence:
                    results[i] = entity
                elif not _expert_prefers(existing, entity) and entity.confidence > existing.confidence:
                    results[i] = entity
                overlap = True
                break
            # Overlapping character bounds
            elif max(entity.start, existing.start) < min(entity.end, existing.end):
                if entity.source == "regex" and existing.source != "regex":
                    results[i] = entity
                    overlap = True
                    break
                elif existing.source != "regex" and entity.confidence > existing.confidence + _displace_gap(existing, entity):
                    results[i] = entity
                    overlap = True
                    break
                elif _expert_prefers(entity, existing) and entity.confidence + 0.15 >= existing.confidence:
                    results[i] = entity
                    overlap = True
                    break
                else:
                    overlap = True
                    break
        if not overlap:
            results.append(entity)

    return sorted(results, key=lambda e: (e.start, e.end, e.label))


class ProductionDetector:
    """The production model: Qwen3 0.6B token classifier with bidirectional attention.

    It runs from the ONNX INT8 package (``docupriv.onnx_production``): every file is checked
    against its manifest before the first load. The text is read in overlapping character
    windows; each window is tokenized, classified (BIOES tags over nine classes) and decoded with
    a constrained Viterbi pass. Two optional readers use the layer-14 hidden states the graph
    also returns: a linear probe that finds financial amounts, and semantic signatures that tell
    the interface what kind of referent an entity is (e.g. a lawyer or a magistrate).

    A fixed steering vector (``proc_role_knob``) is added inside the graph: it lowers the
    masking of procedural roles, which are not personal data.
    """

    name = PRODUCTION_STRATEGY
    #: A window that fails stops the whole document (see ``detect``).
    fail_closed = True

    _CANONICAL_LABELS = frozenset(
        {
            "PERSON", "ORGANIZATION", "ADDRESS", "EMAIL",
            "PHONE", "IBAN", "IDENTIFIER", "DATE", "ROLE",
        }
    )
    #: Fallback names some label tables use for the same classes.
    LABEL_MAP = {
        "private_person": "PERSON",
        "private_email": "EMAIL",
        "private_phone": "PHONE",
        "private_address": "ADDRESS",
        "private_date": "DATE",
        "account_number": "IBAN",
        "secret": "IDENTIFIER",
        "private_url": "IDENTIFIER",
        "person": "PERSON",
        "email": "EMAIL",
        "phone": "PHONE",
        "address": "ADDRESS",
        "date": "DATE",
        "organization": "ORGANIZATION",
        "identifier": "IDENTIFIER",
        "iban": "IBAN",
    }
    #: Steering vector shipped with the model (``mechanistic/assets``).
    STEERING_KNOB = "proc_role_knob"
    _chunk_size = 2000
    _chunk_overlap = 200
    _RIGHT_STRIP = ".,;:!?\"'«»"
    _LEFT_STRIP = "\"'«»"

    def __init__(
        self,
        *,
        onnx_dir: str | Path | None = None,
        enable_finance_probe: bool = True,
        steering_proc_role_alpha: float = -2.5,
        **_ignored: Any,
    ) -> None:
        self._onnx_dir = Path(onnx_dir) if onnx_dir is not None else None
        self.enable_finance_probe = bool(enable_finance_probe)
        self.steering_alpha = float(steering_proc_role_alpha)
        self.ID2LABEL: dict[int, str] = {}
        self._onnx = None
        self._session = None
        self._tokenizer = None
        self._load_error: str | None = None
        self._hidden_model = None
        self._steer_delta_cache = None
        self._finance_probe = None
        self._semantic_classifier = None
        self._last_word_probabilities: list[dict[str, object]] = []

    # -- loading -------------------------------------------------------------------------------

    def _load(self):
        if self._session is not None and self._tokenizer is not None:
            return self._session, self._tokenizer
        if self._load_error is not None:
            raise RuntimeError(self._load_error)
        from .onnx_production import SteeredSession, load_package

        try:
            self._onnx = load_package(self._onnx_dir)
        except Exception as exc:
            self._load_error = f"failed to load the ONNX INT8 production model: {exc}"
            raise RuntimeError(self._load_error) from exc
        self.ID2LABEL = self._onnx.id2label
        self._tokenizer = self._onnx.tokenizer
        self._session = SteeredSession(self._onnx.session, self._steer_delta)
        return self._session, self._tokenizer

    def _steering_interventions(self) -> list[tuple[Any, float]]:
        """``(vector, alpha)`` of the steering knob, unless its alpha is zero or it cannot load."""
        if abs(self.steering_alpha) <= 1e-4:
            return []
        from types import SimpleNamespace

        import numpy as np

        from .mechanistic.layer_reader import load_arrays

        try:
            data = load_arrays(_MECH_ASSETS / f"{self.STEERING_KNOB}.npz")
        except Exception:
            return []
        vector = SimpleNamespace(
            direction=np.asarray(data["direction"], dtype=np.float32).reshape(-1),
            layer_idx=int(data["layer_idx"]),
            name=str(data["name"]),
        )
        return [(vector, self.steering_alpha)]

    def _steer_delta(self):
        """Sum of ``alpha * direction`` of the active steering vectors, fed to the ONNX graph.

        The vectors and their alphas are fixed for the detector's lifetime, so the sum is computed once.
        """
        if self._steer_delta_cache is not None:
            return self._steer_delta_cache
        import numpy as np

        manifest = self._onnx.manifest
        delta = np.zeros(int(manifest["hidden_size"]), dtype=np.float32)
        for vector, alpha in self._steering_interventions():
            if int(vector.layer_idx) != int(manifest["steer_layer"]):
                raise RuntimeError(
                    f"steering vector '{vector.name}' acts on layer {vector.layer_idx}; the ONNX "
                    f"model only accepts layer {manifest['steer_layer']}"
                )
            delta += float(alpha) * np.asarray(vector.direction, dtype=np.float32).reshape(-1)
        self._steer_delta_cache = delta
        return delta

    def _layer_reader(self):
        """NumPy reader of the layer-14 states (finance probe, semantic signatures)."""
        if self._onnx is None:
            return None
        if self._hidden_model is None:
            from .onnx_production import OnnxLayerReader

            manifest = self._onnx.manifest
            self._hidden_model = OnnxLayerReader(
                self._onnx.session,
                hidden_layer=int(manifest["hidden_layer"]),
                hidden_size=int(manifest["hidden_size"]),
                num_layers=self._onnx.num_layers,
            )
        return self._hidden_model

    # -- labels --------------------------------------------------------------------------------

    def _o_label_id(self) -> int:
        """Index of the ``O`` tag in the model's label table."""
        for idx, label in (self.ID2LABEL or {}).items():
            if str(label) == "O":
                return int(idx)
        return 0

    def _map_label(self, raw: str) -> str:
        clean = re.sub(r"^[BIES]-", "", str(raw)).lower().strip()
        for c in self._CANONICAL_LABELS:
            if clean == c.lower():
                return c
        if clean in ("url", "secret"):
            return "O"
        if clean in self.LABEL_MAP:
            return self.LABEL_MAP[clean]
        if "person" in clean or "name" in clean or "per" in clean:
            return "PERSON"
        if "org" in clean or "company" in clean:
            return "ORGANIZATION"
        if "addr" in clean or "loc" in clean or "gpe" in clean:
            return "ADDRESS"
        if "email" in clean:
            return "EMAIL"
        if "phone" in clean or "tel" in clean:
            return "PHONE"
        if "date" in clean or "time" in clean:
            return "DATE"
        if "iban" in clean or "card" in clean or "bank" in clean:
            return "IBAN"
        return "IDENTIFIER"

    def _decode_chunk_tags(self, probs):
        """Tag ids per token: constrained Viterbi (no I/E tag without its B)."""
        import numpy as np

        from .viterbi import viterbi_decode

        probs = np.asarray(probs, dtype=float)
        n_tags = probs.shape[-1]
        tags = [str(self.ID2LABEL.get(i, "O")) for i in range(n_tags)]
        return viterbi_decode(tags, probs)

    # -- detection -----------------------------------------------------------------------------

    def detect(self, text: str, language: str = "fr") -> list[DetectedEntity]:
        """Model entities, plus the finance probe's amounts, with their semantic signatures."""
        base_entities = self._detect_spans(text)
        cleaned: list[DetectedEntity] = []
        for ent in base_entities:
            s, e = ent.start, ent.end
            while e > s and text[e - 1] in self._RIGHT_STRIP:
                e -= 1
            while s < e and text[s] in self._LEFT_STRIP:
                s += 1
            if s < e:
                ent.start = s
                ent.end = e
                ent.text = text[s:e]
                cleaned.append(ent)
        return self._add_probe_entities(text, cleaned)

    def _detect_spans(self, text: str) -> list[DetectedEntity]:
        """Run the model over overlapping windows and decode BIOES tags into entities.

        Also fills ``_last_word_probabilities``: for each word, the highest token score of being
        personal data and the label behind it (shown as a heat map by the interface).
        """
        # Never serve the previous document's scores.
        self._last_word_probabilities = []
        if not text.strip():
            return []

        import numpy as np

        session, tokenizer = self._load()

        chunk_size = self._chunk_size
        overlap = self._chunk_overlap

        entities: list[DetectedEntity] = []
        token_pii_scores: list[tuple[tuple[int, int], float]] = []
        start_idx = 0

        while start_idx < len(text):
            chunk_end = min(start_idx + chunk_size, len(text))
            chunk_text = text[start_idx:chunk_end]

            try:
                encoded = tokenizer(
                    chunk_text,
                    return_offsets_mapping=True,
                    return_tensors="np",
                )
                input_ids = encoded["input_ids"]
                attention_mask = encoded["attention_mask"]
                offset_mapping = tokenizer(chunk_text, return_offsets_mapping=True)["offset_mapping"]

                outputs = session.run(None, {"input_ids": input_ids, "attention_mask": attention_mask})
                logits = outputs[0][0]

                # Softmax
                exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
                probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
                # Qwen-family uses constrained Viterbi; the hook
                # defaults to argmax so other strategies are unchanged.
                preds = self._decode_chunk_tags(probs)
                # O-index from the model's own label table, not hardcoded 0.
                o_id = self._o_label_id()
                if o_id >= probs.shape[-1]:
                    o_id = 0

                current_entity: DetectedEntity | None = None
                current_confs: list[float] = []
                current_pii: list[float] = []

                def _finalize_current() -> None:
                    if current_entity is not None and current_pii:
                        mean_pii = float(np.mean(current_pii))
                        mean_pii = max(0.0, min(mean_pii, 1.0))
                        current_entity.confidence = mean_pii
                        current_entity.pii_confidence = mean_pii

                for pred, prob_dist, (c_start, c_end) in zip(preds, probs, offset_mapping):
                    if c_start == c_end:
                        continue
                    tag = self.ID2LABEL.get(int(pred), "O")
                    conf = float(prob_dist[pred])

                    abs_start = start_idx + c_start
                    abs_end = start_idx + c_end
                    pii_score = float(1.0 - prob_dist[o_id])
                    best_lbl = None
                    if pii_score > 0 and len(prob_dist) > 1:
                        non_o = np.array(prob_dist, copy=True)
                        if o_id < len(non_o):
                            non_o[o_id] = -1.0
                        best_pii_id = int(np.argmax(non_o))
                        best_tag = self.ID2LABEL.get(best_pii_id, "O")
                        _pii_base = best_tag.split("-", 1)[-1] if "-" in best_tag else best_tag
                        _mapped = self._map_label(_pii_base)
                        if _mapped != "O":
                            best_lbl = _mapped
                    token_pii_scores.append(((abs_start, abs_end), pii_score, best_lbl))

                    _base = tag.split("-", 1)[-1] if "-" in tag else tag
                    if tag == "O" or self._map_label(_base) == "O":
                        if current_entity is not None:
                            s_start, s_end = _snap_to_word_boundaries(text, current_entity.start, current_entity.end)
                            current_entity.start = s_start
                            current_entity.end = s_end
                            current_entity.text = text[s_start:s_end]
                            _finalize_current()
                            entities.append(current_entity)
                            current_entity = None
                            current_confs = []
                            current_pii = []
                        continue

                    parts = tag.split("-", 1)
                    prefix = parts[0]
                    label_type = parts[1] if len(parts) > 1 else tag
                    mapped_label = self._map_label(label_type)

                    if prefix in ("B", "S"):
                        if current_entity is not None:
                            s_start, s_end = _snap_to_word_boundaries(text, current_entity.start, current_entity.end)
                            current_entity.start = s_start
                            current_entity.end = s_end
                            current_entity.text = text[s_start:s_end]
                            _finalize_current()
                            entities.append(current_entity)
                        current_confs = [conf]
                        current_pii = [pii_score]
                        s_start, s_end = _snap_to_word_boundaries(text, abs_start, abs_end)
                        pii_clamped = max(0.0, min(pii_score, 1.0))
                        current_entity = DetectedEntity(
                            label=mapped_label,
                            start=s_start,
                            end=s_end,
                            text=text[s_start:s_end],
                            confidence=pii_clamped,
                            source=self.name,
                            pii_confidence=pii_clamped,
                        )
                        if prefix == "S":
                            entities.append(current_entity)
                            current_entity = None
                            current_confs = []
                            current_pii = []
                    elif prefix in ("I", "E"):
                        if current_entity is not None and current_entity.label == mapped_label:
                            current_confs.append(conf)
                            current_pii.append(pii_score)
                            s_start, s_end = _snap_to_word_boundaries(text, current_entity.start, abs_end)
                            current_entity.start = s_start
                            current_entity.end = s_end
                            current_entity.text = text[s_start:s_end]
                            mean_pii = float(np.mean(current_pii))
                            mean_pii = max(0.0, min(mean_pii, 1.0))
                            current_entity.confidence = mean_pii
                            current_entity.pii_confidence = mean_pii
                            if prefix == "E":
                                entities.append(current_entity)
                                current_entity = None
                                current_confs = []
                                current_pii = []
                        else:
                            if current_entity is not None:
                                s_start, s_end = _snap_to_word_boundaries(text, current_entity.start, current_entity.end)
                                current_entity.start = s_start
                                current_entity.end = s_end
                                current_entity.text = text[s_start:s_end]
                                _finalize_current()
                                entities.append(current_entity)
                            current_confs = [conf]
                            current_pii = [pii_score]
                            s_start, s_end = _snap_to_word_boundaries(text, abs_start, abs_end)
                            pii_clamped = max(0.0, min(pii_score, 1.0))
                            current_entity = DetectedEntity(
                                label=mapped_label,
                                start=s_start,
                                end=s_end,
                                text=text[s_start:s_end],
                                confidence=pii_clamped,
                                source=self.name,
                                pii_confidence=pii_clamped,
                            )
                            if prefix == "E":
                                entities.append(current_entity)
                                current_entity = None
                                current_confs = []
                                current_pii = []

                if current_entity is not None:
                    s_start, s_end = _snap_to_word_boundaries(text, current_entity.start, current_entity.end)
                    current_entity.start = s_start
                    current_entity.end = s_end
                    current_entity.text = text[s_start:s_end]
                    _finalize_current()
                    entities.append(current_entity)
            except Exception as exc:
                # A skipped window would leave its text to the regular expressions alone:
                # refuse the document instead.
                raise RuntimeError(
                    f"model failed on characters {start_idx}-{chunk_end}: {type(exc).__name__}: {exc}"
                ) from exc

            if chunk_end >= len(text):
                break
            start_idx += (chunk_size - overlap)

        entities = _merge_adjacent_entities(entities, text)
        entities = _expand_address_leading_number(entities, text)
        for ent in entities:
            ent.label = self._map_label(ent.label)

        word_probabilities: list[dict[str, object]] = []
        for match in re.finditer(r"\S+", text):
            w_start, w_end = match.span()
            w_text = match.group(0)
            matching = [
                (score, lbl) for (t_s, t_e), score, lbl in token_pii_scores
                if t_s < w_end and t_e > w_start and t_s != t_e
            ]
            if matching:
                best_score, best_lbl = max(matching, key=lambda x: x[0])
                prob = best_score
                w_label = best_lbl
            else:
                prob = 0.0
                w_label = None
            word_probabilities.append({
                "word": w_text,
                "start": w_start,
                "end": w_end,
                "prob": round(float(prob), 3),
                "label": w_label,
            })
        self._last_word_probabilities = word_probabilities
        return entities

    def _add_probe_entities(self, text: str, base_entities: list[DetectedEntity]) -> list[DetectedEntity]:
        """Add the amounts found by the linear finance probe where the model found nothing."""
        if not self.enable_finance_probe or not text.strip() or text == "warmup":
            return base_entities
        try:
            if self._finance_probe is None:
                from .mechanistic.probes import LinearFinanceProbe
                self._finance_probe = LinearFinanceProbe(feature_dim=1024)

            reader = self._layer_reader()
            if reader is None:
                return base_entities
            finance_entities = self._finance_probe.detect_in_text(text, reader, self._tokenizer)

            merged = list(base_entities)
            for fe in finance_entities:
                overlaps = any(
                    not (fe.end <= e.start or fe.start >= e.end)
                    for e in base_entities
                )
                if not overlaps:
                    merged.append(fe)

            merged.sort(key=lambda e: e.start)
            self._attach_semantic_signatures(text, merged)
            return merged
        except Exception as exc:
            # Best effort: the base detection already ran. Logged so a broken probe is visible.
            print(f"[DocuPriv] finance probe skipped: {type(exc).__name__}")
            return base_entities

    def _attach_semantic_signatures(self, text: str, entities: list) -> None:
        """Attach latent semantic signatures (best effort, never raises)."""
        try:
            reader = self._layer_reader()
            if not entities or reader is None or self._tokenizer is None:
                return
            from .mechanistic.semantic import (
                LatentSignatureClassifier,
                encode_fulldoc,
                signatures_for_entities,
            )

            if self._semantic_classifier is None:
                self._semantic_classifier = LatentSignatureClassifier(
                    reader, self._tokenizer
                )
            hidden, offsets = encode_fulldoc(reader, self._tokenizer, text)
            signatures = signatures_for_entities(
                text, entities, self._semantic_classifier, fulldoc=(hidden, offsets)
            )
            for entity, signature in zip(entities, signatures):
                payload = signature.to_dict()
                payload.pop("scores", None)
                entity.semantic = payload or None
        except Exception:
            return


_ALLOWED_SUGG_LABELS = {
    "PERSON", "ORGANIZATION", "ADDRESS", "EMAIL",
    "PHONE", "IBAN", "IDENTIFIER", "DATE", "ROLE", "CUSTOM",
}


def _ent_dict(e: DetectedEntity) -> dict[str, Any]:
    d = {
        "text": e.text,
        "label": e.label,
        "start": e.start,
        "end": e.end,
        "confidence": round(float(e.confidence), 4),
        "source": e.source,
    }
    if getattr(e, "reason", None):
        d["reason"] = e.reason
    if getattr(e, "pii_confidence", None) is not None:
        d["pii_confidence"] = round(float(e.pii_confidence), 4)
    return d


class HybridDetector:
    """Regex safety net + production model + post-processing (see the module docstring).

    Only the production strategy exists in this pipeline; any other ``detection_strategy`` value
    falls back to it. Unknown keyword arguments (settings of other engines kept in older
    configuration files) are accepted and ignored.
    """

    def __init__(
        self,
        *,
        detection_strategy: str = PRODUCTION_STRATEGY,
        regex_detector: EntityDetector | None = None,
        production_detector: EntityDetector | None = None,
        enable_regex_safety_net: bool = True,
        enable_span_hygiene: bool = True,
        enable_label_propagation: bool = False,
        auto_mask_threshold: float = 0.50,
        heatmap_threshold: float = 0.35,
        reranker_tau: float | None = None,
        steering_proc_role_alpha: float = -2.5,
        **_ignored: Any,
    ) -> None:
        self.detection_strategy = PRODUCTION_STRATEGY
        self.enable_regex_safety_net = enable_regex_safety_net
        self.enable_span_hygiene = enable_span_hygiene
        self.enable_label_propagation = enable_label_propagation
        try:
            auto_thr = float(auto_mask_threshold)
        except (TypeError, ValueError):
            auto_thr = 0.50
        try:
            heat_thr = float(heatmap_threshold)
        except (TypeError, ValueError):
            heat_thr = 0.35
        self.auto_mask_threshold = max(0.0, min(1.0, auto_thr))
        self.heatmap_threshold = max(0.0, min(1.0, heat_thr))
        self.reranker_tau = reranker_tau
        self.regex_detector = regex_detector or RegexDetector()
        self.production_detector = production_detector or ProductionDetector(
            steering_proc_role_alpha=steering_proc_role_alpha,
        )

    def detect(
        self,
        text: str,
        language: str = "fr",
        strategy: str | None = None,
        selected_models: list[str] | None = None,
    ) -> DetectionResult:
        del strategy, selected_models  # a single strategy exists
        if not text.strip():
            return DetectionResult(detectors_used=[])

        strategy = PRODUCTION_STRATEGY
        detectors_used: list[str] = []
        warnings: list[str] = []
        entities: list[DetectedEntity] = []
        raw_regex_entities: list[DetectedEntity] = []
        raw_model_entities: list[DetectedEntity] = []

        if self.enable_regex_safety_net:
            try:
                regex_entities = self.regex_detector.detect(text, language)
                if regex_entities:
                    raw_regex_entities.extend(regex_entities)
                    entities.extend(regex_entities)
                    detectors_used.append("regex")
            except Exception as exc:
                warnings.append(f"Regex detector unavailable: {exc}")

        try:
            model_entities = self.production_detector.detect(text, language)
            raw_model_entities.extend(model_entities)
            entities.extend(model_entities)
            detectors_used.append(PRODUCTION_STRATEGY)
        except Exception as exc:
            # Fail closed: writing a document anonymised by the regular expressions alone, with
            # a mere warning, would leak names and addresses; the document is refused instead.
            raise ProductionModelUnavailable(f"production detector unavailable: {exc}") from exc

        candidates = (
            _apply_span_hygiene(entities, text, backbone_sources=_BACKBONE_SOURCES)
            if self.enable_span_hygiene else entities
        )
        pre_rerank = dedupe_entities(candidates)
        deduped = pre_rerank

        reranker_info: dict[str, object] = {"applied": False}
        if self.reranker_tau is not None:
            votes: Counter[tuple[int, int]] = Counter()
            for raw in raw_model_entities:
                votes[(raw.start, raw.end)] += 1
            kept: list[DetectedEntity] = []
            bypassed = 0
            for e in deduped:
                # Regex spans are exact patterns: the reranker never filters them.
                if (e.source or "").split("+")[0] == "regex":
                    kept.append(e)
                    bypassed += 1
                elif reranker_score(e.label, e.source, e.confidence, e.text, votes[(e.start, e.end)]) >= self.reranker_tau:
                    kept.append(e)
            reranker_info = {
                "applied": True,
                "tau": self.reranker_tau,
                "evaluated": len(deduped),
                "kept": len(kept),
                "regex_bypassed": bypassed,
            }
            deduped = kept

        high_confidence: list[DetectedEntity] = []
        suggestions: list[DetectedEntity] = []
        for e in deduped:
            if e.confidence >= self.auto_mask_threshold:
                high_confidence.append(e)

        if self.enable_label_propagation and high_confidence:
            # Every exact occurrence of a masked surface gets the same label; never removes
            # anything, never duplicates a span.
            try:
                from .clustering import propagate_exact_surface
                high_confidence = propagate_exact_surface(high_confidence, text)
            except Exception as exc:
                warnings.append(f"Label propagation unavailable: {exc}")

        for e in deduped:
            if self.heatmap_threshold <= e.confidence < self.auto_mask_threshold:
                if not any(max(e.start, h.start) < min(e.end, h.end) for h in high_confidence):
                    if not e.reason:
                        e.reason = "doute modèle"
                    suggestions.append(e)

        word_probabilities = self._word_probabilities(text, deduped, high_confidence)
        self._add_word_suggestions(text, word_probabilities, high_confidence, suggestions)
        suggestions.sort(key=lambda e: (e.start, e.end))

        counts_by_type: dict[str, int] = {}
        for e in high_confidence:
            counts_by_type[e.label] = counts_by_type.get(e.label, 0) + 1

        model_ran = PRODUCTION_STRATEGY in detectors_used
        pipeline_debug: dict[str, object] = {
            "strategy": strategy,
            "document_length": len(text),
            "layers": {
                "regex": {
                    "title": "Regex",
                    "desc": "Motifs déterministes (email, téléphone, IBAN, SIREN)",
                    "enabled": self.enable_regex_safety_net,
                    "ran": bool("regex" in detectors_used),
                    "count": len(raw_regex_entities),
                    "entities": [_ent_dict(e) for e in raw_regex_entities],
                },
                "qwen3": {
                    "title": "Modèle DocuPriv",
                    "desc": "Qwen3 0,6B bidirectionnel, ONNX INT8 (documents jusqu'à 8 192 jetons)",
                    "ran": model_ran,
                    "count": len(raw_model_entities),
                    "entities": [_ent_dict(e) for e in raw_model_entities],
                },
                "ensemble_merged_pool": {
                    "title": "Pool fusionné",
                    "desc": "Candidats fusionnés avant consolidation",
                    "count": len(pre_rerank),
                    "entities": [_ent_dict(e) for e in pre_rerank],
                },
                "reranker": dict(reranker_info),
                "final_consolidated": {
                    "title": "Final consolidé",
                    "desc": "Entités consolidées après fusion et seuils",
                    "count": len(high_confidence),
                    "counts_by_type": counts_by_type,
                    "entities": [_ent_dict(e) for e in high_confidence],
                },
            },
        }

        masked_keys = {(e.label, e.start, e.end) for e in high_confidence}
        suspicions = _build_suspicions(raw_regex_entities + raw_model_entities, masked_keys)

        return DetectionResult(
            entities=high_confidence,
            detectors_used=detectors_used,
            warnings=warnings,
            heatmap_suggestions=suggestions,
            suspicions=suspicions,
            word_probabilities=word_probabilities,
            pipeline_debug=pipeline_debug,
        )

    @staticmethod
    def _word_probabilities(
        text: str, deduped: list[DetectedEntity], high_confidence: list[DetectedEntity]
    ) -> list[dict[str, object]]:
        """Per-word score: the highest confidence of a candidate covering it, plus the decision.

        ``masked``/``label`` carry the final decision so the original-text pane agrees with the
        anonymized one (regex hits have no token score of their own).
        """
        word_probabilities: list[dict[str, object]] = []
        for match in re.finditer(r"\S+", text):
            w_start, w_end = match.start(), match.end()
            matching = [e.confidence for e in deduped if e.start < w_end and e.end > w_start]
            prob = max(matching) if matching else 0.0
            word_probabilities.append({
                "word": match.group(),
                "start": w_start,
                "end": w_end,
                "prob": round(float(prob), 3),
            })
        for wp in word_probabilities:
            w_start = int(wp.get("start", 0))
            w_end = int(wp.get("end", 0))
            hits = [e for e in high_confidence if e.start < w_end and e.end > w_start]
            if hits:
                best = max(hits, key=lambda e: e.confidence)
                wp["masked"] = True
                wp["label"] = best.label
            else:
                wp["masked"] = False
                if not wp.get("label"):
                    wp["label"] = None
        return word_probabilities

    def _add_word_suggestions(
        self,
        text: str,
        word_probabilities: list[dict[str, object]],
        high_confidence: list[DetectedEntity],
        suggestions: list[DetectedEntity],
    ) -> None:
        """Promote borderline words (heat-map band) to review suggestions.

        Condition: ``heatmap_threshold <= prob < auto_mask_threshold``. Pure punctuation and words
        overlapping a masked entity or an existing suggestion are skipped.
        """
        for wp in word_probabilities:
            try:
                prob = float(wp.get("prob", 0.0))
            except (TypeError, ValueError):
                continue
            if not (prob > 0.0 and self.heatmap_threshold <= prob < self.auto_mask_threshold):
                continue
            w_text = str(wp.get("word", ""))
            if not _is_heatmap_word_candidate(w_text):
                continue
            try:
                w_start = int(wp.get("start", -1))
                w_end = int(wp.get("end", -1))
            except (TypeError, ValueError):
                continue
            if w_start < 0 or w_end <= w_start or w_end > len(text):
                continue

            # Strip surrounding punctuation/markdown delimiters for clean spans
            w_sub = text[w_start:w_end]
            lp = len(w_sub) - len(w_sub.lstrip(".,;:!?\"'«»()[]{}<>…–—-_/#@*`~|"))
            rp = len(w_sub) - len(w_sub.rstrip(".,;:!?\"'«»()[]{}<>…–—-_/#@*`~|"))
            c_start = w_start + lp
            c_end = w_end - rp
            if c_start >= c_end:
                continue
            if any(max(c_start, h.start) < min(c_end, h.end) for h in high_confidence):
                continue
            if any(max(c_start, s.start) < min(c_end, s.end) for s in suggestions):
                continue
            raw_label = str(wp.get("label") or "IDENTIFIER").strip().upper()
            label = raw_label if raw_label in _ALLOWED_SUGG_LABELS else "IDENTIFIER"
            suggestions.append(
                DetectedEntity(
                    label=label,
                    start=c_start,
                    end=c_end,
                    text=text[c_start:c_end],
                    confidence=max(0.0, min(prob, 1.0)),
                    source="heatmap",
                    reason="doute modèle",
                    pii_confidence=max(0.0, min(prob, 1.0)),
                )
            )
