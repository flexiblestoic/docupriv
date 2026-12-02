"""Smart entity variant clustering + document-wide propagation.

Groups detected entity surface forms that refer to the same real-world
referent so the reviewer can mask/ignore them in one click:

- PERSON pivot: surname (last significant token after stripping French
  honorifics/titles such as "M.", "Me", "Maitre", "Monsieur", "Dr").
  "Martin Dupont", "M. Martin Dupont" and "Dupont" share pivot "dupont".
- ORG pivot: core name after stripping corporate social forms
  ("SARL", "SAS", "SASU", "SA", "SCI", "EURL", "SNC", "SELARL", ...).
  "Acme SARL", "SAS Acme" and "Acme" share pivot "acme".
- Substring containment within the same label (ADDRESS "rue de la Paix"
  inside "12 rue de la Paix").
- Levenshtein fuzzy distance <= 2 for OCR/typo variants ("Dupont"/"Dupond").

Propagation uses boundary-safe, case-insensitive regex
(``\\b<escaped term>\\b``) so toggling a cluster masks every occurrence
across the full document without colliding with longer words
("Dupont" must not match "Dupontel").

Stdlib only, dependency-free, safe on long documents (pre-compiled
regex per term, union-find grouping in near-linear time).
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable, Mapping

# Honorifics / titles stripped before computing the PERSON pivot.
_PERSON_TITLES = frozenset({
    "m", "mme", "mlle", "me", "mtre", "maitre", "monsieur", "madame",
    "mademoiselle", "dr", "docteur", "pr", "professeur",
    "juge", "avocat", "notaire", "huissier", "president",
})

# Corporate social forms stripped before computing the ORG pivot.
_ORG_FORMS = frozenset({
    "sarl", "eurl", "sasu", "sas", "sa", "snc", "sci", "selarl",
    "selas", "sca", "scs", "scoop", "ei", "eirl", "gmbh", "ltd",
    "inc", "corp", "llc", "sarlau", "span",
    "societe", "société", "ste", "cie", "groupe",
})

_FUZZY_MAX_DISTANCE = 2
_MIN_FUZZY_TOKEN_LEN = 4


def _strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFD", text)
        if unicodedata.category(ch) != "Mn"
    )


def normalize(text: str) -> str:
    """Lowercase, accent-folded, punctuation-collapsed canonical form."""
    folded = _strip_accents(text.lower())
    folded = re.sub(r"[^a-z0-9\s]", " ", folded)
    return re.sub(r"\s+", " ", folded).strip()


def _tokens(text: str) -> list[str]:
    return normalize(text).split()


def pivot_key(text: str, label: str) -> str:
    """Pivot token identifying the referent for grouping.

    PERSON: surname = last non-title token. ORG: core tokens minus
    social forms (joined, order-insensitive via sorted set to catch
    "SAS Acme" vs "Acme SARL"). Others: full normalized form.
    """
    toks = _tokens(text)
    lab = (label or "").upper()
    if lab == "PERSON":
        core = [t for t in toks if t not in _PERSON_TITLES]
        if not core:
            core = toks
        return core[-1] if core else ""
    if lab in ("ORG", "ORGANIZATION"):
        core = [t for t in toks if t not in _ORG_FORMS]
        if not core:
            core = toks
        return " ".join(sorted(set(core)))
    return " ".join(toks)


def levenshtein(a: str, b: str) -> int:
    """Classic DP Levenshtein edit distance on normalized forms."""
    a, b = normalize(a), normalize(b)
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _same_referent(a_norm: str, b_norm: str, a_pivot: str, b_pivot: str,
                   label: str) -> bool:
    if not a_norm or not b_norm:
        return False
    if a_norm == b_norm:
        return True
    # Pivot equality (surname / org core).
    if a_pivot and a_pivot == b_pivot:
        return True
    # Substring containment (handles "Dupont" in "Martin Dupont",
    # "rue de la Paix" in "12 rue de la Paix").
    if a_norm in b_norm or b_norm in a_norm:
        shorter = a_norm if len(a_norm) <= len(b_norm) else b_norm
        # Guard against single-char pivots merging everything.
        if len(shorter) >= 3:
            return True
    # Fuzzy OCR/typo tolerance on single comparable tokens.
    if len(a_norm) >= _MIN_FUZZY_TOKEN_LEN and len(b_norm) >= _MIN_FUZZY_TOKEN_LEN:
        # Compare full forms and token-wise best pair.
        if levenshtein(a_norm, b_norm) <= _FUZZY_MAX_DISTANCE:
            return True
        a_toks = a_norm.split()
        b_toks = b_norm.split()
        for ta in a_toks:
            for tb in b_toks:
                if len(ta) >= _MIN_FUZZY_TOKEN_LEN and len(tb) >= _MIN_FUZZY_TOKEN_LEN:
                    if levenshtein(ta, tb) <= _FUZZY_MAX_DISTANCE:
                        # Require same first letter to avoid "Dupont"/"Lupont"
                        # style over-merge across distinct surnames? No — OCR
                        # confusions (rn/m) keep first letter; keep guard.
                        if ta[0] == tb[0]:
                            return True
    _ = label
    return False


def _as_record(entity: Mapping[str, Any] | Any) -> dict[str, Any]:
    if isinstance(entity, Mapping):
        return {
            "text": str(entity.get("text", "")),
            "label": str(entity.get("label", "CUSTOM")),
            "start": int(entity.get("start", 0) or 0),
            "end": int(entity.get("end", 0) or 0),
            "confidence": float(entity.get("confidence", 1.0) or 0.0),
            "source": str(entity.get("source", "detector")),
            "role": entity.get("role") if isinstance(entity.get("role"), Mapping) else None,
        }
    role = getattr(entity, "role", None)
    return {
        "text": str(getattr(entity, "text", "")),
        "label": str(getattr(entity, "label", "CUSTOM")),
        "start": int(getattr(entity, "start", 0) or 0),
        "end": int(getattr(entity, "end", 0) or 0),
        "confidence": float(getattr(entity, "confidence", 1.0) or 0.0),
        "source": str(getattr(entity, "source", "detector")),
        "role": role if isinstance(role, Mapping) else None,
    }


def merge_roles(roles: Iterable[Mapping[str, Any] | None]) -> dict[str, Any] | None:
    """Conservative cluster role from its mentions' roles (experimental).

    The role head scores referents with the same grouping rules as the
    clusters, so mentions normally agree. If they do not (manual overrides,
    older audits), no role is shown rather than guessing. Unmasking is
    suggested only if every scored mention suggests it, with the lowest
    unprotected probability.
    """
    present = [dict(r) for r in roles if isinstance(r, Mapping) and r.get("predicted")]
    if not present or len({r["predicted"] for r in present}) != 1:
        return None
    probs = [float(r["unprotected_probability"]) for r in present
             if isinstance(r.get("unprotected_probability"), (int, float))]
    merged = dict(present[0])
    merged["unprotected_probability"] = min(probs) if probs else None
    merged["unmask_suggested"] = all(r.get("unmask_suggested") is True for r in present)
    return merged


def group_indices(entities: Iterable[Mapping[str, Any] | Any]) -> list[list[int]]:
    """Indices of mentions referring to the same referent (same label, same rules as the clusters).

    Mentions with empty text are left out. Groups keep first-seen order.
    """
    records = [_as_record(e) for e in entities]
    idx = [i for i, r in enumerate(records) if r["text"].strip()]
    return [[idx[k] for k in members] for members in _union_groups([records[i] for i in idx])]


def _union_groups(records: list[dict[str, Any]]) -> list[list[int]]:
    n = len(records)
    norms = [normalize(r["text"]) for r in records]
    pivots = [pivot_key(r["text"], r["label"]) for r in records]
    labels = [(r["label"] or "").upper() for r in records]

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if labels[i] != labels[j]:
                continue
            if _same_referent(norms[i], norms[j], pivots[i], pivots[j], labels[i]):
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def cluster_entities(entities: Iterable[Mapping[str, Any] | Any]) -> list[dict[str, Any]]:
    """Group entity mentions into variant clusters.

    Returns a list of clusters sorted by descending count:
    ``{"key", "label", "pivot", "count", "variants": [{"text","count",
    "label","confidence","sources"}]}``. ``key`` is stable
    (``f"{label}:{pivot or norm}"``) for frontend toggle calls.
    """
    records = [_as_record(e) for e in entities]
    records = [r for r in records if r["text"].strip()]
    n = len(records)
    if n == 0:
        return []
    norms = [normalize(r["text"]) for r in records]
    pivots = [pivot_key(r["text"], r["label"]) for r in records]
    labels = [(r["label"] or "").upper() for r in records]
    groups = {members[0]: members for members in _union_groups(records)}

    clusters: list[dict[str, Any]] = []
    for members in groups.values():
        label = labels[members[0]]
        pivot = pivots[members[0]]
        # Canonical display: longest variant text.
        members_sorted = sorted(members, key=lambda k: (-len(records[k]["text"]), norms[k]))
        canonical = records[members_sorted[0]]["text"]
        key = f"{label}:{pivot or norms[members_sorted[0]]}"
        by_text: dict[str, dict[str, Any]] = {}
        for k in members:
            t = records[k]["text"].strip()
            slot = by_text.setdefault(t, {
                "text": t, "count": 0, "label": label,
                "confidence": 0.0, "sources": [],
            })
            slot["count"] += 1
            slot["confidence"] = max(slot["confidence"], records[k]["confidence"])
            if records[k]["source"] not in slot["sources"]:
                slot["sources"].append(records[k]["source"])
        variants = sorted(by_text.values(), key=lambda v: (-v["count"], v["text"]))
        clusters.append({
            "key": key,
            "label": label,
            "pivot": pivot,
            "canonical": canonical,
            "count": len(members),
            "variants": variants,
            "role": merge_roles(records[k]["role"] for k in members),
        })
    clusters.sort(key=lambda c: (-c["count"], c["canonical"]))
    return clusters


def build_propagation_pattern(
    term: str, whitespace_flexible: bool = False
) -> str:
    """Boundary-safe case-insensitive regex source for a term.

    Uses explicit lookarounds over ``[A-Za-zÀ-ÿ0-9]`` (same class as the
    AQL audit) instead of ``\\b`` so surfaces starting/ending with a
    non-word char (``+33...`` phones, ``(77)...`` department codes) match
    too — ``\\b`` can never match before ``+``/``(``.
    """
    stripped = term.strip()
    if whitespace_flexible:
        gap = r"[ \t]*(?:\r?\n[ \t]*)?[ \t]*"
        body = gap.join(re.escape(part) for part in stripped.split())
    else:
        body = re.escape(stripped)
    return r"(?<![A-Za-zÀ-ÿ0-9])" + body + r"(?![A-Za-zÀ-ÿ0-9])"


def compile_propagation_pattern(
    term: str, whitespace_flexible: bool = False
) -> "re.Pattern[str]":
    return re.compile(
        build_propagation_pattern(term, whitespace_flexible),
        flags=re.IGNORECASE,
    )


def find_all_occurrences(
    text: str, term: str, whitespace_flexible: bool = False
) -> list[tuple[int, int]]:
    """All (start, end) spans of ``term`` in ``text`` (boundary-safe, ci)."""
    term = (term or "").strip()
    if not term or not text:
        return []
    pattern = compile_propagation_pattern(term, whitespace_flexible)
    return [(match.start(), match.end()) for match in pattern.finditer(text)]


def propagate_variant(text: str, term: str) -> list[tuple[int, int]]:
    """Alias kept for readability at call sites (variant -> all spans)."""
    return find_all_occurrences(text, term)


def build_toggle_overrides(cluster: Mapping[str, Any], action: str) -> list[dict[str, Any]]:
    """One override per distinct variant text for bulk cluster actions.

    ``action`` is "mask" (-> type "mask", uses the cluster label) or
    "ignore" (-> type "whitelist"). The bridge re-applies each variant
    document-wide via boundary-safe propagation, so every occurrence is
    covered even if the detector only caught one span.
    """
    kind = "mask" if action == "mask" else "whitelist"
    label = str(cluster.get("label", "CUSTOM"))
    overrides: list[dict[str, Any]] = []
    for variant in cluster.get("variants", []):
        text = str(variant.get("text", "")).strip()
        if not text:
            continue
        overrides.append({"type": kind, "text": text, "label": label})
    return overrides


# Minimal surface guard: skip propagation for very short, lowercase-only,
# non-alphanumeric surfaces (e.g. a spurious `Le` PERSON span would otherwise
# get stamped across the document). Kept conservative: any token with a digit,
# an uppercase letter, or length >= 5 is a valid propagation seed.
def _is_propagatable_surface(surface: str) -> bool:
    stripped = surface.strip()
    if not stripped or len(stripped) < 3:
        return False
    if len(stripped) < 5 and not any(c.isupper() for c in stripped) and not any(c.isdigit() for c in stripped):
        return False
    return True


_CONNECTOR_WORDS = frozenset({"de", "du", "des", "d'", "d’", "la", "le", "les", "l'", "l’"})


def connector_free_variant(surface: str) -> str | None:
    """"CARPA de Paris" -> "CARPA Paris", or None when nothing changes.

    Only surfaces that keep at least two significant words qualify, so that a
    common word alone is never propagated.
    """
    words = surface.split()
    kept = [w for w in words if w.lower() not in _CONNECTOR_WORDS]
    # "d'Orléans" style elisions: keep the word after the apostrophe.
    kept = [re.sub(r"^[dDlL][\'’]", "", w) if re.match(r"^[dDlL][\'’]\w", w) else w for w in kept]
    if len(kept) < 2 or len(kept) == len(words) and kept == words:
        return None
    variant = " ".join(kept)
    return variant if variant != surface else None


def propagate_exact_surface(
    entities: Iterable[Mapping[str, Any] | Any],
    text: str,
    whitespace_flexible_labels: set[str] | frozenset[str] | None = None,
) -> list[Any]:
    """Deterministic exact-surface occurrence propagation.

    For each entity whose surface text is a valid seed, label every other
    occurrence of that exact surface (case-insensitive, \\b-safe) in the
    document with the same label. Zero-veto: no entity is ever removed, and
    already-covered spans are not duplicated. A propagated span is skipped
    when it would overlap a pre-existing span of a *different* label (the
    gold has already adjudicated that surface as ambiguous). Returns a new
    list (input untouched).
    """
    entities = list(entities)
    text = str(text or "")
    flexible_labels = frozenset(whitespace_flexible_labels or ())
    seeds: list[tuple[str, str, float, str]] = []  # (surface, label, conf, source)
    for ent in entities:
        surface = _entity_text(ent, text)
        if not _is_propagatable_surface(surface):
            continue
        seeds.append((surface, _entity_label(ent), _entity_confidence(ent), _entity_source(ent)))
        variant = connector_free_variant(surface)
        if variant is not None and _is_propagatable_surface(variant):
            seeds.append((variant, _entity_label(ent), _entity_confidence(ent), _entity_source(ent)))

    # Pre-existing spans by label, used to veto cross-label propagations.
    other_label_spans: list[tuple[str, int, int]] = []
    for ent in entities:
        other_label_spans.append(
            (_entity_label(ent), _entity_start(ent), _entity_end(ent)))

    existing: set[tuple[str, int, int]] = set()
    out: list[Any] = []
    for ent in entities:
        key = (_entity_label(ent), _entity_start(ent), _entity_end(ent))
        if key in existing:
            continue
        existing.add(key)
        out.append(_normalize_entity(ent, text))

    for surface, label, conf, source in seeds:
        for start, end in find_all_occurrences(
            text, surface, whitespace_flexible=label in flexible_labels
        ):
            key = (label, start, end)
            if key in existing:
                continue
            # Veto: do not stamp a span that overlaps a pre-existing span of
            # another label (the seed surface is ambiguous in that context).
            vetoed = any(
                ol != label and start < o_end and o_start < end
                for ol, o_start, o_end in other_label_spans
            )
            if vetoed:
                continue
            existing.add(key)
            out.append(_make_entity(label, start, end, text[start:end], conf, source))
    return _resolve_same_label_inclusions(out)


def _resolve_same_label_inclusions(entities: list[Any]) -> list[Any]:
    """Drop same-label spans strictly contained in another same-label span.

    The exact-surface completion can add a long span (e.g. `société 4M`)
    that encloses a previously-annotated short span (`4M`, same label). Keep
    the longest span per overlapping group; zero cross-label interaction.
    """
    if len(entities) <= 1:
        return entities
    by_label: dict[str, list[Any]] = {}
    for e in entities:
        by_label.setdefault(_entity_label(e), []).append(e)
    out: list[Any] = []
    for label, group in by_label.items():
        ordered = sorted(group, key=lambda e: (_entity_start(e), -(_entity_end(e) - _entity_start(e))))
        kept: list[Any] = []
        for e in ordered:
            s, t = _entity_start(e), _entity_end(e)
            contained = any(
                _entity_start(k) <= s and t <= _entity_end(k)
                and (s != _entity_start(k) or t != _entity_end(k))
                for k in kept
            )
            if not contained:
                kept.append(e)
        out.extend(kept)
    return sorted(out, key=lambda e: (_entity_start(e), _entity_end(e), _entity_label(e)))


def _entity_text(ent: Mapping[str, Any] | Any, text: str) -> str:
    if isinstance(ent, Mapping):
        t = ent.get("text")
        if t:
            return str(t)
        return text[int(ent.get("start", 0)):int(ent.get("end", 0))]
    return getattr(ent, "text", None) or text[int(getattr(ent, "start", 0)):int(getattr(ent, "end", 0))]


def _entity_label(ent: Mapping[str, Any] | Any) -> str:
    if isinstance(ent, Mapping):
        return str(ent.get("label", ""))
    return str(getattr(ent, "label", ""))


def _entity_start(ent: Mapping[str, Any] | Any) -> int:
    return int(ent.get("start", 0)) if isinstance(ent, Mapping) else int(getattr(ent, "start", 0))


def _entity_end(ent: Mapping[str, Any] | Any) -> int:
    return int(ent.get("end", 0)) if isinstance(ent, Mapping) else int(getattr(ent, "end", 0))


def _entity_confidence(ent: Mapping[str, Any] | Any) -> float:
    if isinstance(ent, Mapping):
        return float(ent.get("confidence", 0.0))
    return float(getattr(ent, "confidence", 0.0))


def _entity_source(ent: Mapping[str, Any] | Any) -> str:
    if isinstance(ent, Mapping):
        return str(ent.get("source", ""))
    return str(getattr(ent, "source", ""))


def _make_entity(label: str, start: int, end: int, text: str, conf: float, source: str) -> Any:
    from .detection import DetectedEntity

    return DetectedEntity(
        label=label,
        start=start,
        end=end,
        text=text,
        confidence=conf,
        source=f"{source}+prop",
    )


def _normalize_entity(ent: Mapping[str, Any] | Any, text: str) -> Any:
    """Return a uniform DetectedEntity for any input form (dict or object)."""
    from .detection import DetectedEntity

    if isinstance(ent, Mapping):
        surface = ent.get("text") or text[int(ent.get("start", 0)):int(ent.get("end", 0))]
        return DetectedEntity(
            label=str(ent.get("label", "")),
            start=int(ent.get("start", 0)),
            end=int(ent.get("end", 0)),
            text=surface,
            confidence=float(ent.get("confidence", 0.0)),
            source=str(ent.get("source", "")),
        )
    return ent
