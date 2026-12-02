"""Latent semantic signatures for HUD attribution (SAE decoupling).

Every entity detected by the neural pipeline receives a **semantic
signature**: a small record of latent classes emitted by the foundation
model itself while reading the document.  The frontend HUD dispatches
entities to sub-pills **only** from this signature (plus the neural NER
label) -- no surface pattern, keyword list or regular expression is ever
consulted outside this module, and this module itself contains none
either: every decision below is a cosine in the Layer 14 residual geometry.

Method (contrastive few-shot, cf. latent open vocabulary):

- A handful of exemplar sentences per latent class are encoded once through
  Qwen3 Layer 14 (mean-pooled hidden states).
- Class anchors are mean exemplar vectors, re-centred by the mean of all
  anchors (anisotropy correction) and L2-normalised.
- An entity is classified from short text windows around its span, encoded
  through the same layer, re-centred identically, by ensemble cosine vote
  over a few asymmetric windows.  French legal syntax puts titles and verbs
  *before* names ("plaidant contre ... assistée de Me X"), hence windows
  favour left context.

Latent classes:

- ``financeClass`` for ``FINANCE`` spans: ``salaires`` | ``dommages`` |
  ``capital`` | ``devis``.
- ``personRole`` for ``PERSON`` / ``ROLE`` spans: ``victim`` | ``lawyer`` |
  ``magistrate``.
- ``orgTier`` for ``ORGANIZATION`` spans: ``pme`` | ``big`` | ``public``.
- ``idKind`` for ``IDENTIFIER`` spans: ``pii`` (NIR, IBAN, facture, SIRET,
  BIC -- unconditional shield) | ``rg`` (registre / role du greffe).

Labels that need no disambiguation (``ADDRESS``, ``PHONE``, ``EMAIL``,
``IBAN``) carry no signature: their neural label alone routes them to the
unconditional shield.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from docupriv.mechanistic.layer_reader import hidden_states

#: Latent classes per NER label family.
FINANCE_CLASSES = ("salaires", "dommages", "capital", "devis")
PERSON_CLASSES = ("victim", "lawyer", "magistrate", "other")
ORG_CLASSES = ("pme", "big", "public")
ID_CLASSES = ("pii", "rg")

#: Ensemble windows (chars left, chars right) per classifier family.
#: Person windows favour left context: French legal syntax puts titles and
#: verbs before names ("plaidant ... assistée de Me X", "présidée par Mme
#: le Conseiller Y").  The fourth voter keeps a longer right tail so that
#: post-posed titles ("Maître Dumas, Avocat à la Cour") are also seen.
PERSON_WINDOWS = ((60, 5), (80, 5), (45, 10), (60, 30))
#: Finance windows are evaluated on full-document hidden states (see
#: ``classify_entity_fulldoc``): amounts need their whole sentence.
FINANCE_WINDOWS = ((60, 60), (40, 40))
ORG_WINDOWS = ((40, 40), (60, 20), (25, 25))
ID_WINDOWS = ((45, 10), (60, 5), (30, 30))

EXEMPLARS: Dict[str, List[str]] = {
    # -- FINANCE ---------------------------------------------------------
    "salaires": [
        "La salariée percevait une rémunération mensuelle nette de 2450 euros.",
        "Sa fiche de paie mentionne une prime d'ancienneté de 320 euros.",
    ],
    "dommages": [
        "L'employeur est condamné à verser une indemnité de licenciement de 28000 euros.",
        "Une astreinte de 150 euros par jour de retard est prononcée.",
    ],
    "capital": [
        "La société affiche un capital social public de 40000 euros.",
        "Le chiffre d'affaires certifié s'élève à 1200000 euros.",
    ],
    "devis": [
        "La facture de prestations s'élève à 4918 euros toutes taxes comprises.",
        "Le devis forfaitaire et l'acompte totalisent 15000 euros.",
        "La facture impayée de fournitures de chantier s'élève à 8450 euros.",
    ],
    # -- PERSON ----------------------------------------------------------
    "victim": [
        "La victime Sophie comparaît avec sa famille.",
        "Mme Sophie Danvers, demeurant à son domicile personnel.",
        "Le candidat Julien Moreau, ingénieur, envoie son CV.",
        "M. Pierre Lambert, son voisin de palier dans le litige.",
        "La requérante percevait une rémunération et témoigne.",
    ],
    "lawyer": [
        "Maître Alexandre Vasseur, avocat au barreau, plaide.",
        "Représentée par son conseil Me Vasseur, avocat.",
        "La partie adverse assistée de Me Claire Dumont, avocate.",
        "L'avocat plaide contre la partie adverse pour son client.",
    ],
    "magistrate": [
        "Mme le conseiller Hélène Girard préside l'audience.",
        "Jean-Marc Ortiz, greffier d'audience au tribunal.",
        "Le Dr Marc Lemoine, expert judiciaire assermenté.",
        "L'expertise médicolégale est confiée au médecin expert.",
    ],
    # -- PERSON (neutral professionals: no sub-pill, masked by default) ---
    "other": [
        "Le syndic de copropriété gère la résidence.",
        "Le dirigeant de la société signe le contrat.",
        "L'ingénieur salarié travaille dans une entreprise privée.",
        "Le gérant de la société dirige l'entreprise.",
        "Le président-directeur général représente la société.",
    ],
    # -- ORGANIZATION ----------------------------------------------------
    "pme": [
        "La petite société locale de sous-traitance Batirenov SARL comparaît.",
        "L'entreprise artisanale Établissements Bernard et Fils, PME familiale.",
    ],
    "big": [
        "La banque internationale BNP Paribas SA finance le projet industriel.",
        "Le transporteur national SNCF Réseau et Thales Defence, grand groupe industriel.",
    ],
    "public": [
        "Le tribunal de commerce de Nanterre supervise le contrat.",
        "Le syndic de copropriété Cabinet Foncia gère la résidence.",
    ],
    # -- IDENTIFIER ------------------------------------------------------
    "pii": [
        "Sous le numéro de sécurité sociale NIR confidentiel.",
        "Créditées sur le compte IBAN avec code BIC.",
        "Relative à l'exécution de la facture archivée.",
    ],
    "rg": [
        "Enrôlée sous le numéro de rôle général RG au greffe.",
        "Le dossier porte le numéro RG d'enrôlement.",
    ],
}


@dataclass
class SemanticSignature:
    """Latent classes emitted by the model for one entity span."""

    financeClass: Optional[str] = None
    personRole: Optional[str] = None
    orgTier: Optional[str] = None
    idKind: Optional[str] = None
    scores: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        if self.financeClass is not None:
            payload["financeClass"] = self.financeClass
        if self.personRole is not None:
            payload["personRole"] = self.personRole
        if self.orgTier is not None:
            payload["orgTier"] = self.orgTier
        if self.idKind is not None:
            payload["idKind"] = self.idKind
        if self.scores:
            payload["scores"] = dict(self.scores)
        return payload


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    return vec / np.maximum(norm, 1e-9)


def _cosine(query: np.ndarray, anchor: np.ndarray) -> float:
    """``query @ anchor.T`` for two ``(1, d)`` unit vectors."""
    return float((query @ anchor.T).reshape(-1)[0])


def _mean_pool_hidden(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    layer: int = 14,
    max_length: int = 160,
) -> np.ndarray:
    """Mean-pooled Layer 14 vectors ``(len(texts), d)`` for short texts (float32)."""
    enc = tokenizer(
        list(texts), return_tensors="np", padding=True, truncation=True, max_length=max_length
    )
    mask = np.asarray(enc["attention_mask"], dtype=np.float32)
    hidden = hidden_states(model, enc["input_ids"], enc["attention_mask"], layer=layer)
    weights = mask[..., None]
    return (hidden * weights).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-6)


def encode_fulldoc(
    model: Any,
    tokenizer: Any,
    text: str,
    layer: int = 14,
) -> Tuple[np.ndarray, List[List[int]]]:
    """Single Layer 14 forward pass over a whole document (float32 array).

    Returns ``(hidden, offsets)`` for
    :meth:`LatentSignatureClassifier.classify_entity_fulldoc`.
    """
    enc = tokenizer(text, return_tensors="np", return_offsets_mapping=True, truncation=False)
    offsets = [[int(x) for x in pair] for pair in enc["offset_mapping"][0]]
    hidden = hidden_states(model, enc["input_ids"], enc.get("attention_mask"), layer=layer)[0]
    return hidden.astype(np.float32, copy=False), offsets


class LatentSignatureClassifier:
    """Contrastive few-shot classifier over Layer 14 (no surface rules)."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        layer: int = 14,
        exemplars: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.layer = layer
        self.exemplars = exemplars or EXEMPLARS
        self._anchors: Dict[str, np.ndarray] = {}
        self._centers: Dict[Tuple[str, ...], np.ndarray] = {}

    def _anchor(self, class_name: str) -> np.ndarray:
        if class_name not in self._anchors:
            vecs = _mean_pool_hidden(
                self.model, self.tokenizer, self.exemplars[class_name], layer=self.layer
            )
            self._anchors[class_name] = vecs.mean(axis=0, keepdims=True)
        return self._anchors[class_name]

    def _center(self, classes: Sequence[str]) -> np.ndarray:
        key = tuple(classes)
        if key not in self._centers:
            stacked = np.concatenate([self._anchor(name) for name in key], axis=0)
            self._centers[key] = stacked.mean(axis=0, keepdims=True)
        return self._centers[key]

    def _global_center(self) -> np.ndarray:
        """Mean of every exemplar anchor (cross-family reference frame)."""
        key = ("__global__",)
        if key not in self._centers:
            stacked = np.concatenate([self._anchor(name) for name in self.exemplars], axis=0)
            self._centers[key] = stacked.mean(axis=0, keepdims=True)
        return self._centers[key]

    def classify_span(
        self, span_text: str, classes: Sequence[str]
    ) -> Tuple[str, Dict[str, float]]:
        """Literal reading of a bare span (role nouns are self-descriptive).

        The span alone is encoded in the exemplar regime and voted against
        the global frame.  Used as a promotion signal for ``ROLE`` spans:
        a bare title word ("avocats") names its class by itself.
        """
        center = self._global_center()
        query = _l2_normalize(
            _mean_pool_hidden(self.model, self.tokenizer, [span_text], layer=self.layer)
            - center
        )
        scores: Dict[str, float] = {}
        for name in classes:
            anchor = _l2_normalize(self._anchor(name) - center)
            scores[name] = _cosine(query, anchor)
        winner = max(classes, key=lambda name: scores[name])
        return winner, scores

    def classify_window(
        self, window: str, classes: Sequence[str]
    ) -> Tuple[str, Dict[str, float]]:
        """Cosine vote of one window against centred class anchors."""
        center = self._center(classes)
        query = _l2_normalize(
            _mean_pool_hidden(self.model, self.tokenizer, [window], layer=self.layer)
            - center
        )
        scores: Dict[str, float] = {}
        for name in classes:
            anchor = _l2_normalize(self._anchor(name) - center)
            scores[name] = _cosine(query, anchor)
        winner = max(classes, key=lambda name: scores[name])
        return winner, scores

    def classify_entity(
        self,
        text: str,
        start: int,
        end: int,
        classes: Sequence[str],
        windows: Sequence[Tuple[int, int]],
    ) -> Tuple[str, Dict[str, float]]:
        """Ensemble vote over asymmetric context windows (span included).

        Each window is re-encoded in isolation through Layer 14: the query
        shares its encoding regime with the few-shot exemplars.
        """
        votes: Dict[str, float] = {name: 0.0 for name in classes}
        for left, right in windows:
            window = text[max(0, start - left) : start] + " " + text[start:end] + " " + text[end : end + right]
            _, scores = self.classify_window(window, classes)
            for name in classes:
                votes[name] += scores[name]
        for name in classes:
            votes[name] /= max(1, len(windows))
        winner = max(classes, key=lambda name: votes[name])
        return winner, votes

    def classify_entity_fulldoc(
        self,
        start: int,
        end: int,
        classes: Sequence[str],
        windows: Sequence[Tuple[int, int]],
        hidden: np.ndarray,
        offsets: Sequence[Sequence[int]],
        doc_center: Optional[np.ndarray] = None,
    ) -> Tuple[str, Dict[str, float]]:
        """Ensemble vote from full-document Layer 14 states (no re-encoding).

        Queries are mean-pooled token vectors around the span, taken from the
        document's own forward pass, re-centred by the document mean.  Used
        for FINANCE spans, whose sentence-level context survives better in
        full-document states than in isolated windows.
        """
        hidden = np.asarray(hidden, dtype=np.float32)
        center = doc_center if doc_center is not None else hidden.mean(axis=0, keepdims=True)
        votes: Dict[str, float] = {name: 0.0 for name in classes}
        for left, right in windows:
            idx = [
                k
                for k, (start_tok, end_tok) in enumerate(offsets)
                if start_tok < end + right and end_tok > start - left and start_tok != end_tok
            ]
            if not idx:
                continue
            query = _l2_normalize(hidden[idx].mean(axis=0, keepdims=True) - center)
            anchor_center = self._global_center()
            for name in classes:
                anchor = _l2_normalize(self._anchor(name) - anchor_center)
                votes[name] += _cosine(query, anchor)
        for name in classes:
            votes[name] /= max(1, len(windows))
        winner = max(classes, key=lambda name: votes[name])
        return winner, votes


def signature_for_entity(
    text: str,
    start: int,
    end: int,
    label: str,
    classifier: LatentSignatureClassifier,
    fulldoc: Optional[Tuple[np.ndarray, Sequence[Sequence[int]]]] = None,
) -> SemanticSignature:
    """Compute the latent signature of one detected entity.

    ``fulldoc`` optionally carries ``(hidden, offsets)`` from the
    document's own Layer 14 forward pass; FINANCE spans use it (sentence
    context), other families use isolated windows (title/verb locality).
    """
    norm = (label or "").upper()
    signature = SemanticSignature()
    if "FINANCE" in norm or "MONEY" in norm or "MONTANT" in norm or "AMOUNT" in norm:
        if fulldoc is not None:
            hidden, offsets = fulldoc
            winner, scores = classifier.classify_entity_fulldoc(
                start, end, FINANCE_CLASSES, FINANCE_WINDOWS, hidden, offsets
            )
        else:
            winner, scores = classifier.classify_entity(text, start, end, FINANCE_CLASSES, FINANCE_WINDOWS)
        signature.financeClass = winner
        signature.scores = scores
    elif "PERSON" in norm or norm in ("PER", "NOM", "NAME"):
        winner, scores = classifier.classify_entity(text, start, end, PERSON_CLASSES, PERSON_WINDOWS)
        signature.personRole = winner
        signature.scores = scores
    elif norm == "ROLE":
        # Context vote first (titles and verbs precede French role nouns),
        # then the literal reading of the bare title can *promote* a
        # victim-context noun to lawyer ("avocats" in instructions) but
        # never promotes away from magistrate/other (no leak by promotion).
        window_winner, window_scores = classifier.classify_entity(
            text, start, end, PERSON_CLASSES, PERSON_WINDOWS
        )
        span_winner, span_scores = classifier.classify_span(text[start:end], PERSON_CLASSES)
        if window_winner == "lawyer" or (window_winner == "victim" and span_winner == "lawyer"):
            winner: Optional[str] = "lawyer"
        else:
            winner = window_winner
        scores = {
            name: round((window_scores.get(name, 0.0) + span_scores.get(name, 0.0)) / 2.0, 4)
            for name in PERSON_CLASSES
        }
        signature.personRole = winner
        signature.scores = scores
    elif "ORGANIZATION" in norm or norm in ("ORG", "ENTITE", "SOCIETE"):
        winner, scores = classifier.classify_entity(text, start, end, ORG_CLASSES, ORG_WINDOWS)
        signature.orgTier = winner
        signature.scores = scores
    elif "IDENTIFIER" in norm:
        winner, scores = classifier.classify_entity(text, start, end, ID_CLASSES, ID_WINDOWS)
        signature.idKind = winner
        signature.scores = scores
    return signature


def _family_for_label(label: str) -> Optional[Tuple[Sequence[str], Sequence[Tuple[int, int]], str]]:
    """Map a neural NER label to (classes, windows, slot) for batching."""
    norm = (label or "").upper()
    if "FINANCE" in norm or "MONEY" in norm or "MONTANT" in norm or "AMOUNT" in norm:
        return (FINANCE_CLASSES, FINANCE_WINDOWS, "financeClass")
    if "PERSON" in norm or norm in ("PER", "NOM", "NAME"):
        return (PERSON_CLASSES, PERSON_WINDOWS, "personRole")
    if norm == "ROLE":
        return (PERSON_CLASSES, PERSON_WINDOWS, "personRole")
    if "ORGANIZATION" in norm or norm in ("ORG", "ENTITE", "SOCIETE"):
        return (ORG_CLASSES, ORG_WINDOWS, "orgTier")
    if "IDENTIFIER" in norm:
        return (ID_CLASSES, ID_WINDOWS, "idKind")
    return None


def signatures_for_entities(
    text: str,
    entities: Sequence[Any],
    classifier: LatentSignatureClassifier,
    fulldoc: Optional[Tuple[np.ndarray, Sequence[Sequence[int]]]] = None,
    batch_size: int = 64,
) -> List[SemanticSignature]:
    """Batched latent signatures, preserving entity order.

    All isolated windows of all entities are encoded in a few batched
    forward passes; FINANCE spans reuse the document's own Layer 14 states
    when ``fulldoc`` is provided.  One call costs ~2 GPU forwards for a
    typical page, not one per window.
    """
    n = len(entities)
    signatures = [SemanticSignature() for _ in range(n)]

    window_jobs: List[Tuple[int, Sequence[str], str]] = []  # (ent, classes, slot)
    window_texts: List[str] = []
    span_jobs: List[int] = []  # ROLE entities needing a literal span vote
    span_texts: List[str] = []

    for idx, entity in enumerate(entities):
        family = _family_for_label(entity.label)
        if family is None:
            continue
        classes, windows, slot = family
        norm = (entity.label or "").upper()
        if "FINANCE" in norm and fulldoc is not None:
            hidden, offsets = fulldoc
            winner, scores = classifier.classify_entity_fulldoc(
                entity.start, entity.end, classes, windows, hidden, offsets
            )
            setattr(signatures[idx], slot, winner)
            signatures[idx].scores = scores
            continue
        for left, right in windows:
            window_texts.append(
                text[max(0, entity.start - left) : entity.start]
                + " "
                + text[entity.start : entity.end]
                + " "
                + text[entity.end : entity.end + right]
            )
            window_jobs.append((idx, classes, slot))
        if norm == "ROLE":
            span_jobs.append(idx)
            span_texts.append(text[entity.start : entity.end])

    # Batched window encoding.
    window_vecs: List[np.ndarray] = []
    for begin in range(0, len(window_texts), batch_size):
        window_vecs.append(
            _mean_pool_hidden(
                classifier.model,
                classifier.tokenizer,
                window_texts[begin : begin + batch_size],
                layer=classifier.layer,
            )
        )
    encoded_windows = np.concatenate(window_vecs, axis=0) if window_vecs else np.empty((0, 0), np.float32)

    votes: Dict[Tuple[int, str], Dict[str, float]] = {}
    counts: Dict[Tuple[int, str], int] = {}
    for job_pos, (ent_idx, classes, slot) in enumerate(window_jobs):
        key = (ent_idx, slot)
        if key not in votes:
            votes[key] = {name: 0.0 for name in classes}
            counts[key] = 0
        center = classifier._center(classes)
        query = _l2_normalize(encoded_windows[job_pos : job_pos + 1] - center)
        for name in classes:
            anchor = _l2_normalize(classifier._anchor(name) - center)
            votes[key][name] += _cosine(query, anchor)
        counts[key] += 1

    # Batched literal span encoding for ROLE promotion.
    span_vecs: List[np.ndarray] = []
    for begin in range(0, len(span_texts), batch_size):
        span_vecs.append(
            _mean_pool_hidden(
                classifier.model,
                classifier.tokenizer,
                span_texts[begin : begin + batch_size],
                layer=classifier.layer,
            )
        )
    encoded_spans = np.concatenate(span_vecs, axis=0) if span_vecs else np.empty((0, 0), np.float32)
    span_winners: Dict[int, str] = {}
    span_scores: Dict[int, Dict[str, float]] = {}
    global_center = classifier._global_center() if span_jobs else None
    for pos, ent_idx in enumerate(span_jobs):
        query = _l2_normalize(encoded_spans[pos : pos + 1] - global_center)
        scores = {}
        for name in PERSON_CLASSES:
            anchor = _l2_normalize(classifier._anchor(name) - global_center)
            scores[name] = _cosine(query, anchor)
        span_winners[ent_idx] = max(PERSON_CLASSES, key=lambda name: scores[name])
        span_scores[ent_idx] = scores

    for (ent_idx, slot), class_votes in votes.items():
        total = max(1, counts[(ent_idx, slot)])
        averaged = {name: value / total for name, value in class_votes.items()}
        entity = entities[ent_idx]
        norm = (entity.label or "").upper()
        if norm == "ROLE":
            window_winner = max(class_votes, key=lambda name: class_votes[name])
            span_winner = span_winners.get(ent_idx)
            if window_winner == "lawyer" or (
                window_winner == "victim" and span_winner == "lawyer"
            ):
                winner = "lawyer"
            else:
                winner = window_winner
            merged_scores = {
                name: round(
                    (averaged.get(name, 0.0) + span_scores.get(ent_idx, {}).get(name, 0.0)) / 2.0, 4
                )
                for name in PERSON_CLASSES
            }
            signatures[ent_idx].personRole = winner
            signatures[ent_idx].scores = merged_scores
        else:
            winner = max(averaged, key=lambda name: averaged[name])
            setattr(signatures[ent_idx], slot, winner)
            signatures[ent_idx].scores = {k: round(v, 4) for k, v in averaged.items()}

    return signatures
