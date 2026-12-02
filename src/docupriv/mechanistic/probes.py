"""Dense mechanistic finance detection on Qwen3 Layer 14.

Detects FINANCE spans **without any surface pattern** (no currency regular
expression, no keyword list, no amount shape):

1. **Dense extraction** -- the residual tensor ``H_14`` (N x 2048) is computed
   for every token of the document in a single forward pass.
2. **Token scoring** -- each token ``i`` receives a mechanistic score
   ``s_i = sigmoid(w^T h_i + b)`` from the calibrated linear probe.
3. **Numeric-run segmentation** -- maximal runs of tokens whose surface holds
   no alphabetic character (digits, separators, symbols) are enumerated from
   the tokenizer offset mapping.  A run is kept only if it holds a digit.
   Newlines always split runs.  This step is purely structural: it applies
   identically to amounts, SIRET, IBAN, dates or article numbers.
4. **Neural gating** -- each run (plus its high-scoring right affix, e.g. the
   currency word the model itself associates with the amount) is confirmed by
   mean-pooling its ``H_14`` vectors -- exactly the regime the probe was
   trained on -- and kept iff ``s_span >= threshold``.
5. **Span reconstruction** -- kept spans are projected to characters through
   the standard tokenizer offset mapping, with sub-word (BPE) fragments
   merged and leading/trailing non-alphanumeric tokens trimmed.

The finance-vs-identifier decision is therefore 100% driven by the internal
activation geometry: identifier-shaped digit groups (NIR, SIREN/SIRET, IBAN,
RG, facture codes, law articles, dates, phone numbers) score ~0.0 while
monetary amounts score >= 0.9, with a wide empty margin in between.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np

from docupriv.detection import DetectedEntity
from docupriv.mechanistic.layer_reader import hidden_states, load_arrays

DEFAULT_PROBE_PATH = Path(__file__).resolve().parent / "assets" / "finance_probe_layer14.pt"
DEFAULT_0P6B_PROBE_PATH = Path(__file__).resolve().parent / "assets" / "finance_probe_layer14_0p6b.pt"


def _asset_exists(path: Path) -> bool:
    """True if the asset or its ``.npz`` copy is present (the application ships only ``.npz``)."""
    return path.exists() or path.with_suffix(".npz").exists()


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp = math.exp(logit)
    return exp / (1.0 + exp)


class LinearFinanceProbe:
    """Linear probe on Layer 14 hidden states (d=1024 or d=2048) separating finances from identifiers."""

    def __init__(self, probe_path: str | Path | None = None, threshold: float = 0.5, feature_dim: int | None = None):
        if probe_path is not None:
            path = Path(probe_path)
        elif feature_dim == 1024 and _asset_exists(DEFAULT_0P6B_PROBE_PATH):
            path = DEFAULT_0P6B_PROBE_PATH
        else:
            path = DEFAULT_PROBE_PATH

        if not _asset_exists(path):
            raise FileNotFoundError(f"Probe checkpoint not found at {path}")

        self.threshold = threshold
        self._load_probe(path)

    def _load_probe(self, path: Path) -> None:
        # ``.npz`` copy when shipped (packaged application, no PyTorch), else the ``.pt`` file.
        data = load_arrays(path)
        self.layer = int(data.get("layer", 14))
        self.weight = np.asarray(data["weight"], dtype=np.float32).reshape(-1)
        self.bias = float(data["bias"])
        self.feature_dim = int(data.get("feature_dim", self.weight.shape[-1]))

    def score_vector(self, hidden_vec) -> float:
        """Compute the logistic probability of FINANCE for one hidden vector (d=1024 or 2048)."""
        vec = np.asarray(hidden_vec, dtype=np.float32).reshape(-1)
        logit = float(np.dot(vec, self.weight)) + self.bias
        return _sigmoid(logit)

    def score_tokens(self, hidden) -> np.ndarray:
        """Score every token of a dense ``(N, d)`` residual matrix.

        Returns a ``(N,)`` array of FINANCE probabilities, one per token.
        No text, keyword or pattern is consulted here.
        """
        logits = np.asarray(hidden, dtype=np.float32) @ self.weight + np.float32(self.bias)
        return 1.0 / (1.0 + np.exp(-logits))

    # -- dense helpers ----------------------------------------------------

    @staticmethod
    def _surface(text: str, span: Tuple[int, int]) -> str:
        return text[span[0] : span[1]]

    @staticmethod
    def _is_structural_token(surface: str) -> bool:
        """A token is structural when it holds no alphabetic character.

        Digits, whitespace, punctuation and symbols qualify; words (including
        currency words such as "euros") do not.  This is a script property of
        the Unicode surface, not a finance pattern.
        """
        return bool(surface) and not any(ch.isalpha() for ch in surface)

    @staticmethod
    def _has_digit(surface: str) -> bool:
        return any(ch.isdigit() for ch in surface)

    #: Characters that always split numeric runs (markdown and clause
    #: separators).  They never occur inside amounts or identifiers, so
    #: splitting on them only separates distinct spans ("2026 : **8 450").
    _RUN_BREAK_CHARS = frozenset({":", "*"})

    def _numeric_runs(
        self, text: str, offsets: List[Tuple[int, int]]
    ) -> List[List[int]]:
        """Enumerate maximal runs of structural tokens holding at least one digit.

        Newline characters always split runs; zero-length (special) tokens are
        skipped.  Runs are tokenizer-level segments, blind to meaning.
        """
        runs: List[List[int]] = []
        current: List[int] = []
        has_digit = False

        def flush() -> None:
            if current and has_digit:
                runs.append(list(current))

        for idx, (start, end) in enumerate(offsets):
            if end <= start:
                continue
            surface = text[start:end]
            if "\n" in surface:
                flush()
                current = []
                has_digit = False
                continue
            if not self._is_structural_token(surface):
                flush()
                current = []
                has_digit = False
                continue
            if any(ch in self._RUN_BREAK_CHARS for ch in surface):
                flush()
                current = []
                has_digit = False
                continue
            current.append(idx)
            if self._has_digit(surface):
                has_digit = True
        flush()
        return runs

    #: Leading tokens stripped for span hygiene (markdown, quotes, brackets).
    _TRIM_LEADING = set(" \t\r\n(*[{\u00ab\u2013\u2014-#>\"'")
    #: Trailing tokens stripped for span hygiene (sentence punctuation).
    _TRIM_TRAILING = set(" \t\r\n.,;:!?*)]}\u00bb\"'")

    @staticmethod
    def _trim_run(
        text: str, offsets: List[Tuple[int, int]], run: List[int]
    ) -> List[int]:
        """Drop surrounding whitespace, markdown and sentence punctuation.

        Currency symbols and acronyms (``€``, ``TTC``) survive: they hold no
        lowercase letter and are not sentence punctuation.  This is
        tokenizer-level hygiene, uniform across amounts and identifiers.
        """
        lo, hi = 0, len(run)
        while lo < hi:
            surface = text[offsets[run[lo]][0] : offsets[run[lo]][1]]
            if not surface or any(ch not in LinearFinanceProbe._TRIM_LEADING for ch in surface):
                break
            lo += 1
        while hi > lo:
            surface = text[offsets[run[hi - 1]][0] : offsets[run[hi - 1]][1]]
            if not surface or any(ch not in LinearFinanceProbe._TRIM_TRAILING for ch in surface):
                break
            hi -= 1
        trimmed = run[lo:hi]
        if not any(
            any(ch.isdigit() for ch in text[offsets[k][0] : offsets[k][1]])
            for k in trimmed
        ):
            return []
        return trimmed

    def detect_in_text(
        self,
        text: str,
        model: Any,
        tokenizer: Any,
        device: Any = None,
        threshold: float | None = None,
    ) -> List[DetectedEntity]:
        """Detect FINANCE entities by dense Layer 14 scoring (zero regex).

        A single forward pass scores every token; numeric runs are proposed
        structurally, extended with their high-scoring right affix, then
        confirmed by span-level probe scoring before offset-mapping
        reconstruction. ``model`` is the ONNX layer reader or a PyTorch model
        (see ``layer_reader.hidden_states``); ``device`` is kept for
        compatibility and ignored (the PyTorch model's own device is used).
        """
        del device
        thresh = threshold if threshold is not None else self.threshold
        if not text or not text.strip():
            return []

        enc = tokenizer(text, return_tensors="np", return_offsets_mapping=True, truncation=False)
        offsets = [tuple(int(x) for x in pair) for pair in enc["offset_mapping"][0]]
        hidden_layer = hidden_states(
            model, enc["input_ids"], enc.get("attention_mask"), layer=self.layer
        )[0].astype(np.float32, copy=False)
        if hidden_layer.shape[-1] != self.feature_dim:
            if hidden_layer.shape[-1] == 1024 and DEFAULT_0P6B_PROBE_PATH.exists():
                self._load_probe(DEFAULT_0P6B_PROBE_PATH)
            elif hidden_layer.shape[-1] == 2048 and DEFAULT_PROBE_PATH.exists():
                self._load_probe(DEFAULT_PROBE_PATH)
        token_scores = self.score_tokens(hidden_layer).tolist()
        n_tokens = hidden_layer.shape[0]

        # Right-affix gate: at most two following tokens, each strongly
        # finance-flavoured on its own (the model decides which words
        # qualify; currency symbols and acronyms do).  Tokens holding a
        # lowercase letter are never absorbed: the probe flavours whole
        # finance sentences, and without this guard context words ("jours",
        # "points") would merge into amounts.  No list is consulted.
        affix_threshold = 0.95
        max_affix = 2

        def _affixable(surface: str) -> bool:
            return not any(ch.islower() for ch in surface)

        detected: List[DetectedEntity] = []
        for run in self._numeric_runs(text, offsets):
            trimmed = self._trim_run(text, offsets, run)
            if not trimmed:
                continue

            # Extend right with high-scoring affix tokens (currency words).
            extended = list(trimmed)
            cursor = trimmed[-1] + 1
            while len(extended) - len(trimmed) < max_affix and cursor < n_tokens:
                start_c, end_c = offsets[cursor]
                if end_c <= start_c:
                    cursor += 1
                    continue
                surface = text[start_c:end_c]
                if "\n" in surface or self._has_digit(surface):
                    break
                if token_scores[cursor] < affix_threshold or not _affixable(surface):
                    break
                extended.append(cursor)
                cursor += 1
            # Drop a trailing affix that is pure punctuation/space.
            while len(extended) > len(trimmed):
                surface = text[offsets[extended[-1]][0] : offsets[extended[-1]][1]]
                if any(ch.isalnum() for ch in surface):
                    break
                extended.pop()

            span_vec = hidden_layer[extended].mean(axis=0)
            prob = self.score_vector(span_vec)
            if prob < thresh:
                continue

            start_char = offsets[extended[0]][0]
            end_char = offsets[extended[-1]][1]
            span_text = text[start_char:end_char].strip()
            if not span_text or not any(ch.isdigit() for ch in span_text):
                continue
            # Re-anchor offsets after stripping surrounding whitespace.
            leading = len(span_text) - len(span_text.lstrip())
            trailing = len(span_text) - len(span_text.rstrip())
            span_text = span_text.strip()
            start_char += leading
            end_char -= trailing

            detected.append(
                DetectedEntity(
                    label="FINANCE",
                    start=start_char,
                    end=end_char,
                    text=span_text,
                    confidence=round(prob, 4),
                    source="linear_probe_layer14",
                )
            )

        detected.sort(key=lambda e: (e.start, e.end))
        return detected
