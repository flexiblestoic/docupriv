"""Constrained BIOES Viterbi decoding.

Tag-name-driven (works with any label table: ``B-private_person``,
``E-EMAIL``, ``O`` …), numpy-based, dependency-free beyond numpy.

Legal transitions (same-label runs; O boundaries):
  O -> {O, B-c, S-c};  B-c -> {I-c, E-c};  I-c -> {I-c, E-c};
  E-c/S-c -> {O, B-d, S-d}.  START acts like post-boundary; unknown tag
  shapes are treated as O (fail-safe: never spawn from garbage ids). relaxation: any tag may transition to O. The strict rule forced
  entities whose trailing token decoded I-<tag> (e.g. subword digits in
  `250124`) to abort the whole run into all-O (or a trailing I-); start
  constraints are unchanged (O->I/E still forbidden) so stray
  continuations still cannot spawn entities.
"""

from __future__ import annotations

import numpy as np


def _split_tag(tag: str) -> tuple[str, str | None]:
    """'B-private_person' -> ('B', 'private_person'); 'O' -> ('O', None)."""
    if tag == "O":
        return "O", None
    if "-" in tag:
        prefix, _, cls = tag.partition("-")
        if prefix in ("B", "I", "E", "S") and cls:
            return prefix, cls
    return "O", None  # unknown shape: fail-safe O


def _allowed(prev: tuple[str, str | None], cur: tuple[str, str | None]) -> bool:
    p, pc = prev
    c, cc = cur
    if c == "O":
        # S- and E- close normally to O.
        # I- can terminate to O (recovers entities whose trailing
        # subword decoded as I- instead of E-, like digit runs in '250124').
        # B- cannot transition directly to O (a multi-token start with no
        # continuation is invalid BIOES; single-token entities use S-).
        return p in ("O", "E", "S", "START", "I")
    if c in ("B", "S"):
        return p in ("O", "E", "S", "START")
    return (p in ("B", "I")) and pc == cc  # I- / E- continue same class


def viterbi_decode(tags: list[str], probs: np.ndarray) -> np.ndarray:
    """Best legal tag-id path per row. ``probs``: (n_tokens, n_tags)."""
    n, k = probs.shape
    if n == 0:
        return np.zeros(0, dtype=int)
    parts = [_split_tag(t) for t in tags]
    logp = np.log(np.clip(probs, 1e-12, 1.0))
    allow = np.zeros((k + 1, k), dtype=bool)  # row 0 = START
    start = ("START", None)
    for c in range(k):
        allow[0, c] = _allowed(start, parts[c])
        for p in range(k):
            allow[p + 1, c] = _allowed(parts[p], parts[c])
    neg = -1e18
    dp = np.where(allow[0], logp[0], neg)
    back = np.zeros((n, k), dtype=int)
    for t in range(1, n):
        prev = dp[:, None] + np.where(allow[1:], 0.0, neg)
        back[t] = np.argmax(prev, axis=0)
        dp = np.max(prev, axis=0) + logp[t]
    path = np.zeros(n, dtype=int)
    path[n - 1] = int(np.argmax(dp))
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path
