"""ONNX INT8 runtime for the production model ``qwen3_bi_0.6b_v9_long``.

The model package (published as a release asset) lives in ``models/onnx_v9_long/``:
``model_int8.onnx`` (+ ``.data``), tokenizer, ``config.json`` and ``manifest.json``. The graph takes
``input_ids``, ``attention_mask`` and ``steer_delta`` (the production steering vector, added after
decoder layer ``steer_layer``) and returns ``logits`` and ``hidden_l14`` (the layer-14 states read
by the finance probe and the semantic signatures).

Format choice (``DOCUPRIV_MODEL_FORMAT``, environment or ``.env``):
- ``onnx_int8``: use the ONNX package (error if it is missing);
- ``torch``: use the PyTorch weights;
- unset / ``auto``: ``onnx_int8`` in the ``release`` edition when the package is present,
  ``torch`` otherwise (``lab`` keeps PyTorch for the research tools).

Every shipped file is checked against the SHA-256 recorded in ``manifest.json`` before the first
load; a mismatch refuses the package (a corrupted or altered model is never run).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import numpy as np

from .paths import resource_root

logger = logging.getLogger(__name__)

FORMAT_ID = "docupriv-onnx-int8-v1"
INT8_MODEL = "model_int8.onnx"
MANIFEST = "manifest.json"
_FORMATS = ("auto", "torch", "onnx_int8")
_VERIFIED: dict[tuple[str, int, int], dict] = {}


def default_package_dir() -> Path:
    return resource_root() / "models" / "onnx_v9_long"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(package_dir: Path, meta: dict, files: list[str]) -> Path:
    """Record size and SHA-256 of ``files`` (relative to ``package_dir``) with ``meta``."""
    payload = dict(meta)
    payload["files"] = {
        name: {"size": (package_dir / name).stat().st_size, "sha256": _sha256(package_dir / name)}
        for name in files
    }
    path = package_dir / MANIFEST
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def package_present(package_dir: Path | None = None) -> bool:
    package_dir = Path(package_dir or default_package_dir())
    return (package_dir / MANIFEST).is_file() and (package_dir / INT8_MODEL).is_file()


def verify_package(package_dir: Path | None = None) -> dict:
    """Return the manifest after checking every listed file; raise ``RuntimeError`` otherwise."""
    package_dir = Path(package_dir or default_package_dir())
    manifest_path = package_dir / MANIFEST
    try:
        stat = manifest_path.stat()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"ONNX package manifest unreadable: {manifest_path}") from exc
    key = (str(package_dir.resolve()), stat.st_mtime_ns, stat.st_size)
    if key in _VERIFIED:
        return _VERIFIED[key]
    if manifest.get("format") != FORMAT_ID:
        raise RuntimeError(f"unsupported ONNX package format: {manifest.get('format')!r}")
    files = manifest.get("files") or {}
    if INT8_MODEL not in files:
        raise RuntimeError(f"manifest does not list {INT8_MODEL}")
    for name, expected in files.items():
        path = package_dir / name
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise RuntimeError(f"invalid file name in manifest: {name!r}")
        if not path.is_file() or path.stat().st_size != int(expected["size"]):
            raise RuntimeError(f"ONNX package file missing or wrong size: {name}")
        if _sha256(path) != expected["sha256"]:
            raise RuntimeError(f"ONNX package file failed its integrity check: {name}")
    _VERIFIED[key] = manifest
    return manifest


def _setting(key: str) -> str | None:
    from .edition import _read_dotenv_value

    return os.environ.get(key) or _read_dotenv_value(key)


def resolve_model_format(package_dir: Path | None = None) -> str:
    """``torch`` or ``onnx_int8`` for the production detector (see module docstring)."""
    from .edition import is_release

    raw = (_setting("DOCUPRIV_MODEL_FORMAT") or "auto").strip().lower()
    if raw not in _FORMATS:
        logger.warning("DOCUPRIV_MODEL_FORMAT=%r unknown, using auto", raw)
        raw = "auto"
    if raw != "auto":
        return raw
    return "onnx_int8" if is_release() and package_present(package_dir) else "torch"


class SteeredSession:
    """ORT session exposing the two-input interface the detectors call (``input_ids``, ``attention_mask``).

    ``steer_delta`` is filled from ``delta_fn`` and only ``logits`` is returned, so the generic
    chunked decode path of the detectors runs unchanged.
    """

    def __init__(self, session, delta_fn: Callable[[], np.ndarray]) -> None:
        self.session = session
        self._delta_fn = delta_fn

    def get_inputs(self):
        return [item for item in self.session.get_inputs() if item.name != "steer_delta"]

    def run(self, output_names, feeds):
        del output_names
        ids = np.asarray(feeds["input_ids"], dtype=np.int64)
        mask = np.asarray(feeds.get("attention_mask", np.ones_like(ids)), dtype=np.int64)
        delta = np.asarray(self._delta_fn(), dtype=np.float32)
        (logits,) = run_unpadded(
            lambda i, m: self.session.run(["logits"], {"input_ids": i, "attention_mask": m, "steer_delta": delta}),
            ids, mask)
        return [logits]


def run_unpadded(run: Callable, ids: np.ndarray, mask: np.ndarray) -> list[np.ndarray]:
    """Call ``run(ids, mask)`` on unpadded sequences only and restore the batch layout.

    The graph's fused attention has no padding mask, so a
    padded batch is run row by row on its real tokens; padded positions come back as zeros.
    """
    if mask.all():
        return list(run(ids, mask))
    results: list[np.ndarray] | None = None
    for row in range(ids.shape[0]):
        keep = np.flatnonzero(mask[row])
        if keep.size == 0:
            continue
        outs = run(ids[row:row + 1, keep], np.ones((1, keep.size), dtype=np.int64))
        if results is None:
            results = [np.zeros(ids.shape + out.shape[2:], dtype=out.dtype) for out in outs]
        for target, out in zip(results, outs):
            target[row, keep] = out[0]
    if results is None:
        raise ValueError("attention_mask masks every token")
    return results


class OnnxLayerReader:
    """Unsteered layer-14 reader over the ONNX graph, in NumPy (no PyTorch).

    The finance probe and the semantic signatures read the hidden states of layer
    ``hidden_layer`` through :func:`docupriv.mechanistic.layer_reader.hidden_states`, which calls
    :meth:`hidden_layer_states` here. The whole input is read in one pass: the fused attention keeps
    memory linear in the length (about 2.5 GB at 16k tokens).
    """

    def __init__(self, session, hidden_layer: int, hidden_size: int, num_layers: int) -> None:
        self.session = session
        self.hidden_layer = int(hidden_layer)
        self.config = SimpleNamespace(hidden_size=int(hidden_size), num_hidden_layers=int(num_layers))
        self._zero = np.zeros(int(hidden_size), dtype=np.float32)
        self._last: tuple[bytes, np.ndarray] | None = None
        self._lock = threading.Lock()

    def _run(self, ids: np.ndarray, mask: np.ndarray):
        return self.session.run(None, {"input_ids": ids, "attention_mask": mask, "steer_delta": self._zero})

    def hidden_layer_states(self, input_ids, attention_mask=None, layer: int | None = None) -> np.ndarray:
        """``(batch, tokens, hidden)`` float32 states of the exported layer; padded positions are 0."""
        if layer is not None and int(layer) != self.hidden_layer:
            raise IndexError(f"only layer {self.hidden_layer} is exported to ONNX (asked {layer})")
        ids = np.asarray(input_ids, dtype=np.int64)
        mask = np.ones_like(ids) if attention_mask is None else np.asarray(attention_mask, dtype=np.int64)
        key = ids.tobytes() + b"|" + mask.tobytes() + repr(ids.shape).encode()
        with self._lock:
            if self._last is not None and self._last[0] == key:
                return self._last[1]
        _, hidden = run_unpadded(self._run, ids, mask)
        hidden = np.asarray(hidden, dtype=np.float32)
        with self._lock:
            # The finance probe and the semantic signatures encode the same document.
            self._last = (key, hidden)
        return hidden


_LOAD_LOCK = threading.Lock()
_PACKAGES: dict[tuple[str, int | None], SimpleNamespace] = {}


def load_package(package_dir: Path | None = None, threads: int | None = None) -> SimpleNamespace:
    """Verify then open the package once per process: ORT session, tokenizer, id2label, manifest.

    Thread safe and cached. The desktop bridge preloads the model in a background thread while a
    document may already be processed by another detector instance: without the lock both threads
    imported ``transformers`` at the same time, and on Windows one of them saw a partly initialised
    module (``cannot import name 'PreTrainedTokenizerFast'``). The cache also keeps a single ORT
    session (about 0.7 GB) instead of one per detector instance. ORT sessions accept concurrent
    ``run`` calls.
    """
    package_dir = Path(package_dir or default_package_dir())
    key = (str(package_dir.resolve()), int(threads) if threads else None)
    with _LOAD_LOCK:
        cached = _PACKAGES.get(key)
        if cached is None:
            cached = _PACKAGES[key] = _open_package(package_dir, threads)
        return cached


def _open_package(package_dir: Path, threads: int | None) -> SimpleNamespace:
    import onnxruntime as ort
    from transformers import PreTrainedTokenizerFast

    manifest = verify_package(package_dir)
    config = json.loads((package_dir / "config.json").read_text(encoding="utf-8"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(package_dir / "tokenizer.json"))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        options.intra_op_num_threads = int(threads)
    session = ort.InferenceSession(
        str(package_dir / INT8_MODEL), sess_options=options, providers=["CPUExecutionProvider"])
    return SimpleNamespace(
        session=session,
        tokenizer=tokenizer,
        id2label={int(k): str(v) for k, v in config["id2label"].items()},
        num_layers=int(config.get("num_hidden_layers", 28)),
        manifest=manifest,
    )
