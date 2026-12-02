"""Read one hidden layer as NumPy, from the ONNX package or from a PyTorch model.

The finance probe (``probes.py``) and the latent semantic signatures (``semantic.py``) only need
the layer-14 hidden states of the production model. Two kinds of reader exist:

- the ONNX reader (:class:`docupriv.onnx_production.OnnxLayerReader`), used by the packaged
  application, which exposes ``hidden_layer_states`` and needs no PyTorch;
- a Hugging Face PyTorch model (development and ``lab`` edition), read through
  ``output_hidden_states=True``. PyTorch is imported only on this path.

Both return ``float32`` arrays of shape ``(batch, tokens, hidden)``.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def hidden_states(model: Any, input_ids, attention_mask=None, layer: int = 14) -> np.ndarray:
    """Hidden states of ``layer`` for a tokenised batch (NumPy ``int64`` ids and mask)."""
    if hasattr(model, "hidden_layer_states"):
        return model.hidden_layer_states(input_ids, attention_mask, layer=layer)
    import torch  # development / lab path only

    device = next(model.parameters()).device
    ids = torch.as_tensor(np.asarray(input_ids, dtype=np.int64), device=device)
    inputs = {"input_ids": ids}
    if attention_mask is not None:
        inputs["attention_mask"] = torch.as_tensor(np.asarray(attention_mask, dtype=np.int64), device=device)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)
    if was_training:
        model.train()
    return outputs.hidden_states[layer].to(torch.float32).cpu().numpy()


def load_arrays(path) -> dict[str, Any]:
    """Load a small mechanistic asset as NumPy: ``<name>.npz`` if present, else the ``.pt`` file.

    The packaged application ships the ``.npz`` copies (made by
    the model-preparation tools, not published) and has no PyTorch; the ``.pt`` fallback keeps
    development checkouts without the ``.npz`` files working. Scalars come back as Python values,
    tensors as ``float32``/integer arrays.
    """
    from pathlib import Path

    path = Path(path)
    npz = path.with_suffix(".npz")
    if npz.is_file():
        with np.load(npz, allow_pickle=False) as data:
            out: dict[str, Any] = {}
            for key in data.files:
                value = data[key]
                out[key] = value.item() if value.ndim == 0 else value
            return out
    import torch

    raw = torch.load(str(path), map_location="cpu", weights_only=True)
    out = {}
    for key, value in raw.items():
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu()
            out[key] = value.item() if value.ndim == 0 else value.numpy()
        else:
            out[key] = value
    return out
