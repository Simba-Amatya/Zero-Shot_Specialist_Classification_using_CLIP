"""Zero-shot decision rule: cosine similarity -> softmax over the learned temperature."""
from __future__ import annotations
import numpy as np

from .utils import unit


def text_for(T: dict, spec: str, style: str) -> np.ndarray:
    if style == "S4":
        return unit(sum(T[f"{spec}__{s}"] for s in ("S1", "S2", "S3")) / 3.0)
    return T[f"{spec}__{style}"]


def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def predict(img: np.ndarray, txt: np.ndarray, scale: float) -> dict:
    """txt (K,D) -> multiclass ; txt (S,2,D) -> S independent pos/neg pairs (index 0 = positive)."""
    if txt.ndim == 2:
        probs = softmax(scale * img @ txt.T)
        return dict(kind="multiclass", probs=probs, pred=probs.argmax(1))
    probs = softmax(scale * np.einsum("nd,skd->nsk", img, txt))
    return dict(kind="findings", probs=probs, pred_pos=probs[..., 0] > probs[..., 1])


def permute_text(txt: np.ndarray, perm: np.ndarray | None) -> np.ndarray:
    if txt.ndim == 2:
        return txt[perm]
    return txt[:, ::-1, :]      # pos/neg swap is the only derangement of 2 labels


def random_derangement(k: int, rng) -> np.ndarray:
    while True:
        p = rng.permutation(k)
        if not np.any(p == np.arange(k)):
            return p
