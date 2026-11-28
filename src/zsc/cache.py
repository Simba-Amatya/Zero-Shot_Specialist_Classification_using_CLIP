"""Read-only access to cached embeddings (identical layout for real and demo mode).

cache/meta/<spec>.csv            metadata, one row per image
cache/<model>/<spec>.npy         (N, D) L2-normalised image embeddings, rows aligned with meta
cache/<model>/text.npz           '<spec>__S1|S2|S3' -> (K,D) or (5,2,D); 'route' (4,D); 'logit_scale'
cache/<model>/controls.npz       'grey' (1,D), 'noise' (n,D)
cache/<model>/imagenet_val.npz   'emb' (M,D), 'label' (M,)
cache/<model>/imagenet_text.npy  (1000, D) 80-template class embeddings (Gate 1)
"""
from __future__ import annotations
import numpy as np, pandas as pd

from .data import meta_path


class Cache:
    def __init__(self, cfg):
        self.cfg = cfg
        self.root = cfg["_cache"]
        self._m, self._i, self._t, self._c, self._n = {}, {}, {}, {}, {}

    def meta(self, spec):
        if spec not in self._m:
            p = meta_path(self.cfg, spec)
            if not p.exists():
                raise FileNotFoundError(f"{p} missing - run scripts/00_verify_data.py first")
            self._m[spec] = pd.read_csv(p)
        return self._m[spec]

    def img(self, model, spec):
        k = (model, spec)
        if k not in self._i:
            p = self.root / model / f"{spec}.npy"
            if not p.exists():
                raise FileNotFoundError(f"{p} missing - run scripts/01_embed.py")
            a = np.load(p).astype(np.float32)
            assert len(a) == len(self.meta(spec)), f"{p}: {len(a)} embeddings but {len(self.meta(spec))} metadata rows"
            self._i[k] = a
        return self._i[k]

    def text(self, model):
        if model not in self._t:
            z = np.load(self.root / model / "text.npz")
            self._t[model] = {k: z[k] for k in z.files}
        return self._t[model]

    def controls(self, model):
        if model not in self._c:
            z = np.load(self.root / model / "controls.npz")
            self._c[model] = {k: z[k] for k in z.files}
        return self._c[model]

    def imagenet(self, model):
        if model not in self._n:
            z = np.load(self.root / model / "imagenet_val.npz")
            self._n[model] = (z["emb"].astype(np.float32), z["label"])
        return self._n[model]

    def imagenet_text(self, model):
        return np.load(self.root / model / "imagenet_text.npy").astype(np.float32)
