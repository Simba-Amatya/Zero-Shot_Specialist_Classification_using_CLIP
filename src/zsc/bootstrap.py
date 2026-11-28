"""Cluster bootstrap. One weight matrix W (B,N) per specialty is shared by EVERY configuration,
so all comparisons between configurations are paired (same images, same resamples)."""
from __future__ import annotations
import warnings
import numpy as np


def cluster_weights(clusters, B: int, rng) -> np.ndarray:
    _, inv = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    nc = inv.max() + 1
    counts = rng.multinomial(nc, np.full(nc, 1.0 / nc), size=B)     # clusters drawn with replacement
    return counts[:, inv].astype(np.float64)                         # every image inherits its cluster's weight


def percentile_ci(x, ci=0.95, axis=0):
    a = (1 - ci) / 2 * 100
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN = the model IS the floor (pi* undefined)
        return np.nanpercentile(x, a, axis=axis), np.nanpercentile(x, 100 - a, axis=axis)
