"""Exact prevalence sweep: Eq. (1)-(3)."""
from __future__ import annotations
import numpy as np


def prevalence_weights(y: np.ndarray, pi: float) -> np.ndarray:
    """Eq. 1. y: (N,) bool. Disease images get pi/pi0, benign get (1-pi)/(1-pi0)."""
    y = np.asarray(y, bool)
    pi0 = y.mean()
    return np.where(y, pi / pi0, (1 - pi) / (1 - pi0))


def acc_at(se, sp, pi):
    """Eq. 2 - exact weighted accuracy at prevalence pi."""
    return pi * np.asarray(se) + (1 - pi) * np.asarray(sp)


def floor_acc(pi):
    return 1 - np.asarray(pi)


def floor_crossing(se, sp):
    """Eq. 3 - prevalence below which accuracy falls under 'always benign'. NaN if the model IS the floor."""
    se, sp = np.asarray(se, float), np.asarray(sp, float)
    den = 1 + se - sp
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, (1 - sp) / den, np.nan)
