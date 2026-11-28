"""Every metric is a small numpy function that can be unit-tested against hand-computed toys."""
from __future__ import annotations
import numpy as np
from scipy.stats import rankdata

# ---------- binary (disease vs benign), batched over bootstrap weight rows -------------------
def se_sp(y, p, m, W):
    """y,p,m: (N,S) bool [truth, predicted-disease, valid]; W: (B,N) weights.
    Returns Se, Sp of shape (B,), averaged over the S subtasks (S=5 for CheXpert)."""
    y, p, m = (np.asarray(a, bool) for a in (y, p, m))
    pos, neg = (m & y).astype(float), (m & ~y).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = (W @ (pos * p)) / (W @ pos)
        sp = (W @ (neg * ~p)) / (W @ neg)
    return np.nanmean(se, 1), np.nanmean(sp, 1)


def accuracy_binary(y, p, m, W):
    y, p, m = (np.asarray(a, bool) for a in (y, p, m))
    with np.errstate(divide="ignore", invalid="ignore"):
        acc = (W @ (m & (y == p)).astype(float)) / (W @ m.astype(float))
    return np.nanmean(acc, 1)


def worst_class_recall(se, sp):
    return np.minimum(se, sp)


def balanced_accuracy_binary(se, sp):
    return (np.asarray(se) + np.asarray(sp)) / 2


def harms(se, sp):
    """H- = disease called benign, H+ = benign called disease (Eq. 4)."""
    return 1 - np.asarray(se), 1 - np.asarray(sp)


# ---------- multiclass -----------------------------------------------------------------------
def weighted_confusion(W, true, pred, K):
    P = np.eye(K)[pred]
    out = np.zeros((W.shape[0], K, K))
    for t in range(K):
        out[:, t, :] = W @ (P * (true == t)[:, None].astype(float))
    return out


def mc_metrics(C):
    """C: (...,K,K) confusion, rows = truth. Returns acc, balanced accuracy, macro-F1, per-class recall."""
    tp = np.einsum("...kk->...k", C)
    support, predicted = C.sum(-1), C.sum(-2)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall, prec = tp / support, tp / predicted
        f1 = 2 * prec * recall / (prec + recall)
        acc = tp.sum(-1) / C.sum((-1, -2))
    f1 = np.where(np.isnan(f1), 0.0, f1)
    return dict(acc=acc, bal_acc=np.nanmean(recall, -1), macro_f1=f1.mean(-1), recall=recall)


# ---------- calibration (Eq. 5) --------------------------------------------------------------
def ece(conf, correct, n_bins=10, mask=None):
    conf, correct = np.asarray(conf, float).ravel(), np.asarray(correct, float).ravel()
    if mask is not None:
        k = np.asarray(mask, bool).ravel(); conf, correct = conf[k], correct[k]
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    tot, rows = 0.0, []
    for b in range(n_bins):
        s = idx == b
        n = int(s.sum())
        if n:
            a, c = correct[s].mean(), conf[s].mean()
            tot += n / len(conf) * abs(a - c)
            rows.append((b, n, a, c))
        else:
            rows.append((b, 0, np.nan, np.nan))
    return tot, rows


# ---------- rank statistics ------------------------------------------------------------------
def spearman(a, b):
    """Spearman rho over the last axis (average ranks for ties); NaN if either ranking is constant."""
    ra, rb = rankdata(a, axis=-1), rankdata(b, axis=-1)
    ra = ra - ra.mean(-1, keepdims=True); rb = rb - rb.mean(-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (ra * rb).sum(-1) / np.sqrt((ra ** 2).sum(-1) * (rb ** 2).sum(-1))
