"""Metric unit tests against hand-computed toy answers (Gate 1)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zsc import metrics as M, prevalence as PV
from zsc.bootstrap import cluster_weights


def toy():
    # 10 images: 4 disease, 6 benign. Se = 3/4, Sp = 4/6
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], bool)
    p = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 1], bool)
    return y[:, None], p[:, None], np.ones((10, 1), bool)


def test_se_sp_hand():
    y, p, m = toy()
    se, sp = M.se_sp(y, p, m, np.ones((1, 10)))
    assert np.isclose(se[0], 0.75) and np.isclose(sp[0], 4 / 6)
    assert np.isclose(M.accuracy_binary(y, p, m, np.ones((1, 10)))[0], 0.7)
    assert np.isclose(M.worst_class_recall(se, sp)[0], 4 / 6)
    h_minus, h_plus = M.harms(se, sp)
    assert np.isclose(h_minus[0], 0.25) and np.isclose(h_plus[0], 1 / 3)


def test_mask_ignores_invalid_rows():
    y, p, m = toy(); m = m.copy(); m[0] = False
    se, _ = M.se_sp(y, p, m, np.ones((1, 10)))
    assert np.isclose(se[0], 2 / 3)


def test_multiclass_toy():
    C = np.array([[8, 2, 0], [1, 4, 0], [0, 1, 4]], float)           # rows = truth
    r = M.mc_metrics(C)
    assert np.isclose(r["acc"], 16 / 20)
    assert np.allclose(r["recall"], [0.8, 0.8, 0.8])
    assert np.isclose(r["bal_acc"], 0.8)
    prec = np.array([8 / 9, 4 / 7, 1.0]); f1 = 2 * prec * 0.8 / (prec + 0.8)
    assert np.isclose(r["macro_f1"], f1.mean())


def test_confusion_builder():
    true = np.array([0, 0, 1, 2]); pred = np.array([0, 1, 1, 2])
    C = M.weighted_confusion(np.ones((1, 4)), true, pred, 3)[0]
    assert np.array_equal(C, [[1, 1, 0], [0, 1, 0], [0, 0, 1]])


def test_ece_perfect_and_overconfident():
    assert M.ece(np.array([1.0, 1.0]), np.array([1, 1]))[0] == 0
    e, _ = M.ece(np.full(10, 0.95), np.array([1] * 5 + [0] * 5))
    assert np.isclose(e, 0.45)


def test_spearman():
    assert np.isclose(M.spearman(np.arange(5.0), np.arange(5.0)), 1)
    assert np.isclose(M.spearman(np.arange(5.0), -np.arange(5.0)), -1)
    assert np.isnan(M.spearman(np.arange(5.0), np.ones(5)))


def test_eq3_and_worked_example():
    assert np.isclose(PV.floor_crossing(0.9, 0.9), 0.10)            # the proposal's example
    assert np.isnan(PV.floor_crossing(0.0, 1.0))                    # the model IS the floor
    se, sp, pi = 0.7, 0.8, 0.3
    star = PV.floor_crossing(se, sp)
    assert np.isclose(PV.acc_at(se, sp, star), 1 - star)            # accuracies equal at the crossing


def test_reweighting_exact():
    rng = np.random.default_rng(0)
    y = rng.random(5000) < 0.2; p = np.where(rng.random(5000) < 0.8, y, ~y)
    se, sp = p[y].mean(), (~p[~y]).mean()
    for pi in (0.01, 0.05, 0.5):
        w = PV.prevalence_weights(y, pi)
        wacc = (w * (y == p)).sum() / w.sum()
        assert np.isclose(wacc, PV.acc_at(se, sp, pi))
        assert np.isclose((w * y).sum() / w.sum(), pi)              # effective prevalence hits the target
    assert np.allclose(PV.prevalence_weights(y, y.mean()), 1.0)     # natural prevalence -> unit weights


def test_cluster_bootstrap_keeps_lesions_together():
    clusters = np.array(["a", "a", "b", "c", "c", "c"]); W = cluster_weights(clusters, 50, np.random.default_rng(1))
    assert W.shape == (50, 6) and (W[:, 0] == W[:, 1]).all() and (W[:, 3] == W[:, 5]).all()
    assert np.allclose(W[:, [0, 2, 3]].sum(1), 3)                   # 3 clusters drawn each time
