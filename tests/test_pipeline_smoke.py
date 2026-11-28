"""End-to-end smoke test on tiny synthetic data in a temporary directory."""
import sys, tempfile, copy
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zsc.config import load_config
from zsc import synthetic, analysis as AN
from zsc.cache import Cache


def test_smoke_pipeline():
    cfg = load_config(demo=True)
    cfg = copy.deepcopy(cfg)
    tmp = Path(tempfile.mkdtemp()); cfg["_cache"] = tmp / "cache"; cfg["_results"] = tmp / "res"
    cfg["demo"].update(n_ham=600, n_lc=500, n_chexpert_test=120, n_chexpert_dev=60, n_oos=100); cfg["analysis"]["bootstrap_n"] = 20
    (cfg["_cache"]).mkdir(parents=True); (cfg["_results"]).mkdir(parents=True)
    synthetic.generate(cfg)
    cache = Cache(cfg)
    rep, _, _ = AN.run_grid(cache, cfg, "test")
    assert len(rep) == 3 * 2 * 4
    g = AN.grid_table(rep, cfg)
    h = g[(g.prev == "50%") & (g.model != AN.FLOOR)]
    assert np.allclose(h["acc"], h["bal_acc"])                      # Gate 3 sanity check
    pooled, strat, _ = AN.rank_corr_tables(rep, cfg)
    assert len(pooled) == 4 and {"specialty", "style", "model"} <= set(strat.dimension)
