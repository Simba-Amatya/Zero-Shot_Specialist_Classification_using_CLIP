"""Gate 3 - the primary experiment is complete and its sanity checks hold on the FULL grid."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from zsc.utils import setup, banner
from zsc import gates as G, analysis as AN
from zsc.gates import PASS, FAIL, SKIP, MANUAL


def extra(p):
    p.add_argument("--allow-todo", action="store_true")


a, cfg = setup("Gate 3", extra)
banner("GATE 3 - primary experiment" + ("  [SYNTHETIC DEMO]" if cfg["is_demo"] else ""))
R, g = cfg["_results"], G.Gate("gate3", "The primary experiment", cfg)
grid = pd.read_csv(R / "grid_full.csv"); g96 = pd.read_csv(R / "grid_96.csv")

G.check_label_perm(pd.read_csv(R / "label_permutation.csv"), cfg, g, "full grid, test split")
h = grid[(grid.prev == "50%") & (grid.model != AN.FLOOR)]
err = (h["acc"] - h["bal_acc"]).abs().max()
g.add("At 50 % prevalence accuracy equals balanced accuracy for every binary configuration", PASS if err < 1e-9 else FAIL, f"max |acc - bal_acc| = {err:.2e} over {len(h)} configs")
rc = pd.read_csv(R / "rank_corr_pooled.csv")
g.add("Spearman rho between accuracy and worst-class-recall rankings at each prevalence, with CIs",
      PASS if len(rc) == len(cfg["analysis"]["prevalence_levels"]) and rc[["rho", "rho_lo", "rho_hi"]].notna().all().all() else FAIL,
      "; ".join(f"{r.prev}: {r.rho:.2f} [{r.rho_lo:.2f},{r.rho_hi:.2f}]" for r in rc.itertuples()))
n_exp = len(cfg["analysis"]["prompt_styles"]) * 3 * len(cfg["models"]) * len(cfg["analysis"]["prevalence_levels"])
g.add("All graded conditions present with H+ and H- counted", PASS if len(g96) == n_exp and g96[["H_minus", "H_plus"]].notna().all().all() else FAIL, f"{len(g96)}/{n_exp} conditions")
fl = pd.read_csv(R / "failures" / "index.csv")
missing = [f for f in fl["file"] if not (R / "failures" / f).exists()]
cells = fl.groupby(["specialty", "model", "direction"]).size()
g.add("Every claimed failure saved as an image pair, not only a count", PASS if len(fl) and not missing else FAIL, f"{len(fl)} images across {len(cells)} (specialty, model, direction) cells")
g.add("Stretch arm (PMC-CLIP) added only if all of the above passed with time remaining", MANUAL, "optional - add a model entry + loader only if you have time")
raise SystemExit(g.finish(a.allow_todo))
