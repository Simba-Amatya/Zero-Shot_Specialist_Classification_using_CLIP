"""Phase 3 - the primary experiment: 96 graded conditions, paired bootstrap, rank correlation, harms, failures."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from zsc.utils import setup, banner, save_json
from zsc.cache import Cache
from zsc import gates as G, analysis as AN, controls as CT, prompts as PR

a, cfg = setup("Primary experiment")
banner("PHASE 3 - PRIMARY EXPERIMENT" + ("  [SYNTHETIC DEMO]" if cfg["is_demo"] else ""))
ok, msg = G.prompts_frozen(cfg)
if not ok:
    raise SystemExit(f"REFUSING TO OPEN THE TEST SPLIT: {msg}")
cache, R = Cache(cfg), cfg["_results"]
B = cfg["analysis"]["bootstrap_n"]
print(f"  bootstrap replicates: {B}  (cluster bootstrap, paired across configurations)")

rep, bundles, sds = AN.run_grid(cache, cfg, "test")
grid = AN.grid_table(rep, cfg)
grid.to_csv(R / "grid_full.csv", index=False)
lv = [f"{p:.0%}" for p in cfg["analysis"]["prevalence_levels"]]
g96 = grid[(grid.model != AN.FLOOR) & grid.prev.isin(lv)]; g96.to_csv(R / "grid_96.csv", index=False)
print(f"  grid_96.csv: {len(g96)} graded conditions  (expected {4*3*2*len(lv)})")
pd.DataFrame([dict(specialty=s, pi0=float(sd.Y[sd.Mk[:, 0], 0].mean()) if s != 'chexpert' else float(sd.Y[sd.Mk].mean()), n=len(sd.rows)) for s, sd in sds.items()]).to_csv(R / "natural_prevalence.csv", index=False)

pooled, strat, boots = AN.rank_corr_tables(rep, cfg)
pooled.to_csv(R / "rank_corr_pooled.csv", index=False); strat.to_csv(R / "rank_corr_stratified.csv", index=False)
np.savez(R / "rho_boot.npz", **boots)
verdict = AN.preregistered_verdict(pooled, cfg["gates"]["rank_corr_threshold"]); save_json(verdict, R / "preregistered_verdict.json")
print("\n  Spearman rho (accuracy ranking vs worst-class-recall ranking), 24 configurations:")
print(pooled[["prev", "rho", "rho_lo", "rho_hi"]].round(3).to_string(index=False))
print(f"\n  Pre-registered criterion (rho < {verdict['threshold']} at prevalence <= 10 %): "
      f"{'MET' if verdict['criterion_met'] else 'NOT MET'}  (by upper CI: {'yes' if verdict['criterion_met_by_ci'] else 'no'}); rho@50% = {verdict['rho_at_50']:.3f}")

lp = CT.label_permutation(cache, cfg, "test"); lp.to_csv(R / "label_permutation.csv", index=False)
print(f"\n  label permutation: worst permuted balanced accuracy = {lp.bal_acc_perm.max():.3f}")
fl = AN.find_failures(cache, cfg, "test"); print(f"  failure image pairs saved: {len(fl)} -> results/failures/")
print("\n  done.")
