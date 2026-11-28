"""Phase 4 analyses: O4 stratification, O5 calibration, O6 blank/noise/out-of-specialty, O7 routing."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from zsc.utils import setup, banner
from zsc.cache import Cache
from zsc import analysis as AN, controls as CT

a, cfg = setup("Stratification and controls")
banner("PHASE 4 - STRATIFICATION, CALIBRATION, CONTROLS" + ("  [SYNTHETIC DEMO]" if cfg["is_demo"] else ""))
cache, R = Cache(cfg), cfg["_results"]
mc, pc, chex, rel = AN.multiclass_tables(cache, cfg)
mc.to_csv(R / "multiclass_metrics.csv", index=False); pc.to_csv(R / "per_class.csv", index=False)
chex.to_csv(R / "chexpert_findings.csv", index=False); rel.to_csv(R / "reliability_bins.csv", index=False)
rev = AN.ranking_reversals(pd.read_csv(R / "grid_full.csv")); rev.to_csv(R / "ranking_reversals.csv", index=False)
print("\n  O4 ranking reversals (best model per cell):"); print(rev.to_string(index=False))
print("\n  O5 ECE (natural prevalence, selected style):")
fs = cfg["analysis"]["figure_style"]; print(mc[mc["style"] == fs][["specialty", "model", "acc", "ece", "mean_conf"]].round(3).to_string(index=False))
bl = CT.blank_control(cache, cfg); bl.to_csv(R / "control_blank.csv", index=False)
if all((cfg["_cache"] / m / "imagenet_val.npz").exists() for m in cfg["models"]):
    oos, samples = CT.oos_control(cache, cfg); oos.to_csv(R / "control_out_of_specialty.csv", index=False); np.savez(R / "confidence_samples.npz", **samples)
    rc, cy = CT.routing(cache, cfg); rc.to_csv(R / "routing_confusion.csv", index=False); cy.to_csv(R / "routing_carryover.csv", index=False)
    print("\n  O7 routing -> diagnosis carry-over:"); print(cy.round(3).to_string(index=False))
else:
    for n in ("control_out_of_specialty.csv", "routing_confusion.csv", "routing_carryover.csv", "confidence_samples.npz"):
        (R / n).unlink(missing_ok=True)
    print("\n  [skipped] O6 out-of-specialty input and O7 routing: they need ImageNet photos and none were embedded.")
