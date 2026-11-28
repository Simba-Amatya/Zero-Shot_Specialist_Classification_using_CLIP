"""Gate 1 - harness and negative controls (pilot on the DEVELOPMENT split; the test split stays closed)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from zsc.utils import setup, banner
from zsc.cache import Cache
from zsc import gates as G, controls as CT, classify as CL, config
from zsc.gates import PASS, FAIL, SKIP, TODO


def extra(p):
    p.add_argument("--allow-todo", action="store_true")


a, cfg = setup("Gate 1", extra)
banner("GATE 1 - harness and negative controls" + ("  [SYNTHETIC DEMO]" if cfg["is_demo"] else ""))
cache, g = Cache(cfg), G.Gate("gate1", "Harness and negative controls", cfg)

ok, msg = G.run_unit_tests(config.ROOT)
g.add("Metric unit tests pass on hand-computed toy confusion matrices", PASS if ok else FAIL, msg)
G.check_reweighting(cache, cfg, g, "dev")
G.check_eq3_bruteforce(cache, cfg, g, "dev")
lp = CT.label_permutation(cache, cfg, split="dev"); lp.to_csv(cfg["_results"] / "gate1_label_permutation_dev.csv", index=False)
G.check_label_perm(lp, cfg, g, "pilot, dev split")
G.check_floor_and_counts(cache, cfg, g)
bl = CT.blank_control(cache, cfg); bl.to_csv(cfg["_results"] / "gate1_blank_pilot.csv", index=False)
g.add("Blank-image control runs; predicted-class distribution recorded", PASS, f"{len(bl)} rows -> results/gate1_blank_pilot.csv")

gi = cfg["gates"]["imagenet"]
if cfg["is_demo"]:
    g.add("CLIP pipeline reproduces published ImageNet zero-shot accuracy", SKIP, "demo mode (no ImageNet)")
elif not cfg["datasets"]["imagenet"].get("enabled", True):
    g.add("CLIP pipeline reproduces published ImageNet zero-shot accuracy", SKIP, "ImageNet was not supplied - this sanity check of the CLIP preprocessing was skipped")
else:
    try:
        emb, lab = cache.imagenet("clip_b16"); txt = cache.imagenet_text("clip_b16")
        acc = float(((emb @ txt.T).argmax(1) == lab).mean())
        tol = max(gi["tol"], 2.5 * (acc * (1 - acc) / len(lab)) ** 0.5)      # a subset of n images has sampling error ~ sqrt(p(1-p)/n)
        g.add("CLIP pipeline reproduces published ImageNet zero-shot accuracy", PASS if abs(acc - gi["expected_acc"]) <= tol else FAIL,
              f"measured {acc:.4f} vs expected {gi['expected_acc']:.3f} +/- {tol:.3f}  (n={len(lab)}). If this fails STOP: preprocessing, checkpoint or template error.")
    except FileNotFoundError as e:
        g.add("CLIP pipeline reproduces published ImageNet zero-shot accuracy", FAIL, f"{e}")
raise SystemExit(g.finish(a.allow_todo))
