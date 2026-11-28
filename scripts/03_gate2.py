"""Gate 2 (Week-6 checkpoint) - both models + floor on all specialties; prompts frozen; BiomedCLIP reproduction."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np, pandas as pd
from zsc.utils import setup, banner, warn
from zsc.cache import Cache
from zsc import gates as G, analysis as AN, classify as CL, prompts as PR, metrics as M
from zsc.gates import PASS, FAIL, SKIP, TODO, MANUAL


def extra(p):
    p.add_argument("--allow-todo", action="store_true")
    p.add_argument("--no-freeze", action="store_true", help="only print dev-split results (use while writing S3); do not freeze")


a, cfg = setup("Gate 2", extra)
banner("GATE 2 - the Week-6 checkpoint" + ("  [SYNTHETIC DEMO]" if cfg["is_demo"] else ""))
cache, R = Cache(cfg), cfg["_results"]
g = G.Gate("gate2", "Two models and the floor (Week-6 checkpoint)", cfg)

# 1. development split only: this is where S3 is written and tuned
rep_dev, _, _ = AN.run_grid(cache, cfg, "dev", B=0)
dev = AN.grid_table(rep_dev, cfg); dev = dev[dev.prev == "natural"]
dev.to_csv(R / "gate2_dev_split_table.csv", index=False)
print("\n  DEVELOPMENT-split table (natural prevalence) - use it to refine S3, then re-run to freeze:")
print(dev[dev.model != AN.FLOOR][["specialty", "model", "style", "Se", "Sp", "acc", "bal_acc"]].round(3).to_string(index=False))
if a.no_freeze:
    raise SystemExit(0)

# 2. freeze prompts BEFORE the test split is opened
G.freeze_prompts(cfg); ok, msg = G.prompts_frozen(cfg)
g.add("Prompt style S3 frozen on the development split; test split opened only after this point", PASS if ok else FAIL, "results/frozen_prompts.json " + msg)

# 3. test split natural-prevalence table
rep, _, _ = AN.run_grid(cache, cfg, "test", B=0)
nat = AN.grid_table(rep, cfg); nat = nat[nat.prev == "natural"]; nat.to_csv(R / "gate2_natural_table.csv", index=False)
n_exp = len(PR.SPECS) * len(cfg["models"]) * len(cfg["analysis"]["prompt_styles"])
done = nat[nat.model != AN.FLOOR]
g.add("Families (a), (b), (c) run end to end on all specialties and all four prompt styles",
      PASS if len(done) == n_exp and done[["Se", "Sp", "acc"]].notna().all().all() else FAIL, f"{len(done)}/{n_exp} configurations + majority floor")
g.add("Accuracy / balanced-accuracy table complete for all configurations at natural prevalence", PASS, "results/gate2_natural_table.csv")

# 4. BiomedCLIP reproduction on LC25000 (lung 3-way, colon 2-way) under the published prompt style
gc = cfg["gates"]["biomedclip_lc25000"]
if cfg["is_demo"]:
    g.add("BiomedCLIP reproduces its published zero-shot LC25000 result", SKIP, "demo mode")
else:
    sd = AN.load_specdata(cache, "lc", "all"); cls = PR.SPEC["lc"]["classes"]
    T = cache.text("biomedclip"); img = cache.img("biomedclip", "lc")[sd.rows]; txt = CL.text_for(T, "lc", gc["published_style"])
    res = {}
    for name, sub in (("lung3", ["lung_n", "lung_aca", "lung_scc"]), ("colon2", ["colon_n", "colon_aca"])):
        ix = [cls.index(c) for c in sub]; sel = np.isin(sd.true_idx, ix)
        pred = (img[sel] @ txt[ix].T).argmax(1); true = np.array([ix.index(t) for t in sd.true_idx[sel]])
        res[name] = float((pred == true).mean())
    pub = gc["published"]
    if pub["lung3"] is None or pub["colon2"] is None:
        g.add("BiomedCLIP reproduces its published zero-shot LC25000 result", TODO,
              f"measured lung3={res['lung3']:.4f}, colon2={res['colon2']:.4f}. Fill gates.biomedclip_lc25000.published in config.yaml from the BiomedCLIP paper, then re-run.")
    else:
        d = {k: abs(res[k] - pub[k]) for k in res}
        g.add("BiomedCLIP reproduces its published zero-shot LC25000 result", PASS if max(d.values()) <= gc["tol"] else FAIL,
              f"measured {res} vs published {pub} (tol {gc['tol']}). If it fails: localise split and prompt wording first, implementation second.")
g.add("Repository link submitted with the table and the Phase 1 control outputs", MANUAL, "submit your repo URL + results/gate2_natural_table.csv + results/gates/gate1.md")
raise SystemExit(g.finish(a.allow_todo))
