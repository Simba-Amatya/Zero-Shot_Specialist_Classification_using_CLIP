"""Gate 0 - verify datasets, build metadata, regenerate the "verify" class counts. --demo: generate synthetic cache."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
from zsc.utils import setup, banner, info
from zsc import prompts as PR
from zsc.gates import Gate, PASS, FAIL, SKIP, MANUAL, TODO


def extra(p):
    p.add_argument("--check-models", action="store_true", help="try to load model weights (needs torch/open_clip, downloads on first run)")


a, cfg = setup("Gate 0: data + weights audit", extra)
banner("GATE 0 - benchmark audit" + ("  [SYNTHETIC DEMO]" if cfg["is_demo"] else ""))
g = Gate("gate0", "Benchmark and literature audit", cfg)

if cfg["is_demo"]:
    from zsc.synthetic import generate
    metas = generate(cfg)
    for s, d in metas.items():
        g.add(f"{s}: synthetic metadata + embeddings written", PASS, f"{len(d)} rows, splits {d['split'].value_counts().to_dict()}")
    g.add("Literature, access, real weights", SKIP, "demo mode")
else:
    from zsc.data import build_and_save_meta
    exp = cfg["datasets"]
    BAD = FAIL if cfg["gates"].get("strict_counts", True) else TODO   # a differing dataset copy is only a warning if the user accepted it
    for spec in PR.SPECS:
        try:
            df = build_and_save_meta(cfg, spec)
            info(f"{spec}: {len(df)} images; splits {df['split'].value_counts().to_dict()}")
            if spec == "derm":
                cnt = df["label"].value_counts().to_dict()
                bad = {k: (cnt.get(k), v) for k, v in exp["ham10000"]["expected_counts"].items() if cnt.get(k) != v}
                g.add("HAM10000 class counts regenerated from metadata", PASS if not bad else BAD, f"{cnt}" + (f"  MISMATCH {bad}" if bad else ""))
            elif spec == "lc":
                cnt = df["label"].value_counts().to_dict()
                bad = {k: v for k, v in cnt.items() if v != exp["lc25000"]["expected_per_class"]}
                g.add("LC25000 class counts regenerated", PASS if not bad else BAD, f"{cnt}")
            else:
                n = int((df["split"] == "test").sum())
                if "chexpert_source" in df and (df["chexpert_source"] == "valid_split").all():
                    g.add("CheXpert evaluation set", TODO, f"official 500-study test images are not in the public download; using the radiologist-labelled validation set split by patient ({n} test / {int((df['split']=='dev').sum())} dev images)")
                    continue
                g.add("CheXpert official test set size", PASS if n == exp["chexpert"]["expected_test_studies"] else BAD, f"{n} test studies, {int((df['split']=='dev').sum())} validation studies")
        except Exception as e:
            g.add(f"{spec}: dataset readable", FAIL, str(e))
    if exp["imagenet"].get("enabled", True):
        root = cfg["_data"] / exp["imagenet"]["dir"]
        g.add("ImageNet validation folder present", PASS if root.exists() else FAIL, str(root))
    else:
        g.add("ImageNet validation folder present", SKIP, "ImageNet not supplied - Gate 1 reproduction check will be skipped")
    if a.check_models:
        try:
            import torch
            from zsc.embed import load_model
            for k, m in cfg["models"].items():
                load_model(m, "cpu"); g.add(f"{m['label']} weights load", PASS)
        except Exception as e:
            g.add("model weights load", FAIL, str(e)[:300])
    else:
        g.add("Model weights load", TODO, "re-run with --check-models once torch/open_clip are installed")
    g.add("Key papers located and read", MANUAL, "tick this off yourself (Section 12 of the proposal)")
    g.add("CheXpert data-use terms accepted", MANUAL, "Stanford AIMI terms of use")
raise SystemExit(g.finish(allow_todo=True))
