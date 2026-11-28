"""Interactive launcher behind ``python run.py``.

What it does, in order
  1. asks you where each dataset lives (HAM10000, CheXpert, LC25000, optional ImageNet),
  2. checks every folder by actually reading it with the same loaders the pipeline uses,
  3. writes ``config.run.yaml`` (your paths; nothing else in config.yaml is touched),
  4. runs Gate 0 -> embed -> Gate 1 -> Gate 2 -> grid -> Gate 3 -> controls -> figures -> Gate 4 + dashboard,
  5. prints the headline numbers and opens ``results/dashboard.html``.

Nothing is "trained": both CLIP-family models stay frozen (that is the whole point of a zero-shot study).
The expensive step is *embedding* every image once; every later step is a matrix operation on the cache.
"""
from __future__ import annotations
import copy, importlib.util, json, os, subprocess, sys, time, webbrowser
from pathlib import Path

import yaml

from .config import ROOT
from .utils import C

SESSION_FILE = ROOT / ".zsc_last_paths.json"      # remembers your answers so Enter re-uses them next time
RUN_CONFIG = ROOT / "config.run.yaml"

DATASETS = [
    dict(key="ham10000", spec="derm", name="HAM10000", field="Dermatology", required=True,
         ask="folder containing HAM10000_metadata.csv and the image folders (part_1, part_2, ...)",
         src="Kaggle: kmader/skin-cancer-mnist-ham10000  |  Harvard Dataverse"),
    dict(key="chexpert", spec="chexpert", name="CheXpert", field="Radiology", required=True,
         ask="folder containing valid.csv and the valid/ images (the Kaggle 'CheXpert-v1.0-small' folder is fine; groundtruth.csv is only used if the test images are present)",
         src="Stanford AIMI (accept terms); test labels: github.com/rajpurkarlab/cheXpert-test-set-labels"),
    dict(key="lc25000", spec="lc", name="LC25000", field="Histopathology", required=True,
         ask="folder containing lung_image_sets/ and colon_image_sets/ (lung_n, lung_aca, lung_scc, colon_n, colon_aca)",
         src="Kaggle: andrewmvd/lung-and-colon-cancer-histopathological-images"),
    dict(key="imagenet", spec=None, name="ImageNet (validation)", field="Sanity check", required=False,
         ask="ImageNet validation folder laid out as val/<wnid>/*.JPEG  -  used for the Gate-1 CLIP check AND the out-of-specialty (Fig 15) / routing (Fig 16) controls. A small random sample is enough (you choose how many next)",
         src="image-net.org (registration)"),
]


# ----------------------------------------------------------------------------- small helpers
def clean_path(raw: str) -> Path:
    """Accepts drag-and-drop style input: quotes, trailing spaces, ~ and relative paths."""
    raw = raw.strip().strip("'\"").strip()
    p = Path(os.path.expanduser(raw))
    return (p if p.is_absolute() else Path.cwd() / p).resolve()


def natural_key(name: str):
    """fig2 < fig10 (the plain alphabetical sort puts fig10 before fig2)."""
    import re
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _load_session() -> dict:
    try:
        return json.loads(SESSION_FILE.read_text())
    except Exception:
        return {}


def _save_session(paths: dict):
    try:
        SESSION_FILE.write_text(json.dumps({k: str(v) for k, v in paths.items() if v}, indent=2))
    except OSError:
        pass


def detect_device():
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return None


def missing_model_packages() -> list:
    need = {"torch": "torch torchvision", "open_clip": "open_clip_torch", "transformers": "transformers",
            "timm": "timm", "ftfy": "ftfy", "huggingface_hub": "huggingface_hub"}
    return [pip for mod, pip in need.items() if importlib.util.find_spec(mod) is None]


# ----------------------------------------------------------------------------- dataset validation
def validate_dataset(ds: dict, path: Path, cfg: dict):
    """Read the folder with the project's own loader. Returns (ok, message_lines, warnings, n_images, meta_df|None)."""
    from . import data as D
    if not path.exists() or not path.is_dir():
        return False, [f"not a folder: {path}"], [], 0, None
    c = copy.deepcopy(cfg)
    c["datasets"][ds["key"]]["dir"] = str(path)
    c["_data"] = Path("/")
    warns, lines = [], []
    try:
        if ds["key"] == "ham10000":
            df = D.build_ham(c)
            cnt = df["label"].value_counts().to_dict()
            exp = c["datasets"]["ham10000"]["expected_counts"]
            bad = {k: (cnt.get(k, 0), v) for k, v in exp.items() if cnt.get(k) != v}
            lines.append("classes: " + ", ".join(f"{k} {v:,}" for k, v in cnt.items()))
            if bad:
                warns.append("HAM10000 differs from the published class counts (found vs expected): " + ", ".join(f"{k} {a} vs {b}" for k, (a, b) in bad.items()))
        elif ds["key"] == "lc25000":
            df = D.build_lc(c)
            cnt = df["label"].value_counts().to_dict()
            lines.append("classes: " + ", ".join(f"{k} {v:,}" for k, v in cnt.items()))
            e = c["datasets"]["lc25000"]["expected_per_class"]
            if any(cnt.get(k) != e for k in ("lung_n", "lung_aca", "lung_scc", "colon_n", "colon_aca")):
                warns.append(f"LC25000 does not have {e:,} images in each of its 5 classes")
        elif ds["key"] == "chexpert":
            df = D.build_chexpert(c)
            n_test = int((df["split"] == "test").sum()); n_dev = int((df["split"] == "dev").sum())
            if (df["chexpert_source"] == "valid_split").all():
                lines.append(f"{len(df)} radiologist-labelled validation images found (dev {n_dev} / test {n_test}, split by patient)")
                lines.append("NOTE: the 500-study test IMAGES are not in the public download, so the validation set is used instead (documented in Gate 0)")
            else:
                lines.append(f"{n_test} test studies (groundtruth.csv), {n_dev} validation studies (valid.csv) with a readable image")
            if (df["chexpert_source"] == "official_test").all() and n_test != c["datasets"]["chexpert"]["expected_test_studies"]:
                warns.append(f"CheXpert has {n_test} usable test studies, the radiologist test set has {c['datasets']['chexpert']['expected_test_studies']}")
        else:  # imagenet
            classes = [p for p in path.iterdir() if p.is_dir()]
            if not classes:
                return False, ["expected sub-folders val/<wnid>/*.JPEG but found none (a flat folder of images is not supported)"], [], 0, None
            n_cap = c["datasets"]["imagenet"]["n_images"]
            probe = sum(1 for p in classes[0].iterdir() if p.is_file())
            est = min(n_cap, probe * len(classes))
            lines.append(f"{len(classes)} class folders, about {est:,} images will be used")
            if len(classes) != 1000:
                warns.append(f"ImageNet folder has {len(classes)} class folders, expected 1000 (Gate 1 compares with the published 1000-class accuracy)")
            return True, lines, warns, est, None
    except FileNotFoundError as e:
        return False, [str(e)], [], 0, None
    except Exception as e:  # noqa
        return False, [f"{type(e).__name__}: {e}"], [], 0, None
    sp = df["split"].value_counts().to_dict()
    lines.insert(0, f"{len(df):,} images readable  |  dev {sp.get('dev', 0):,} / test {sp.get('test', 0):,}")
    return True, lines, warns, len(df), df


# ----------------------------------------------------------------------------- prompts
def _input(msg: str) -> str:
    try:
        return input(msg)
    except (EOFError, KeyboardInterrupt):
        print("\n  cancelled."); raise SystemExit(130)


def _yes(msg: str, default: bool, assume_yes: bool) -> bool:
    if assume_yes:
        return default
    r = _input(f"{msg} [{'Y/n' if default else 'y/N'}]: ").strip().lower()
    return default if not r else r.startswith("y")


def collect_datasets(cfg, args) -> tuple:
    """Returns (paths {key: Path|None}, counts {key: n}, warnings [str])."""
    given = dict(ham10000=args.ham10000, chexpert=args.chexpert, lc25000=args.lc25000, imagenet=args.imagenet)
    last = _load_session()
    paths, counts, warns = {}, {}, []
    interactive = sys.stdin.isatty() and not args.yes
    print(f"\n{C['bold']}Step 1 of 3 - where are your datasets?{C['x']}")
    print("  Paste a folder path (quotes / ~ / relative paths are fine). Press Enter to accept the suggestion in [brackets]. q = quit.\n")
    for i, ds in enumerate(DATASETS, 1):
        if ds["key"] == "imagenet" and args.skip_imagenet:
            paths[ds["key"]] = None; continue
        default = given[ds["key"]] or last.get(ds["key"])
        if not default:
            guess = ROOT / cfg["paths"]["data_root"] / cfg["datasets"][ds["key"]]["dir"]
            default = str(guess) if guess.exists() else None
        print(f"{C['b']}[{i}/{len(DATASETS)}] {ds['name']}{C['x']}  ({ds['field']}) - {ds['ask']}\n      source: {ds['src']}")
        while True:
            if given[ds["key"]] and not interactive:
                raw = given[ds["key"]]
            elif not interactive:
                if ds["required"]:
                    raise SystemExit(f"{C['r']}missing --{ds['key']} PATH and no terminal to ask on.{C['x']}")
                raw = ""
            else:
                hint = f" [{default}]" if default else ""
                if not ds["required"]:
                    hint += "  (type 'skip' to leave this one out)"
                raw = _input(f"  path{hint}: ").strip()
                if raw.lower() in ("q", "quit", "exit"):
                    raise SystemExit(130)
                if raw.lower() in ("skip", "s", "none", "-") and not ds["required"]:
                    raw = ""; default = None
                if not raw and default:
                    raw = default
            if not raw:
                if ds["required"]:
                    print(f"  {C['r']}this dataset is required - the study compares three specialties.{C['x']}"); continue
                paths[ds["key"]] = None; print("  skipped: the Gate-1 ImageNet check and the out-of-specialty (Fig 15) / routing (Fig 16) controls will be left out\n"); break
            p = clean_path(raw)
            print("  scanning ...", end="", flush=True)
            ok, lines, w, n, _ = validate_dataset(ds, p, cfg)
            print("\r" + " " * 20 + "\r", end="")
            if ok:
                print(f"  {C['g']}OK{C['x']}  {p}")
                for l in lines:
                    print(f"      {l}")
                for x in w:
                    print(f"      {C['y']}warning:{C['x']} {x}")
                paths[ds["key"]], counts[ds["key"]] = p, n
                warns += w
                print(); break
            print(f"  {C['r']}cannot use this folder:{C['x']} {lines[0]}")
            if not interactive:
                raise SystemExit(1)
            default = None
    return paths, counts, warns


def write_run_config(paths: dict, strict_counts: bool, imagenet_n: int = 5000) -> Path:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    for k, p in paths.items():
        if p is None:
            cfg["datasets"][k]["enabled"] = False
        else:
            cfg["datasets"][k]["dir"] = str(p)
            if k == "imagenet":
                cfg["datasets"][k]["enabled"] = True
                cfg["datasets"][k]["n_images"] = int(imagenet_n)
    cfg["gates"]["strict_counts"] = bool(strict_counts)
    RUN_CONFIG.write_text("# Generated by run.py from config.yaml + the dataset folders you entered. Safe to delete.\n" +
                          yaml.safe_dump(cfg, sort_keys=False))
    return RUN_CONFIG


# ----------------------------------------------------------------------------- cache fingerprint
def _fingerprint(paths, counts):
    return {k: dict(path=str(p), n=int(counts.get(k, 0))) for k, p in paths.items() if p}


def cache_needs_refresh(cache_dir: Path, fp: dict) -> tuple:
    """(has_cache, matches). Embeddings from a different dataset must never be reused silently."""
    has = any(cache_dir.glob("*/derm.npy")) or any(cache_dir.glob("*/lc.npy"))
    f = cache_dir / "run_fingerprint.json"
    if not has:
        return False, True
    try:
        old = json.loads(f.read_text())
    except Exception:
        return True, False
    keys = [k for k in fp if k != "imagenet"]
    return True, all(old.get(k) == fp[k] for k in keys)


# ----------------------------------------------------------------------------- stage runner
def stages(demo: bool, cfgarg: list, opt: dict) -> list:
    A = ["--allow-todo"]
    s = [("00_verify_data.py", "Gate 0 - data audit" + (" (synthetic)" if demo else " + load model weights"),
          cfgarg + ([] if demo else ["--check-models"]))]
    if not demo:
        e = cfgarg + ["--batch-size", str(opt["batch"]), "--num-workers", str(opt["workers"])]
        if opt.get("device"):
            e += ["--device", opt["device"]]
        if opt.get("force"):
            e += ["--force"]
        s.append(("01_embed.py", "Embed every image once with both frozen models (the slow step)", e))
    s += [("02_gate1.py", "Gate 1 - harness, unit tests, negative controls", cfgarg + A),
          ("03_gate2.py", "Gate 2 - dev-split table, freeze prompts, both models x 3 specialties", cfgarg + A),
          ("04_run_grid.py", "Phase 3 - 96 conditions, bootstrap CIs, rank correlation", cfgarg),
          ("05_gate3.py", "Gate 3 - sanity checks on the full grid", cfgarg + A),
          ("06_stratify_controls.py", "Phase 4 - stratification, calibration, controls, routing", cfgarg),
          ("07_make_figures.py", "Render the 17 figures", cfgarg),
          ("08_gate4_report.py", "Gate 4 - REPORT.md + dashboard.html", cfgarg + A)]
    return s


def run_stages(demo, cfgarg, opt) -> int:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONUNBUFFERED="1")
    plan = stages(demo, cfgarg, opt)
    t_all = time.time()
    for i, (script, title, a) in enumerate(plan, 1):
        print(f"\n{C['bold']}{C['c']}>>> [{i}/{len(plan)}] {title}{C['x']}")
        t0 = time.time()
        rc = subprocess.call([sys.executable, str(ROOT / "scripts" / script), *a], cwd=ROOT, env=env)
        dt = time.time() - t0
        if rc != 0:
            print(f"\n{C['r']}{C['bold']}STOPPED at step {i} ({script}) after {dt:.0f}s.{C['x']}")
            print("  A failing gate means the next phase must not start - read the message above.")
            print(f"  Gate details: {opt['results']}/gates/*.md")
            print("  Fix the cause and run  python run.py  again - finished embeddings are cached and are not recomputed.")
            return rc
        print(f"  {C['g']}done{C['x']} in {dt:.0f}s")
    print(f"\n{C['g']}{C['bold']}All steps finished in {(time.time() - t_all) / 60:.1f} min.{C['x']}")
    return 0


# ----------------------------------------------------------------------------- final presentation
def present_results(cfg: dict, open_browser: bool):
    import pandas as pd
    R = Path(cfg["_results"])
    print(f"\n{C['bold']}{'=' * 78}\n  RESULTS{C['x']}")
    try:
        rc = pd.read_csv(R / "rank_corr_pooled.csv"); v = json.loads((R / "preregistered_verdict.json").read_text())
        print("\n  Spearman rho between the accuracy ranking and the worst-class-recall ranking (24 configurations):")
        print(rc[["prev", "rho", "rho_lo", "rho_hi"]].round(3).to_string(index=False, header=["prevalence", "rho", "CI low", "CI high"]))
        print(f"\n  Pre-registered criterion (rho < {v['threshold']} at every prevalence <= 10 %): "
              f"{C['g'] + 'MET' if v['criterion_met'] else C['y'] + 'NOT MET'}{C['x']}")
        g = pd.read_csv(R / "grid_full.csv"); fs = cfg["analysis"]["figure_style"]
        nat = g[(g.prev == "natural") & (g["style"] == fs)]
        cols = [c for c in ("specialty", "model", "Se", "Sp", "acc", "bal_acc", "wcr", "pi_star") if c in nat]
        print(f"\n  Natural prevalence, prompt style {fs} (Se = disease caught, Sp = benign cleared, pi* = floor-crossing prevalence):")
        print(nat[cols].round(3).to_string(index=False))
        gates = [json.loads(p.read_text()) for p in sorted(R.glob("gates/gate*.json"))]
        print("\n  Gates: " + "  ".join(f"{x['gate'].upper()} {'PASS' if x['passed'] else 'NOT PASSED'}" for x in gates))
    except Exception as e:  # noqa
        print(f"  (could not summarise results: {e})")
    dash = R / "dashboard.html"
    print(f"\n  Dashboard : {dash}\n  Report    : {R / 'REPORT.md'}\n  Tables    : {R}/*.csv     Figures: {R / 'figures'}")
    if open_browser and dash.exists():
        try:
            webbrowser.open(dash.as_uri())
        except Exception:
            pass


# ----------------------------------------------------------------------------- entry point
def main(argv=None):
    import argparse
    from .config import load_config
    p = argparse.ArgumentParser(description="Interactive launcher: asks for the datasets, runs the full gated pipeline, shows the dashboard.")
    p.add_argument("--demo", action="store_true", help="synthetic data; no datasets, GPU or torch needed")
    p.add_argument("--ham10000", metavar="DIR"); p.add_argument("--chexpert", metavar="DIR")
    p.add_argument("--lc25000", metavar="DIR"); p.add_argument("--imagenet", metavar="DIR")
    p.add_argument("--skip-imagenet", action="store_true", help="do not use ImageNet (drops the Gate-1 CLIP check and the out-of-specialty / routing controls, Figs 15-16)")
    p.add_argument("--imagenet-n", type=int, default=5000, help="ImageNet images to embed per model (default 5000, enough for the controls and the Gate-1 check)")
    p.add_argument("--device", default=None, help="cuda | cpu (default: auto)")
    p.add_argument("--batch-size", type=int, default=None); p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--force-embed", action="store_true", help="recompute embeddings even if a cache exists")
    p.add_argument("--accept-count-mismatch", action="store_true", help="treat differences from the published class counts as warnings")
    p.add_argument("--yes", "-y", action="store_true", help="never ask for confirmation (uses defaults)")
    p.add_argument("--no-open", action="store_true", help="do not open the dashboard in a browser")
    args = p.parse_args(argv)

    print(f"{C['bold']}Zero-Shot Specialist Classification with CLIP{C['x']}  -  interactive run")
    if args.demo:
        print(f"{C['y']}DEMO MODE: synthetic data, tests the pipeline only - the numbers are not findings.{C['x']}")
        cfg = load_config(None, True)
        rc = run_stages(True, ["--demo"], dict(results=cfg["_results"]))
        if rc == 0:
            present_results(cfg, not args.no_open)
        return rc

    base = load_config(None, False)
    missing = missing_model_packages()
    if missing:
        print(f"{C['r']}Missing packages for the real run:{C['x']} {', '.join(missing)}\n"
              "  pip install torch torchvision   (see README 2. for the CUDA / CPU wheels)\n"
              "  pip install -r requirements.txt\n"
              "  (or try   python run.py --demo   first - it needs none of them)")
        return 2

    paths, counts, warns = collect_datasets(base, args)

    print(f"{C['bold']}Step 2 of 3 - settings{C['x']}")
    device = args.device or detect_device() or "cpu"
    interactive = sys.stdin.isatty() and not args.yes
    batch = args.batch_size or (128 if device == "cuda" else 32)
    workers = args.num_workers if args.num_workers is not None else min(8, os.cpu_count() or 2)
    if interactive and args.batch_size is None:
        r = _input(f"  batch size [{batch}]: ").strip(); batch = int(r) if r.isdigit() else batch
    if interactive and args.num_workers is None:
        r = _input(f"  data-loader workers [{workers}]: ").strip(); workers = int(r) if r.isdigit() else workers
    in_n = args.imagenet_n
    if paths.get("imagenet"):
        est = counts.get("imagenet", in_n)
        if interactive and args.imagenet_n == 5000:
            r = _input(f"  ImageNet images to embed per model [5000]  (5,000 = ~35 min on CPU; all {est:,} = many hours): ").strip()
            in_n = int(r.replace(",", "")) if r.replace(",", "").isdigit() else 5000
        counts["imagenet"] = min(in_n, est)
    strict = True
    if warns:
        print(f"\n{C['y']}Your data differs from the published benchmark in {len(warns)} way(s):{C['x']}")
        for w in warns:
            print("   -", w)
        if args.accept_count_mismatch or _yes("  Treat this as a warning and carry on? (the report will still show the real counts)", False, args.yes):
            strict = False
        else:
            print("  stopped - fix the dataset folders or re-run with --accept-count-mismatch."); return 1

    cfgpath = write_run_config(paths, strict, in_n)
    cfg = load_config(cfgpath, False)
    fp = _fingerprint(paths, counts)
    has, same = cache_needs_refresh(cfg["_cache"], fp)
    force = args.force_embed
    if has and not same and not force:
        print(f"\n{C['y']}Cached embeddings exist but were made from different (or unknown) dataset folders.{C['x']}")
        force = _yes("  Recompute them? (answer n only if you are sure they belong to these folders)", True, args.yes)
    n_img = sum(counts.get(k, 0) for k in counts)
    print(f"\n{C['bold']}Step 3 of 3 - run{C['x']}\n  device: {device}   batch: {batch}   workers: {workers}   models: {', '.join(m['label'] for m in cfg['models'].values())}\n"
          f"  images to embed per model: {n_img:,}" + ("  (cached, will be skipped)" if has and same and not force else ""))
    if device == "cpu" and n_img > 5000 and not (has and same):
        print(f"  {C['y']}no GPU detected - embedding {n_img:,} images with two ViT-B/16 models on CPU can take many hours.{C['x']}")
    if not _yes("\n  Start now?", True, args.yes or not sys.stdin.isatty()):
        print("  not started."); return 0

    _save_session(paths)
    try:
        (cfg["_cache"] / "run_fingerprint.json").write_text(json.dumps(fp, indent=2))
    except OSError:
        pass
    rc = run_stages(False, ["--config", str(cfgpath)], dict(batch=batch, workers=workers, device=device if args.device else None, force=force, results=cfg["_results"]))
    if rc == 0:
        present_results(cfg, not args.no_open)
    return rc
