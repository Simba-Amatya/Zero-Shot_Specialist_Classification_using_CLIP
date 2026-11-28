"""Gates: concrete pass/fail tests. The next phase must not begin until the gate passes."""
from __future__ import annotations
import subprocess, sys, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd

from . import prompts as PR, metrics as M, prevalence as PV
from .analysis import load_specdata, make_bundle
from .utils import C, save_json

PASS, FAIL, SKIP, TODO, MANUAL = "PASS", "FAIL", "SKIP", "TODO", "MANUAL"
COL = {PASS: C["g"], FAIL: C["r"], SKIP: C["y"], TODO: C["y"], MANUAL: C["c"]}


class Gate:
    def __init__(self, name: str, title: str, cfg):
        self.name, self.title, self.cfg, self.checks = name, title, cfg, []

    def add(self, name, status, detail=""):
        self.checks.append(dict(check=name, status=status, detail=detail))
        print(f"  {COL[status]}[{status:6}]{C['x']} {name}" + (f"\n             {detail}" if detail else ""))

    def ok(self, allow_todo=False):
        bad = {FAIL} | (set() if allow_todo else {TODO})
        return not any(c["status"] in bad for c in self.checks)

    def finish(self, allow_todo=False):
        d = self.cfg["_results"] / "gates"; d.mkdir(parents=True, exist_ok=True)
        save_json(dict(gate=self.name, title=self.title, passed=self.ok(allow_todo), checks=self.checks), d / f"{self.name}.json")
        md = [f"# {self.name.upper()} - {self.title}", f"**Result: {'PASSED' if self.ok(allow_todo) else 'NOT PASSED'}**", "",
              "| status | check | detail |", "|---|---|---|"]
        md += [f"| {c['status']} | {c['check']} | {c['detail']} |" for c in self.checks]
        (d / f"{self.name}.md").write_text("\n".join(md))
        ok = self.ok(allow_todo)
        print(f"\n  {C['g'] if ok else C['r']}{C['bold']}{self.name.upper()} {'PASSED' if ok else 'NOT PASSED - do not proceed'}{C['x']}")
        return 0 if ok else 1


def run_unit_tests(root: Path):
    try:
        import pytest  # noqa
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", str(root / "tests")], capture_output=True, text=True, cwd=root)
        return r.returncode == 0, (r.stdout.strip().splitlines() or [""])[-1]
    except ImportError:   # fallback runner so the gate works without pytest
        sys.path.insert(0, str(root / "src")); sys.path.insert(0, str(root / "tests"))
        import importlib, inspect
        n = 0
        for f in sorted((root / "tests").glob("test_*.py")):
            mod = importlib.import_module(f.stem)
            for name, fn in inspect.getmembers(mod, inspect.isfunction):
                if name.startswith("test_") and not inspect.signature(fn).parameters:
                    fn(); n += 1
        return True, f"{n} tests passed (built-in runner; pytest not installed)"


def check_reweighting(cache, cfg, gate: Gate, split="dev"):
    errs = []
    for spec in ("derm", "lc"):
        sd = load_specdata(cache, spec, split)
        b = make_bundle(cache, sd, list(cfg["models"])[0], "S2")
        y = sd.Y[:, 0]; pi0 = y.mean()
        se, sp = M.se_sp(sd.Y, b.P, sd.Mk, np.ones((1, len(y))))
        # (a) reweighting at natural prevalence returns the unweighted metrics exactly
        w = PV.prevalence_weights(y, pi0)[None]
        se2, sp2 = M.se_sp(sd.Y, b.P, sd.Mk, w)
        errs.append(max(abs(se - se2).max(), abs(sp - sp2).max()))
        # (b) Eq. 2 equals the weighted accuracy at every swept prevalence
        for pi in cfg["analysis"]["prevalence_levels"]:
            wa = M.accuracy_binary(sd.Y, b.P, sd.Mk, PV.prevalence_weights(y, pi)[None])[0]
            errs.append(abs(wa - PV.acc_at(se[0], sp[0], pi)))
    gate.add("Reweighting at natural prevalence == unweighted; Eq. 2 == weighted accuracy", PASS if max(errs) < 1e-9 else FAIL, f"max abs error = {max(errs):.2e}")


def check_eq3_bruteforce(cache, cfg, gate: Gate, split="dev"):
    sd = load_specdata(cache, "derm", split)
    b = make_bundle(cache, sd, list(cfg["models"])[-1], "S2")
    y, p = sd.Y[:, 0], b.P[:, 0]
    se, sp = float(p[y].mean()), float((~p[~y]).mean())
    grid = np.linspace(0.0005, 0.9995, 4000)
    d = np.array([M.accuracy_binary(sd.Y, b.P, sd.Mk, PV.prevalence_weights(y, pi)[None])[0] - (1 - pi) for pi in grid[::8]])
    g8 = grid[::8]
    cross = g8[np.argmax(d >= 0)] if (d >= 0).any() else np.nan
    star = float(PV.floor_crossing(se, sp))
    # Monte-Carlo resampling at prevalence 10 %: Acc(pi) ~ pi*Se + (1-pi)*Sp
    rng = np.random.default_rng(0)
    w = PV.prevalence_weights(y, 0.10); idx = rng.choice(len(y), 300_000, p=w / w.sum())
    mc = float((y[idx] == p[idx]).mean()); th = float(PV.acc_at(se, sp, 0.10))
    ok = (np.isnan(star) or abs(cross - star) < 0.01) and abs(mc - th) < 0.005
    gate.add("Eq. 3 matches brute-force reweighting and resampling", PASS if ok else FAIL,
             f"pi*={star:.4f} vs numeric crossing={cross:.4f}; MC Acc(10%)={mc:.4f} vs Eq.2={th:.4f}")


def check_label_perm(df: pd.DataFrame, cfg, gate: Gate, label: str):
    tol = cfg["gates"]["label_permutation_tol"]
    bad = df[df["bal_acc_perm"] > df["chance"] + tol]
    gate.add(f"Label-permutation control falls to chance or below ({label})", PASS if bad.empty else FAIL,
             f"{len(df)} configs; worst permuted balanced accuracy = {df['bal_acc_perm'].max():.3f}" +
             ("" if bad.empty else f"; {len(bad)} configs above chance+{tol} -> check for anti-signal / leakage"))


def check_floor_and_counts(cache, cfg, gate: Gate):
    if cfg["is_demo"]:
        gate.add("Class counts match the proposal's 'verify' items", SKIP, "synthetic demo data has different sizes")
    else:
        ds = cfg["datasets"]; ok, msgs = True, []
        m = cache.meta("derm"); cnt = m["label"].value_counts().to_dict()
        for k, v in ds["ham10000"]["expected_counts"].items():
            if cnt.get(k) != v:
                ok = False; msgs.append(f"HAM {k}: found {cnt.get(k)}, expected {v}")
        c = cache.meta("lc")["label"].value_counts()
        for k in PR.SPEC["lc"]["classes"]:
            if c.get(k) != ds["lc25000"]["expected_per_class"]:
                ok = False; msgs.append(f"LC25000 {k}: {c.get(k)}")
        cm = cache.meta("chexpert"); n_test = int((cm["split"] == "test").sum())
        if "chexpert_source" in cm and (cm["chexpert_source"] == "valid_split").all():
            gate.add("CheXpert evaluation set", TODO, f"official 500-study test images unavailable; using {n_test} test images from the radiologist-labelled validation set (patient-grouped split). Report this deviation.")
        elif n_test != ds["chexpert"]["expected_test_studies"]:
            ok = False; msgs.append(f"CheXpert test studies: {n_test}")
        bad = FAIL if cfg["gates"].get("strict_counts", True) else TODO
        gate.add("Class counts match the proposal's 'verify' items", PASS if ok else bad,
                 "; ".join(msgs) or "all counts match")
    sd = load_specdata(cache, "derm", "all")
    share = np.bincount(sd.true_idx).max() / len(sd.true_idx)
    floor_acc = float((np.full(len(sd.true_idx), np.bincount(sd.true_idx).argmax()) == sd.true_idx).mean())
    gate.add("Majority-class floor equals the largest class share", PASS if abs(floor_acc - share) < 1e-12 else FAIL,
             f"floor accuracy {floor_acc:.4f} = largest share {share:.4f}")


def frozen_path(cfg):
    return cfg["_results"] / "frozen_prompts.json"


def freeze_prompts(cfg):
    save_json(dict(sha256=PR.prompts_hash(), note="S3 frozen on the development split; test split opened after this file existed"), frozen_path(cfg))


def prompts_frozen(cfg) -> tuple:
    p = frozen_path(cfg)
    if not p.exists():
        return False, "Prompts not frozen: run scripts/03_gate2.py first"
    ok = json.loads(p.read_text())["sha256"] == PR.prompts_hash()
    return ok, "frozen hash matches current prompts" if ok else "prompts.py changed AFTER freezing - any post-hoc change must be reported as such (delete results/frozen_prompts.json to re-freeze)"
