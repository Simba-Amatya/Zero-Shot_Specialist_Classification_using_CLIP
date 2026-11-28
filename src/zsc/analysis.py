"""The experiment itself: configurations -> predictions -> metrics -> rank correlations.

A *configuration* is (specialty, model, prompt style). Accuracy and the detection reference
(worst-class recall) are computed from the SAME predictions, with paired bootstrap resamples.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np, pandas as pd

from . import prompts as PR, classify as CL, metrics as M, prevalence as PV
from .bootstrap import cluster_weights, percentile_ci

FLOOR = "majority_floor"


@dataclass
class SpecData:
    spec: str
    kind: str
    meta: pd.DataFrame
    rows: np.ndarray            # indices into the full cached embedding array
    clusters: np.ndarray
    Y: np.ndarray               # (N,S) true disease / finding positive
    Mk: np.ndarray              # (N,S) valid-label mask
    true_idx: np.ndarray | None  # (N,) class index (multiclass)
    classes: list


@dataclass
class Bundle:
    sd: SpecData
    model: str
    style: str
    P: np.ndarray               # (N,S) predicted disease / positive
    conf: np.ndarray            # (N,S) confidence of the predicted label
    correct: np.ndarray         # (N,S) prediction correct (multiclass: 7-way / 5-way correctness)
    pred_idx: np.ndarray | None
    probs: np.ndarray


def load_specdata(cache, spec: str, split: str) -> SpecData:
    meta = cache.meta(spec)
    sel = np.where(meta["split"].values == split) [0] if split != "all" else np.arange(len(meta))
    m = meta.iloc[sel].reset_index(drop=True)
    P = PR.SPEC[spec]
    if P["kind"] == "multiclass":
        mp = {c: i for i, c in enumerate(P["classes"])}
        ti = m["label"].map(mp).values.astype(int)
        Y = np.isin(ti, PR.disease_idx(spec))[:, None]
        Mk = np.ones_like(Y, bool)
        classes = P["classes"]
    else:
        v = m[P["findings"]].values.astype(float)
        Mk, Y, ti, classes = (v == 0) | (v == 1), v == 1, None, P["findings"]
    return SpecData(spec, P["kind"], m, sel, m["cluster"].values, Y, Mk, ti, classes)


def make_bundle(cache, sd: SpecData, model: str, style: str, perm=None) -> Bundle:
    img = cache.img(model, sd.spec)[sd.rows]
    T = cache.text(model)
    txt = CL.text_for(T, sd.spec, style)
    if perm is not None:
        txt = CL.permute_text(txt, perm)
    out = CL.predict(img, txt, float(T["logit_scale"]))
    if sd.kind == "multiclass":
        pred = out["pred"]
        P = np.isin(pred, PR.disease_idx(sd.spec))[:, None]
        conf = out["probs"].max(1)[:, None]
        correct = (pred == sd.true_idx)[:, None]
        return Bundle(sd, model, style, P, conf, correct, pred, out["probs"])
    pp = out["pred_pos"]
    conf = out["probs"].max(-1)
    return Bundle(sd, model, style, pp, conf, pp == sd.Y, None, out["probs"])


def _ci(x, ci):
    lo, hi = percentile_ci(x, ci)
    return float(lo), float(hi)


# ------------------------------------------------------------------ the primary grid
def run_grid(cache, cfg, split="test", B=None, specs=None, models=None, styles=None):
    A = cfg["analysis"]
    B = A["bootstrap_n"] if B is None else B
    specs, models, styles = specs or PR.SPECS, models or list(cfg["models"]), styles or A["prompt_styles"]
    rep, bundles, sds = {}, {}, {}
    for si, spec in enumerate(specs):
        sd = load_specdata(cache, spec, split)
        sds[spec] = sd
        one = np.ones((1, len(sd.rows)))
        W = cluster_weights(sd.clusters, B, np.random.default_rng(cfg["seed"] + 7 * si)) if B else None
        for model in models:
            for style in styles:
                b = make_bundle(cache, sd, model, style)
                se, sp = M.se_sp(sd.Y, b.P, sd.Mk, one)
                r = dict(se=float(se[0]), sp=float(sp[0]), acc=float(M.accuracy_binary(sd.Y, b.P, sd.Mk, one)[0]))
                if B:
                    r["seB"], r["spB"] = M.se_sp(sd.Y, b.P, sd.Mk, W)
                    r["accB"] = M.accuracy_binary(sd.Y, b.P, sd.Mk, W)
                rep[(spec, model, style)] = r
                bundles[(spec, model, style)] = b
    return rep, bundles, sds


def _row(spec, model, style, label, pi, se, sp, acc, boot, ci):
    d = dict(specialty=spec, model=model, style=style, prev=label, pi=pi, Se=se, Sp=sp, acc=acc,
             bal_acc=(se + sp) / 2, wcr=min(se, sp), H_minus=1 - se, H_plus=1 - sp,
             pi_star=float(PV.floor_crossing(se, sp)))
    if boot is not None:
        seB, spB, accB = boot
        wB = M.worst_class_recall(seB, spB)
        for k, arr in (("acc", accB), ("wcr", wB), ("H_minus", 1 - seB), ("H_plus", 1 - spB),
                       ("pi_star", PV.floor_crossing(seB, spB))):
            d[f"{k}_lo"], d[f"{k}_hi"] = _ci(arr, ci)
    return d


def grid_table(rep, cfg) -> pd.DataFrame:
    A = cfg["analysis"]; ci = A["ci"]
    rows = []
    for (spec, model, style), r in rep.items():
        has = "seB" in r
        for pi in A["prevalence_levels"]:
            boot = (r["seB"], r["spB"], PV.acc_at(r["seB"], r["spB"], pi)) if has else None
            rows.append(_row(spec, model, style, f"{pi:.0%}", pi, r["se"], r["sp"], float(PV.acc_at(r["se"], r["sp"], pi)), boot, ci))
        boot = (r["seB"], r["spB"], r["accB"]) if has else None
        rows.append(_row(spec, model, style, "natural", np.nan, r["se"], r["sp"], r["acc"], boot, ci))
    df = pd.DataFrame(rows)
    # majority-class floor ("always benign"): reference rows, excluded from rank correlations
    fl = []
    for spec in sorted(df["specialty"].unique()):
        for lab, pi in [(f"{p:.0%}", p) for p in A["prevalence_levels"]]:
            fl.append(dict(specialty=spec, model=FLOOR, style="-", prev=lab, pi=pi, Se=0.0, Sp=1.0, acc=1 - pi,
                           bal_acc=0.5, wcr=0.0, H_minus=1.0, H_plus=0.0, pi_star=np.nan))
    df = pd.concat([df, pd.DataFrame(fl)], ignore_index=True)
    mc = df["model"] != FLOOR
    for lab, g in df[mc].groupby("prev"):
        df.loc[g.index, "rank_acc"] = g["acc"].rank(ascending=False, method="average")
        df.loc[g.index, "rank_wcr"] = g["wcr"].rank(ascending=False, method="average")
    return df


# ------------------------------------------------------------------ rank correlation (O1)
def _rho(keys, rep, pi):
    se = np.array([rep[k]["se"] for k in keys]); sp = np.array([rep[k]["sp"] for k in keys])
    rho0 = float(M.spearman(PV.acc_at(se, sp, pi), M.worst_class_recall(se, sp)))
    lo = hi = np.nan; boot = None
    if "seB" in rep[keys[0]]:
        seB = np.stack([rep[k]["seB"] for k in keys], 1); spB = np.stack([rep[k]["spB"] for k in keys], 1)
        boot = M.spearman(PV.acc_at(seB, spB, pi), M.worst_class_recall(seB, spB))
        lo, hi = _ci(boot, 0.95)
    return rho0, lo, hi, boot


def rank_corr_tables(rep, cfg):
    levels = cfg["analysis"]["prevalence_levels"]
    keys_all = list(rep.keys())
    specs = sorted({k[0] for k in keys_all}); models = sorted({k[1] for k in keys_all}); styles = sorted({k[2] for k in keys_all})
    groups = [("all", "all", keys_all)] + \
             [("specialty", s, [k for k in keys_all if k[0] == s]) for s in specs] + \
             [("model", m, [k for k in keys_all if k[1] == m]) for m in models] + \
             [("style", s, [k for k in keys_all if k[2] == s]) for s in styles]
    rows, boots = [], {}
    for dim, val, keys in groups:
        for pi in levels:
            if len(keys) < 3:
                continue
            r0, lo, hi, boot = _rho(keys, rep, pi)
            rows.append(dict(dimension=dim, value=val, prev=f"{pi:.0%}", pi=pi, n_configs=len(keys), rho=r0, rho_lo=lo, rho_hi=hi))
            if dim == "all" and boot is not None:
                boots[f"{pi:.2f}"] = boot
    df = pd.DataFrame(rows)
    return df[df.dimension == "all"].reset_index(drop=True), df, boots


def preregistered_verdict(rc: pd.DataFrame, thr: float) -> dict:
    low = rc[(rc["pi"] <= 0.10 + 1e-9)]
    hi50 = rc[np.isclose(rc["pi"], 0.5)]
    return dict(threshold=thr, rho_low=low[["prev", "rho", "rho_lo", "rho_hi"]].to_dict("records"),
                criterion_met=bool((low["rho"] < thr).all()), criterion_met_by_ci=bool((low["rho_hi"] < thr).all()),
                rho_at_50=float(hi50["rho"].iloc[0]) if len(hi50) else np.nan,
                direction_ok=bool(len(hi50) and low["rho"].min() < hi50["rho"].iloc[0]))


# ------------------------------------------------------------------ multiclass / findings / calibration (O3, O4, O5)
def multiclass_tables(cache, cfg, split="test"):
    A = cfg["analysis"]
    rows, pcr, conf_rows = [], [], []
    for si, spec in enumerate(["derm", "lc"]):
        sd = load_specdata(cache, spec, split)
        K = len(sd.classes)
        W = cluster_weights(sd.clusters, A["bootstrap_n"], np.random.default_rng(cfg["seed"] + 7 * PR.SPECS.index(spec)))
        share = np.bincount(sd.true_idx, minlength=K) / len(sd.true_idx)
        for model in cfg["models"]:
            for style in A["prompt_styles"]:
                b = make_bundle(cache, sd, model, style)
                Cb = M.weighted_confusion(W, sd.true_idx, b.pred_idx, K)
                C0 = M.weighted_confusion(np.ones((1, len(sd.rows))), sd.true_idx, b.pred_idx, K)
                m0, mB = M.mc_metrics(C0), M.mc_metrics(Cb)
                d = dict(specialty=spec, model=model, style=style, K=K, acc=float(m0["acc"][0]), bal_acc=float(m0["bal_acc"][0]),
                         macro_f1=float(m0["macro_f1"][0]), floor_acc=float(share.max()))
                for k in ("acc", "bal_acc", "macro_f1"):
                    d[f"{k}_lo"], d[f"{k}_hi"] = _ci(mB[k], A["ci"])
                e, bins = M.ece(b.conf, b.correct, A["ece_bins"])
                d["ece"] = e; d["mean_conf"] = float(b.conf.mean())
                rows.append(d)
                for c, rec in zip(sd.classes, m0["recall"][0]):
                    pcr.append(dict(specialty=spec, model=model, style=style, cls=c, recall=float(rec), support=int((sd.true_idx == sd.classes.index(c)).sum())))
                for bi, n, a, c in bins:
                    conf_rows.append(dict(specialty=spec, model=model, style=style, bin=bi, n=n, acc=a, conf=c))
                for ti, tn in enumerate(sd.classes):
                    for pj, pn in enumerate(sd.classes):
                        conf_rows.append(dict(specialty=spec, model=model, style=style, true=tn, pred=pn, count=float(C0[0, ti, pj]), bin=-1))
    sd = load_specdata(cache, "chexpert", split)
    chex = []
    one = np.ones((1, len(sd.rows)))
    for model in cfg["models"]:
        for style in A["prompt_styles"]:
            b = make_bundle(cache, sd, model, style)
            for s, f in enumerate(sd.classes):
                se, sp = M.se_sp(sd.Y[:, [s]], b.P[:, [s]], sd.Mk[:, [s]], one)
                chex.append(dict(specialty="chexpert", model=model, style=style, finding=f, Se=float(se[0]), Sp=float(sp[0]),
                                 prevalence=float(sd.Y[sd.Mk[:, s], s].mean()), n=int(sd.Mk[:, s].sum())))
                pcr.append(dict(specialty="chexpert", model=model, style=style, cls=f + " (+)", recall=float(se[0]), support=int(sd.Y[:, s].sum())))
                pcr.append(dict(specialty="chexpert", model=model, style=style, cls=f + " (-)", recall=float(sp[0]), support=int((~sd.Y[:, s] & sd.Mk[:, s]).sum())))
            e, bins = M.ece(b.conf, b.correct, A["ece_bins"], mask=sd.Mk)
            rows.append(dict(specialty="chexpert", model=model, style=style, K=2, acc=float(M.accuracy_binary(sd.Y, b.P, sd.Mk, one)[0]),
                             ece=e, mean_conf=float(b.conf.mean())))
            for bi, n, a, c in bins:
                conf_rows.append(dict(specialty="chexpert", model=model, style=style, bin=bi, n=n, acc=a, conf=c))
    return pd.DataFrame(rows), pd.DataFrame(pcr), pd.DataFrame(chex), pd.DataFrame(conf_rows)


def ranking_reversals(grid: pd.DataFrame) -> pd.DataFrame:
    """O4: does the model ranking (by worst-class recall / accuracy@10%) hold across specialties and prompt styles?"""
    g = grid[(grid.model != FLOOR)]
    rows = []
    for metric, prev in (("wcr", "natural"), ("acc", "10%"), ("acc", "natural")):
        gg = g[g.prev == prev]
        for dim in ("specialty", "style"):
            col = "specialty" if dim == "specialty" else "style"
            best = {}
            for val, h in gg.groupby(col):
                m = h.groupby("model")[metric].mean()
                best[val] = m.idxmax()
            rows.append(dict(metric=metric, prev=prev, across=dim, best_by_cell=str(best), reversal=len(set(best.values())) > 1))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ failures (O3)
def find_failures(cache, cfg, split="test"):
    from .data import load_image
    A = cfg["analysis"]; style = A["figure_style"]; k = A["failure_k"]
    out_dir = cfg["_results"] / "failures"; out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in PR.SPECS:
        sd = load_specdata(cache, spec, split)
        for model in cfg["models"]:
            b = make_bundle(cache, sd, model, style)
            for kind, cond in (("H_minus", sd.Mk & sd.Y & ~b.P), ("H_plus", sd.Mk & ~sd.Y & b.P)):
                cand = np.argwhere(cond)
                if len(cand) == 0:
                    continue
                sc = b.conf[cond]
                order = np.argsort(-sc)[:k]                         # most confident failures first
                for rank, o in enumerate(order):
                    i, s = cand[o]
                    if sd.kind == "multiclass":
                        true_l = PR.SPEC[spec]["names"][sd.classes[sd.true_idx[i]]]
                        pred_l = PR.SPEC[spec]["names"][sd.classes[b.pred_idx[i]]]
                        ptxt = "mean(S1,S2,S3) of '%s'" % pred_l if style == "S4" else PR.prompt_text(spec, style, b.pred_idx[i])
                    else:
                        f = sd.classes[s]
                        true_l = f if kind == "H_minus" else f"no {f}"
                        pred_l = f"no {f}" if kind == "H_minus" else f
                        ptxt = PR.prompt_text(spec, style, s, pos=(kind == "H_plus"))
                    img = load_image(sd.meta["path"].iloc[i]); img.thumbnail((320, 320))
                    fn = f"{spec}_{model}_{style}_{kind}_{rank}.png"; img.save(out_dir / fn)
                    rows.append(dict(specialty=spec, model=model, style=style, direction=kind, rank=rank, file=fn,
                                     image=sd.meta["path"].iloc[i], truth=true_l, predicted=pred_l, confidence=float(sc[o]), prompt=ptxt))
    df = pd.DataFrame(rows); df.to_csv(out_dir / "index.csv", index=False)
    return df
