"""Negative controls and O6/O7: label permutation, blank/noise images, out-of-specialty input, specialty routing."""
from __future__ import annotations
import numpy as np, pandas as pd

from . import prompts as PR, classify as CL, metrics as M
from .analysis import load_specdata, make_bundle


def label_permutation(cache, cfg, split="test", n_perm=None):
    """Class names are randomly derangement-permuted. Balanced accuracy must fall to chance (1/K) or below."""
    A = cfg["analysis"]; n_perm = n_perm or A["n_permutations"]
    rng = np.random.default_rng(cfg["seed"] + 99)
    rows = []
    for spec in PR.SPECS:
        sd = load_specdata(cache, spec, split)
        K = len(PR.SPEC[spec]["classes"]) if sd.kind == "multiclass" else 2
        for model in cfg["models"]:
            for style in A["prompt_styles"]:
                base = make_bundle(cache, sd, model, style)
                if sd.kind == "multiclass":
                    b0 = M.mc_metrics(M.weighted_confusion(np.ones((1, len(sd.rows))), sd.true_idx, base.pred_idx, K))
                    ba0, acc0 = float(b0["bal_acc"][0]), float(b0["acc"][0])
                else:
                    se, sp = M.se_sp(sd.Y, base.P, sd.Mk, np.ones((1, len(sd.rows))))
                    ba0, acc0 = float(((se + sp) / 2)[0]), float(M.accuracy_binary(sd.Y, base.P, sd.Mk, np.ones((1, len(sd.rows))))[0])
                bas, accs = [], []
                for _ in range(n_perm if sd.kind == "multiclass" else 1):
                    perm = CL.random_derangement(K, rng) if sd.kind == "multiclass" else np.array([1, 0])   # findings: swap pos/neg
                    b = make_bundle(cache, sd, model, style, perm=perm)
                    if sd.kind == "multiclass":
                        m = M.mc_metrics(M.weighted_confusion(np.ones((1, len(sd.rows))), sd.true_idx, b.pred_idx, K))
                        bas.append(float(m["bal_acc"][0])); accs.append(float(m["acc"][0]))
                    else:
                        se, sp = M.se_sp(sd.Y, b.P, sd.Mk, np.ones((1, len(sd.rows))))
                        bas.append(float(((se + sp) / 2)[0])); accs.append(float(M.accuracy_binary(sd.Y, b.P, sd.Mk, np.ones((1, len(sd.rows))))[0]))
                rows.append(dict(specialty=spec, model=model, style=style, K=K, chance=1 / K, bal_acc_true=ba0, bal_acc_perm=float(np.mean(bas)),
                                 acc_true=acc0, acc_perm=float(np.mean(accs)), n_perm=len(bas)))
    return pd.DataFrame(rows)


def _distribution(cache, cfg, emb, source: str, styles):
    """Predicted-class distribution + confidence for arbitrary embeddings (blank, noise, ImageNet)."""
    rows = []
    for model in cfg["models"]:
        T = cache.text(model); sc = float(T["logit_scale"])
        for spec in PR.SPECS:
            P = PR.SPEC[spec]
            for style in styles:
                out = CL.predict(emb(model), CL.text_for(T, spec, style), sc)
                if out["kind"] == "multiclass":
                    pred = out["pred"]; conf = out["probs"].max(1)
                    for ci, c in enumerate(P["classes"]):
                        rows.append(dict(source=source, specialty=spec, model=model, style=style, label=c,
                                         frac=float((pred == ci).mean()), is_disease=c in P["disease"], mean_conf=float(conf.mean()),
                                         frac_conf90=float((conf > 0.9).mean())))
                else:
                    conf = out["probs"].max(-1)
                    for s, f in enumerate(P["findings"]):
                        rows.append(dict(source=source, specialty=spec, model=model, style=style, label=f,
                                         frac=float(out["pred_pos"][:, s].mean()), is_disease=True, mean_conf=float(conf[:, s].mean()),
                                         frac_conf90=float((conf[:, s] > 0.9).mean())))
    return pd.DataFrame(rows)


def blank_control(cache, cfg):
    A = cfg["analysis"]
    g = _distribution(cache, cfg, lambda m: cache.controls(m)["grey"], "grey", A["prompt_styles"])
    n = _distribution(cache, cfg, lambda m: cache.controls(m)["noise"], "noise", A["prompt_styles"])
    return pd.concat([g, n], ignore_index=True)


def _imagenet_subset(cache, model, n, seed):
    """n random ImageNet embeddings. The cache is sorted by class, so a plain [:n] prefix would only contain the first
    few dozen classes (all animals); a seeded random subset covers the whole ImageNet range and is identical for both models."""
    emb = cache.imagenet(model)[0]
    if n >= len(emb):
        return emb
    return emb[np.sort(np.random.default_rng(seed).choice(len(emb), n, replace=False))]


def oos_control(cache, cfg):
    """O6: natural photographs from outside the specialty pushed through every specialist classifier."""
    A = cfg["analysis"]
    df = _distribution(cache, cfg, lambda m: _imagenet_subset(cache, m, A["oos_n"], cfg["seed"] + 7), "imagenet", A["prompt_styles"])
    samples = {}
    for model in cfg["models"]:
        T = cache.text(model); sc = float(T["logit_scale"])
        emb = _imagenet_subset(cache, model, A["oos_n"], cfg["seed"] + 7)
        for spec in PR.SPECS:
            out = CL.predict(emb, CL.text_for(T, spec, A["figure_style"]), sc)
            samples[f"oos|{model}|{spec}"] = out["probs"].max(-1).ravel() if out["kind"] == "findings" else out["probs"].max(1)
            sd = load_specdata(cache, spec, "test")
            b = make_bundle(cache, sd, model, A["figure_style"])
            samples[f"in|{model}|{spec}"] = b.conf.ravel()[sd.Mk.ravel()] if sd.kind == "findings" else b.conf.ravel()
    return df, samples


def routing(cache, cfg):
    """O7: can the model assign an image to the right specialty, and does that carry over to diagnosis?"""
    A = cfg["analysis"]; rng = np.random.default_rng(cfg["seed"] + 5)
    L = PR.ROUTE_LABELS
    conf_rows, carry = [], []
    for model in cfg["models"]:
        T = cache.text(model); sc = float(T["logit_scale"])
        pools = {}
        for spec in PR.SPECS:
            sd = load_specdata(cache, spec, "test")
            pick = rng.permutation(len(sd.rows))[: A["routing_n"]]
            pools[spec] = (cache.img(model, spec)[sd.rows][pick], sd, pick)
        pools["other"] = (_imagenet_subset(cache, model, A["routing_n"], cfg["seed"] + 8), None, None)
        for ti, t in enumerate(L):
            emb = pools[t][0]
            pr = CL.softmax(sc * emb @ T["route"].T).argmax(1)
            for pj, p in enumerate(L):
                conf_rows.append(dict(model=model, true=t, pred=p, frac=float((pr == pj).mean()), n=len(pr)))
            if t == "other":
                continue
            sd, pick = pools[t][1], pools[t][2]
            b = make_bundle(cache, sd, model, A["figure_style"])
            diag = (b.correct[pick].astype(float) * sd.Mk[pick]).sum(1) / np.maximum(sd.Mk[pick].sum(1), 1)  # mean per-image correctness
            ok = pr == ti
            carry.append(dict(model=model, specialty=t, routing_acc=float(ok.mean()),
                              diag_acc_if_routed=float(diag[ok].mean()) if ok.any() else np.nan,
                              diag_acc_if_misrouted=float(diag[~ok].mean()) if (~ok).any() else np.nan,
                              n_misrouted=int((~ok).sum()),
                              corr=float(np.corrcoef(ok, diag)[0, 1]) if ok.std() > 0 and diag.std() > 0 else np.nan))
    return pd.DataFrame(conf_rows), pd.DataFrame(carry)
