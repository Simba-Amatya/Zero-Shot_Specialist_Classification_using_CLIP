"""SYNTHETIC DEMO DATA - for testing the pipeline only. Nothing here is a scientific result.

Writes exactly the same cache layout as scripts/01_embed.py, so every downstream script
(gates, grid, controls, figures, report) runs unchanged with `--demo`.

The generative story (deliberately gives the study something to find):
  * 'clip_b16'  - weak domain signal, strong built-in bias toward benign classes
                  => high accuracy on imbalanced data, poor disease detection
  * 'biomedclip'- stronger signal, mild bias toward disease classes
                  => lower accuracy on imbalanced data but better detection, more false alarms
"""
from __future__ import annotations
import zlib
import numpy as np, pandas as pd

from . import prompts as PR
from .data import meta_path, _split_groups
from .utils import unit, info

MODEL_PARAMS = {
    "clip_b16": dict(q=0.65, sig=dict(derm=0.50, chexpert=0.30, lc=0.34), route_noise=2.6,
                     bias=dict(derm=dict(nv=0.40, bkl=0.22, df=0.10, vasc=0.05, mel=0.0, bcc=0.0, akiec=0.0),
                               lc=dict(lung_n=0.10, colon_n=0.10, lung_aca=0.0, lung_scc=0.0, colon_aca=0.0),
                               chexpert=dict(pos=0.0, neg=0.30))),
    "biomedclip": dict(q=1.0, sig=dict(derm=0.62, chexpert=0.52, lc=0.50), route_noise=1.6,
                       bias=dict(derm=dict(nv=0.0, bkl=0.0, df=0.0, vasc=0.0, mel=0.12, bcc=0.10, akiec=0.12),
                                 lc=dict(lung_n=0.0, colon_n=0.0, lung_aca=0.05, lung_scc=0.05, colon_aca=0.05),
                                 chexpert=dict(pos=0.12, neg=0.0))),
}
STYLE_Q = {"S1": 0.75, "S2": 1.0, "S3": 0.90}
CHEX_PREV = {"Atelectasis": .25, "Cardiomegaly": .22, "Consolidation": .13, "Edema": .18, "Pleural Effusion": .24}


def make_image(path: str):
    """Procedural stand-in image so failure-pair figures work in demo mode."""
    from PIL import Image
    _, spec, iid, *rest = path.split(":")
    r = np.random.default_rng(zlib.crc32(path.encode()))
    n = 128
    yy, xx = np.mgrid[0:n, 0:n] / n - 0.5
    base = {"derm": (0.86, 0.68, 0.58), "chexpert": (0.12, 0.12, 0.12), "lc": (0.93, 0.80, 0.90)}.get(spec, (0.5, 0.6, 0.5))
    img = np.ones((n, n, 3)) * np.array(base)
    if spec == "derm":
        rad = 0.18 + 0.12 * r.random()
        blob = np.exp(-((xx - 0.05 * r.normal()) ** 2 + (yy - 0.05 * r.normal()) ** 2) / (2 * rad ** 2))
        img = img * (1 - blob[..., None]) + blob[..., None] * np.array([0.35, 0.2, 0.12])
    elif spec == "chexpert":
        for cx in (-0.2, 0.2):
            lung = np.exp(-(((xx - cx) / 0.14) ** 2 + (yy / 0.3) ** 2))
            img += lung[..., None] * 0.35
        img += 0.25 * np.exp(-(((xx + 0.05) / 0.12) ** 2 + ((yy - 0.1) / 0.18) ** 2))[..., None]
    else:
        img = img * (0.8 + 0.2 * r.random((n, n, 1))) + 0.15 * np.sin(18 * xx + 5 * r.random())[..., None] * np.array([0.6, 0.0, 0.8])
    img += 0.05 * r.normal(size=img.shape)
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))


def _meta(cfg, rng):
    d, seed = cfg["demo"], cfg["seed"]
    # --- derm: lesions with 1-3 images, real HAM10000 class proportions
    exp = cfg["datasets"]["ham10000"]["expected_counts"]
    cls = PR.SPEC["derm"]["classes"]
    p = np.array([exp[c] for c in cls], float); p /= p.sum()
    n = d["n_ham"]; n_les = int(n / 1.35)
    les_lab = rng.choice(cls, n_les, p=p)
    sizes = 1 + rng.poisson(0.35, n_les)
    lab = np.repeat(les_lab, sizes)[:n]; clu = np.repeat([f"L{i}" for i in range(n_les)], sizes)[:n]
    ids = [f"ISIC_{i:07d}" for i in range(len(lab))]
    derm = pd.DataFrame({"image_id": ids, "path": [f"synthetic:derm:{i}:{l}" for i, l in zip(ids, lab)],
                         "cluster": clu, "label": lab})
    derm["split"] = _split_groups(derm["cluster"].values, cfg["datasets"]["ham10000"]["dev_frac"], seed)
    # --- lc: balanced
    k = cfg["demo"]["n_lc"] // 5
    lc_cls = PR.SPEC["lc"]["classes"]
    lab = np.repeat(lc_cls, k); lab = lab[rng.permutation(len(lab))]
    ids = [f"{l}_{i}" for i, l in enumerate(lab)]
    lc = pd.DataFrame({"image_id": ids, "path": [f"synthetic:lc:{i}:{l}" for i, l in zip(ids, lab)],
                       "cluster": ids, "label": lab})
    sp = np.array(["test"] * len(lc), dtype=object)
    for c in lc_cls:
        idx = np.where(lc["label"].values == c)[0]
        sp[rng.permutation(idx)[: int(0.2 * len(idx))]] = "dev"
    lc["split"] = sp
    # --- chexpert: test + dev, one study per image
    rows = []
    for split, nn in (("test", d["n_chexpert_test"]), ("dev", d["n_chexpert_dev"])):
        for i in range(nn):
            rows.append({"image_id": f"study{split}{i}", "path": f"synthetic:chexpert:{split}{i}", "split": split,
                         "cluster": f"{split}-patient{i}",
                         **{f: int(rng.random() < CHEX_PREV[f]) for f in PR.FINDINGS}})
    return {"derm": derm, "lc": lc, "chexpert": pd.DataFrame(rows)}


def generate(cfg):
    info("Generating SYNTHETIC demo cache (not real data)")
    rng = np.random.default_rng(cfg["seed"])
    D = cfg["demo"]["dim"]
    metas = _meta(cfg, rng)
    for s, df in metas.items():
        df.to_csv(meta_path(cfg, s), index=False)
    m_spec = {s: unit(rng.normal(size=D)) for s in PR.SPECS}
    m_other = unit(rng.normal(size=D))
    cent = {"derm": unit(rng.normal(size=(7, D))), "lc": unit(rng.normal(size=(5, D))), "chexpert": unit(rng.normal(size=(5, D)))}
    for mi, (model, mp) in enumerate(MODEL_PARAMS.items()):
        r = np.random.default_rng(cfg["seed"] + 100 + mi)
        out = cfg["_cache"] / model; out.mkdir(parents=True, exist_ok=True)
        sigma = 1.0
        # ---------- image embeddings
        for spec, df in metas.items():
            a, N = mp["sig"][spec], len(df)
            v = m_spec[spec][None] + sigma * unit(r.normal(size=(N, D)))
            if spec == "chexpert":
                Y = df[PR.FINDINGS].values.astype(float)                        # (N,5)
                v += a * Y @ cent["chexpert"]
            else:
                idx = df["label"].map({c: i for i, c in enumerate(PR.SPEC[spec]["classes"])}).values
                v += a * cent[spec][idx]
            np.save(out / f"{spec}.npy", unit(v).astype(np.float32))
        # ---------- text embeddings
        T = {}
        for spec in PR.SPECS:
            P = PR.SPEC[spec]
            for style, qs in STYLE_Q.items():
                beta = 0.8 * mp["q"] * qs
                if P["kind"] == "multiclass":
                    K = len(P["classes"])
                    b = np.array([mp["bias"][spec][c] for c in P["classes"]]) + 0.08 * r.normal(size=K)
                    t = beta * cent[spec] + 0.6 * unit(r.normal(size=(K, D))) + (b + (0.1 if style == "S1" else 0.4))[:, None] * m_spec[spec]
                    T[f"{spec}__{style}"] = unit(t)
                else:
                    pos = beta * cent[spec] + 0.6 * unit(r.normal(size=(5, D))) + (mp["bias"][spec]["pos"] + 0.08 * r.normal(size=(5, 1))) * m_spec[spec]
                    nu = 0.55 if style in ("S1", "S2") else 0.2                  # CLIP-style negation blindness
                    neg = nu * beta * cent[spec] + 0.6 * unit(r.normal(size=(5, D))) + (mp["bias"][spec]["neg"] + 0.08 * r.normal(size=(5, 1))) * m_spec[spec]
                    T[f"{spec}__{style}"] = np.stack([unit(pos), unit(neg)], 1)
        T["route"] = unit(np.stack([m_spec[s] for s in PR.ROUTE_LABELS[:3]] + [m_other]) + mp["route_noise"] * 0.5 * unit(r.normal(size=(4, D))))
        T["logit_scale"] = np.array(100.0)
        np.savez(out / "text.npz", **{k: v.astype(np.float32) for k, v in T.items()})
        # ---------- controls (grey / noise) and out-of-specialty images
        g = unit(r.normal(size=D)); nz = unit(r.normal(size=D))
        grey = unit(g[None] + 0.05 * unit(r.normal(size=(1, D))))
        noise = unit(nz[None] + 0.35 * unit(r.normal(size=(cfg["analysis"]["n_noise_images"], D))))
        np.savez(out / "controls.npz", grey=grey.astype(np.float32), noise=noise.astype(np.float32))
        oos = unit(m_other[None] + 1.0 * unit(r.normal(size=(cfg["demo"]["n_oos"], D))))
        np.savez(out / "imagenet_val.npz", emb=oos.astype(np.float32), label=np.zeros(len(oos), int))
    return metas
