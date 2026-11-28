"""Dataset readers -> one metadata table per specialty (cache/meta/<spec>.csv).

Columns (all specialties): image_id, path, split ('dev'|'test'), cluster
  derm / lc : label (class code)
  chexpert  : one 0/1/-1 column per finding
`cluster` is the unit resampled by the bootstrap (lesion id for HAM10000).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd

from . import prompts as PR

IMG_EXT = {".jpg", ".jpeg", ".png", ".JPEG", ".JPG", ".PNG"}


def load_image(path: str):
    from PIL import Image
    if str(path).startswith("synthetic:"):
        from .synthetic import make_image
        return make_image(str(path))
    return Image.open(path).convert("RGB")


def resolve_path(root: Path, rel: str) -> Path | None:
    parts = Path(rel).parts
    for k in range(min(len(parts), 4)):
        cand = root.joinpath(*parts[k:])
        if cand.exists():
            return cand
    return None


def _split_groups(groups: np.ndarray, frac: float, seed: int) -> np.ndarray:
    u = np.unique(groups)
    rng = np.random.default_rng(seed)
    dev = set(rng.permutation(u)[: int(round(frac * len(u)))])
    return np.where(np.isin(groups, list(dev)), "dev", "test")


def build_ham(cfg) -> pd.DataFrame:
    root = cfg["_data"] / cfg["datasets"]["ham10000"]["dir"]
    imgs = {p.stem: p for p in root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    md = list(root.rglob("HAM10000_metadata.csv"))
    if md:
        df = pd.read_csv(md[0]).rename(columns={"dx": "label"})[["lesion_id", "image_id", "label"]]
        df["cluster"] = df["lesion_id"]
    else:
        gt = list(root.rglob("*GroundTruth*.csv"))
        if not gt:
            raise FileNotFoundError(f"No HAM10000_metadata.csv or ISIC2018 GroundTruth csv under {root}")
        g = pd.read_csv(gt[0])
        cols = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
        df = pd.DataFrame({"image_id": g["image"], "label": [c.lower() for c in np.array(cols)[g[cols].values.argmax(1)]]})
        df["cluster"] = df["image_id"]  # ISIC csv has no lesion id -> per-image clusters (state this limitation)
    df["path"] = df["image_id"].map(lambda i: str(imgs[i]) if i in imgs else None)
    miss = df["path"].isna().sum()
    if miss:
        print(f"[warn] HAM10000: {miss} metadata rows have no image file; dropped")
    df = df.dropna(subset=["path"]).reset_index(drop=True)
    df["split"] = _split_groups(df["cluster"].values, cfg["datasets"]["ham10000"]["dev_frac"], cfg["seed"])
    return df[["image_id", "path", "split", "cluster", "label"]]


def build_lc(cfg) -> pd.DataFrame:
    root = cfg["_data"] / cfg["datasets"]["lc25000"]["dir"]
    rows = []
    for code in PR.SPEC["lc"]["classes"]:
        for d in root.rglob(code):
            if d.is_dir():
                rows += [(p.stem, str(p), code) for p in sorted(d.iterdir()) if p.suffix.lower() in (".jpeg", ".jpg", ".png")]
    if not rows:
        raise FileNotFoundError(f"No LC25000 class folders (lung_n, lung_aca, ...) under {root}")
    df = pd.DataFrame(rows, columns=["image_id", "path", "label"]).drop_duplicates("path")
    df["image_id"] = df["label"] + "_" + df["image_id"]
    df["cluster"] = df["image_id"]  # originals unknown (augmented images are NOT independent)
    rng = np.random.default_rng(cfg["seed"] + 1)
    split = np.array(["test"] * len(df), dtype=object)
    for c in df["label"].unique():  # stratified dev split
        idx = np.where(df["label"].values == c)[0]
        split[rng.permutation(idx)[: int(round(cfg["datasets"]["lc25000"]["dev_frac"] * len(idx)))]] = "dev"
    df["split"] = split
    return df[["image_id", "path", "split", "cluster", "label"]]


_IMG_INDEX = {}


def _index_images(root: Path) -> dict:
    """Index images by their last three path parts (patientNNN/studyN/viewN_frontal.jpg), skipping the huge train/ folder.
    Robust to the many ways CheXpert is unpacked (CheXpert-v1.0/valid/..., test/..., a flat patient folder, ...)."""
    import os
    key = str(root)
    if key not in _IMG_INDEX:
        idx = {}
        for dp, dn, fn in os.walk(root):
            dn[:] = [d for d in dn if d != "train"]
            for f in fn:
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    q = Path(dp) / f
                    idx.setdefault(q.parts[-3:], q)
        _IMG_INDEX[key] = idx
    return _IMG_INDEX[key]


def _chexpert_frame(csv: Path, root: Path, split: str) -> pd.DataFrame:
    d = pd.read_csv(csv)
    pcol = "Path" if "Path" in d.columns else "Study"
    if "Frontal/Lateral" in d.columns:
        d = d[d["Frontal/Lateral"] == "Frontal"]
    rel = d[pcol].astype(str)
    if pcol == "Study":
        rel = rel + "/view1_frontal.jpg"
    paths = [resolve_path(root, r) for r in rel]                      # fast path: the layout in the csv
    if any(p is None for p in paths):                                  # otherwise look the images up by patient/study/view
        idx = _index_images(root)
        paths = [p or idx.get(Path(r).parts[-3:]) for p, r in zip(paths, rel)]
    out = pd.DataFrame({"image_id": rel.values, "path": [str(p) if p else None for p in paths], "split": split})
    out["cluster"] = d[pcol].astype(str).str.replace(r"/view\d+_.*$", "", regex=True).values
    for f in PR.FINDINGS:
        out[f] = d[f].values if f in d.columns else np.nan
    out[PR.FINDINGS] = out[PR.FINDINGS].fillna(0.0).astype(int)  # blank -> negative (valid/test sets have no -1)
    return out


def build_chexpert(cfg) -> pd.DataFrame:
    """Dev/test split for CheXpert, both with radiologist-consensus labels.

    The 500-study radiologist TEST set is a hidden competition set: its labels (groundtruth.csv) are public but its
    images are not part of the public download (Kaggle / Stanford 'CheXpert-v1.0-small' = train + valid only).
    test_source: official    -> require the test images (error if absent)
                 valid_split -> split valid.csv (200 studies, radiologist consensus) by patient into dev / test
                 auto        -> official if the test images are present, otherwise valid_split (default)
    """
    c = cfg["datasets"]["chexpert"]
    root = cfg["_data"] / c["dir"]
    mode = c.get("test_source", "auto")

    def read(csv_name, split):
        f = next(iter(root.rglob(csv_name)), None)
        if f is None:
            raise FileNotFoundError(f"CheXpert: {csv_name} not found under {root}")
        return _chexpert_frame(f, root, split)

    valid = read(c["valid_csv"], "dev")
    test = None
    if mode in ("auto", "official") and next(iter(root.rglob(c["test_csv"])), None) is not None:
        t = read(c["test_csv"], "test")
        if len(t) and t["path"].notna().mean() >= 0.9:
            test = t
    if test is None and mode == "official":
        raise FileNotFoundError("CheXpert: test_source=official but the images of the 500 test studies were not found (they are not in the public download)")
    if test is not None:
        df = pd.concat([valid, test], ignore_index=True)
        df["chexpert_source"] = "official_test"
    else:
        df = valid.dropna(subset=["path"]).copy()
        df["split"] = _split_groups(df["cluster"].values, c.get("valid_split_dev_frac", 0.2), cfg["seed"])
        df["chexpert_source"] = "valid_split"
        print("[note] CheXpert: the 500-study test IMAGES are not in your download (they are a hidden competition set). "
              f"Using the {df['cluster'].nunique()} radiologist-labelled validation studies instead, split by patient into dev/test.")
    miss = df["path"].isna().sum()
    if miss:
        print(f"[warn] CheXpert: {miss} rows have no image file; dropped")
    return df.dropna(subset=["path"]).reset_index(drop=True)


BUILDERS = {"derm": build_ham, "lc": build_lc, "chexpert": build_chexpert}


def meta_path(cfg, spec: str) -> Path:
    d = cfg["_cache"] / "meta"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{spec}.csv"


def build_and_save_meta(cfg, spec: str) -> pd.DataFrame:
    df = BUILDERS[spec](cfg)
    df.to_csv(meta_path(cfg, spec), index=False)
    return df


def list_imagenet(cfg):
    root = cfg["_data"] / cfg["datasets"]["imagenet"]["dir"]
    wnids = sorted(p.name for p in root.iterdir() if p.is_dir())
    paths, labels = [], []
    for i, w in enumerate(wnids):
        for p in sorted((root / w).iterdir()):
            if p.name.startswith(".") or p.suffix.lower() not in (".jpeg", ".jpg", ".png"):   # .DS_Store, ._file, Thumbs.db ...
                continue
            paths.append(str(p)); labels.append(i)
    n = cfg["datasets"]["imagenet"]["n_images"]
    if n < len(paths):
        sel = np.sort(np.random.default_rng(cfg["seed"]).choice(len(paths), n, replace=False))
        paths = [paths[i] for i in sel]; labels = [labels[i] for i in sel]
    return paths, np.array(labels)
