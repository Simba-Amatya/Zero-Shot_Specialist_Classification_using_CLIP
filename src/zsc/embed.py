"""REAL embedding pipeline (needs torch + open_clip + datasets). Each image/text is embedded ONCE and cached;
every later step is a matrix operation. Chunk checkpoints make a crashed run resumable."""
from __future__ import annotations
from pathlib import Path
import numpy as np

from . import prompts as PR
from .data import load_image, list_imagenet
from .utils import info


def _torch():
    import torch, torch.nn.functional as F
    return torch, F


def load_model(mcfg, device):
    import open_clip
    kw = {"pretrained": mcfg["pretrained"]} if mcfg.get("pretrained") else {}
    model, _, pre = open_clip.create_model_and_transforms(mcfg["open_clip_name"], **kw)
    tok = open_clip.get_tokenizer(mcfg["open_clip_name"])
    return model.eval().to(device), pre, tok


def encode_texts(model, tok, texts, device, ctx, bs=512):
    torch, F = _torch()
    outs = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            t = tok(texts[i:i + bs], context_length=ctx).to(device)
            outs.append(F.normalize(model.encode_text(t).float(), dim=-1).cpu().numpy())
    return np.concatenate(outs)


def build_text_cache(model, tok, mcfg, device, out_path: Path):
    ctx = mcfg["context_length"]
    T = {}
    for spec in PR.SPECS:
        for style in ("S1", "S2", "S3"):
            ct = PR.class_texts(spec, style)
            if PR.SPEC[spec]["kind"] == "multiclass":
                T[f"{spec}__{style}"] = encode_texts(model, tok, ct, device, ctx)
            else:
                flat = [t for pair in ct for t in pair]
                e = encode_texts(model, tok, flat, device, ctx)
                T[f"{spec}__{style}"] = e.reshape(len(ct), 2, -1)
    T["route"] = encode_texts(model, tok, PR.ROUTE_PROMPTS, device, ctx)
    T["logit_scale"] = np.array(float(model.logit_scale.exp().item()))
    np.savez(out_path, **T)


def _reset_stale_chunks(ckpt_dir: Path, tag: str, paths, chunk: int):
    """Partial chunks are only valid for the exact same list of files. If the list changed (e.g. junk files removed),
    resuming would silently misalign embeddings and labels, so the old chunks are thrown away."""
    import hashlib
    sig = hashlib.md5(("\n".join(map(str, paths)) + f"|{chunk}").encode()).hexdigest()
    sf = ckpt_dir / f"{tag}.sig"
    if sf.exists() and sf.read_text() != sig:
        for f in ckpt_dir.glob(f"{tag}_*.npy"):
            f.unlink()
        info(f"{tag}: file list changed since the last attempt - discarding its partial chunks")
    sf.write_text(sig)


def embed_paths(model, pre, paths, device, bs, nw, ckpt_dir: Path, tag: str, chunk=4096):
    torch, F = _torch()
    from torch.utils.data import DataLoader, Dataset
    from tqdm import tqdm

    class DS(Dataset):
        def __init__(self, p): self.p = p
        def __len__(self): return len(self.p)
        def __getitem__(self, i): return pre(load_image(self.p[i]))

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _reset_stale_chunks(ckpt_dir, tag, paths, chunk)
    parts, files = [], []
    for ci, s in enumerate(range(0, len(paths), chunk)):
        f = ckpt_dir / f"{tag}_{ci:05d}.npy"
        files.append(f)
        if not f.exists():
            dl = DataLoader(DS(paths[s:s + chunk]), batch_size=bs, num_workers=nw)
            outs = []
            for x in tqdm(dl, desc=f"{tag} chunk {ci}", leave=False):
                with torch.no_grad(), torch.autocast(device_type="cuda", enabled=(device == "cuda")):
                    z = model.encode_image(x.to(device, non_blocking=True))
                outs.append(F.normalize(z.float(), dim=-1).cpu().numpy())
            np.save(f, np.concatenate(outs))
        parts.append(np.load(f))
    emb = np.concatenate(parts).astype(np.float32)
    for f in files:
        f.unlink()
    (ckpt_dir / f"{tag}.sig").unlink(missing_ok=True)
    return emb


def control_images(n_noise, seed):
    from PIL import Image
    r = np.random.default_rng(seed)
    grey = Image.fromarray(np.full((224, 224, 3), 128, np.uint8))
    noise = [Image.fromarray(np.clip(r.normal(128, 50, (224, 224, 3)), 0, 255).astype(np.uint8)) for _ in range(n_noise)]
    return grey, noise


def imagenet_text(model, tok, device, ctx):
    from open_clip.zero_shot_metadata import IMAGENET_CLASSNAMES, OPENAI_IMAGENET_TEMPLATES
    torch, F = _torch()
    from .utils import unit
    out = []
    for name in IMAGENET_CLASSNAMES:
        e = encode_texts(model, tok, [t(name) for t in OPENAI_IMAGENET_TEMPLATES], device, ctx)
        out.append(unit(e.mean(0)))
    return np.stack(out)


def embed_all(cfg, model_keys, targets, device, bs, nw, force=False, skip_imagenet=False):
    torch, _ = _torch()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    info(f"device = {device}")
    from .data import build_and_save_meta, meta_path
    import pandas as pd
    for mk in model_keys:
        mcfg = cfg["models"][mk]
        out = cfg["_cache"] / mk; out.mkdir(parents=True, exist_ok=True)
        info(f"loading {mcfg['label']}")
        model, pre, tok = load_model(mcfg, device)
        if force or not (out / "text.npz").exists():
            build_text_cache(model, tok, mcfg, device, out / "text.npz"); info("text embeddings cached")
        for spec in PR.SPECS:
            if spec not in targets:
                continue
            f = out / f"{spec}.npy"
            if f.exists() and not force:
                info(f"{mk}/{spec} cached"); continue
            mp = meta_path(cfg, spec)
            df = pd.read_csv(mp) if mp.exists() else build_and_save_meta(cfg, spec)
            np.save(f, embed_paths(model, pre, df["path"].tolist(), device, bs, nw, out / ".partial", spec))
        if "controls" in targets and (force or not (out / "controls.npz").exists()):
            grey, noise = control_images(cfg["analysis"]["n_noise_images"], cfg["seed"])
            e = embed_paths_from_pil(model, pre, [grey] + noise, device)
            np.savez(out / "controls.npz", grey=e[:1], noise=e[1:])
        if "imagenet" in targets and not skip_imagenet and (force or not (out / "imagenet_val.npz").exists()):
            paths, labels = list_imagenet(cfg)
            emb = embed_paths(model, pre, paths, device, bs, nw, out / ".partial", "imagenet")
            np.savez(out / "imagenet_val.npz", emb=emb, label=labels)
            np.save(out / "imagenet_text.npy", imagenet_text(model, tok, device, mcfg["context_length"]))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


def embed_paths_from_pil(model, pre, imgs, device):
    torch, F = _torch()
    x = torch.stack([pre(i) for i in imgs]).to(device)
    with torch.no_grad():
        return F.normalize(model.encode_image(x).float(), dim=-1).cpu().numpy()
