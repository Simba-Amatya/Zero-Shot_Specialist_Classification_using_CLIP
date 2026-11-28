from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np

from .config import load_config

C = dict(g="\033[92m", r="\033[91m", y="\033[93m", b="\033[94m", c="\033[96m", x="\033[0m", bold="\033[1m")


def setup(desc: str, extra=None):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--demo", action="store_true", help="synthetic data: no datasets / GPU / torch needed")
    p.add_argument("--config", default=None, help="path to an alternative config.yaml")
    if extra:
        extra(p)
    a = p.parse_args()
    return a, load_config(a.config, a.demo)


def banner(msg: str):
    line = "=" * 78
    print(f"\n{C['b']}{line}\n  {msg}\n{line}{C['x']}")


def info(msg: str):
    print(f"{C['c']}[info]{C['x']} {msg}")


def warn(msg: str):
    print(f"{C['y']}[warn]{C['x']} {msg}")


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def save_json(obj, path: Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
