from __future__ import annotations
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _p(x) -> Path:
    x = Path(x)
    return x if x.is_absolute() else ROOT / x


def load_config(path=None, demo: bool = False) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["is_demo"] = bool(demo)
    P = cfg["paths"]
    cfg["_data"] = _p(P["data_root"])
    cfg["_cache"] = _p("cache_demo" if demo else P["cache_dir"])
    cfg["_results"] = _p("results_demo" if demo else P["results_dir"])
    if demo:
        cfg["analysis"]["bootstrap_n"] = min(cfg["analysis"]["bootstrap_n"], cfg["demo"]["bootstrap_n"])
    for d in (cfg["_cache"], cfg["_results"]):
        d.mkdir(parents=True, exist_ok=True)
    return cfg
