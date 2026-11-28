"""Render all figures from the result tables."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from zsc.utils import setup, banner
from zsc.cache import Cache
from zsc.figures import Fig

a, cfg = setup("Figures")
banner("FIGURES")
out = Fig(cfg).all(Cache(cfg))
print(f"\n  {len(out)} figures written to {cfg['_results'] / 'figures'}")
