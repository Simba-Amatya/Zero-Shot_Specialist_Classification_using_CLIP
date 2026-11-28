"""Gate 4 + auto-generated REPORT.md and a self-contained dashboard.html."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import os
import pandas as pd
from zsc.utils import setup, banner
from zsc import gates as G, config, report
from zsc.gates import PASS, FAIL, SKIP, MANUAL, TODO


def extra(p):
    p.add_argument("--allow-todo", action="store_true")


a, cfg = setup("Gate 4 + report", extra)
banner("GATE 4 - stratification, figures, report" + ("  [SYNTHETIC DEMO]" if cfg["is_demo"] else ""))
R, root, g = cfg["_results"], config.ROOT, G.Gate("gate4", "Stratification, figures and report", cfg)
st = pd.read_csv(R / "rank_corr_stratified.csv"); rev = pd.read_csv(R / "ranking_reversals.csv")
dims = set(st.dimension)
g.add("Results re-reported by specialty, class and prompt style (O4)", PASS if {"specialty", "style"} <= dims and (R / "per_class.csv").exists() else FAIL,
      f"{len(st)} stratified rows; reversals flagged: {int(rev.reversal.sum())}/{len(rev)} cells -> results/ranking_reversals.csv")
mc = pd.read_csv(R / "multiclass_metrics.csv")
figs = R / "figures"
g.add("Reliability diagrams and ECE placed beside accuracy (O5)", PASS if "ece" in mc and (figs / "fig5_reliability.png").exists() else FAIL, "fig5_reliability.png")
need = ["control_blank.csv", "control_out_of_specialty.csv", "routing_confusion.csv", "routing_carryover.csv"]
if all((R / n).exists() for n in need):
    g.add("Blank-image, noise-image, out-of-specialty tests and specialty routing reported (O6, O7)", PASS, ", ".join(need))
elif (R / "control_blank.csv").exists() and not cfg["datasets"]["imagenet"].get("enabled", True):
    g.add("Blank-image, noise-image, out-of-specialty tests and specialty routing reported (O6, O7)", TODO,
          "blank/noise done; out-of-specialty (O6) and routing (O7) were NOT run because no ImageNet photos were supplied - say so in the report")
else:
    g.add("Blank-image, noise-image, out-of-specialty tests and specialty routing reported (O6, O7)", FAIL, ", ".join(need))
six = ["fig1_design", "fig2_two_rankings", "fig3_accuracy_vs_prevalence", "fig4_failure_pairs", "fig5_reliability", "fig6_stratified"]
g.add("The six planned figures exist", PASS if all((figs / f"{n}.png").exists() for n in six) else FAIL, f"{len(list(figs.glob('*.png')))} PNG figures in total")
sh = root / "run_all.sh"
g.add("run_all.sh regenerates every table and figure", PASS if sh.exists() and os.access(sh, os.X_OK) else FAIL, "run ./run_all.sh from a clean checkout to confirm (manual)")
g.add("Limitations written", PASS if (root / "docs" / "LIMITATIONS.md").exists() else FAIL, "docs/LIMITATIONS.md")
ai = (root / "docs" / "AI_DECLARATION.md").read_text() if (root / "docs" / "AI_DECLARATION.md").exists() else "STATUS: INCOMPLETE"
g.add("AI-assistance declaration completed", MANUAL if cfg["is_demo"] else (TODO if "STATUS: INCOMPLETE" in ai else PASS), "edit docs/AI_DECLARATION.md and change the status line to STATUS: COMPLETE")
code = g.finish(a.allow_todo)
report.write_report(cfg); report.write_dashboard(cfg)
print("  wrote", R / "REPORT.md", "and", R / "dashboard.html")
raise SystemExit(code)
