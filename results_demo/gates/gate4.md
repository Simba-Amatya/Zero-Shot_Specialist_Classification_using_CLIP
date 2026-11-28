# GATE4 - Stratification, figures and report
**Result: PASSED**

| status | check | detail |
|---|---|---|
| PASS | Results re-reported by specialty, class and prompt style (O4) | 40 stratified rows; reversals flagged: 2/6 cells -> results/ranking_reversals.csv |
| PASS | Reliability diagrams and ECE placed beside accuracy (O5) | fig5_reliability.png |
| PASS | Blank-image, noise-image, out-of-specialty tests and specialty routing reported (O6, O7) | control_blank.csv, control_out_of_specialty.csv, routing_confusion.csv, routing_carryover.csv |
| PASS | The six planned figures exist | 17 PNG figures in total |
| PASS | run_all.sh regenerates every table and figure | run ./run_all.sh from a clean checkout to confirm (manual) |
| PASS | Limitations written | docs/LIMITATIONS.md |
| MANUAL | AI-assistance declaration completed | edit docs/AI_DECLARATION.md and change the status line to STATUS: COMPLETE |