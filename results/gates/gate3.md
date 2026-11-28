# GATE3 - The primary experiment
**Result: PASSED**

| status | check | detail |
|---|---|---|
| PASS | Label-permutation control falls to chance or below (full grid, test split) | 24 configs; worst permuted balanced accuracy = 0.530 |
| PASS | At 50 % prevalence accuracy equals balanced accuracy for every binary configuration | max |acc - bal_acc| = 0.00e+00 over 24 configs |
| PASS | Spearman rho between accuracy and worst-class-recall rankings at each prevalence, with CIs | 1%: 0.71 [0.58,0.77]; 5%: 0.76 [0.64,0.79]; 10%: 0.78 [0.69,0.82]; 50%: 0.79 [0.71,0.84] |
| PASS | All graded conditions present with H+ and H- counted | 96/96 conditions |
| PASS | Every claimed failure saved as an image pair, not only a count | 36 images across 12 (specialty, model, direction) cells |
| MANUAL | Stretch arm (PMC-CLIP) added only if all of the above passed with time remaining | optional - add a model entry + loader only if you have time |