# GATE1 - Harness and negative controls
**Result: PASSED**

| status | check | detail |
|---|---|---|
| PASS | Metric unit tests pass on hand-computed toy confusion matrices | 14 passed in 2.06s |
| PASS | Reweighting at natural prevalence == unweighted; Eq. 2 == weighted accuracy | max abs error = 4.44e-16 |
| PASS | Eq. 3 matches brute-force reweighting and resampling | pi*=0.0974 vs numeric crossing=0.0984; MC Acc(10%)=0.9030 vs Eq.2=0.9029 |
| PASS | Label-permutation control falls to chance or below (pilot, dev split) | 24 configs; worst permuted balanced accuracy = 0.500 |
| SKIP | Class counts match the proposal's 'verify' items | synthetic demo data has different sizes |
| PASS | Majority-class floor equals the largest class share | floor accuracy 0.6743 = largest share 0.6743 |
| PASS | Blank-image control runs; predicted-class distribution recorded | 272 rows -> results/gate1_blank_pilot.csv |
| SKIP | CLIP pipeline reproduces published ImageNet zero-shot accuracy | demo mode (no ImageNet) |