# GATE1 - Harness and negative controls
**Result: PASSED**

| status | check | detail |
|---|---|---|
| PASS | Metric unit tests pass on hand-computed toy confusion matrices | 16 passed in 1.17s |
| PASS | Reweighting at natural prevalence == unweighted; Eq. 2 == weighted accuracy | max abs error = 3.22e-15 |
| PASS | Eq. 3 matches brute-force reweighting and resampling | pi*=0.2837 vs numeric crossing=0.2843; MC Acc(10%)=0.7645 vs Eq.2=0.7656 |
| PASS | Label-permutation control falls to chance or below (pilot, dev split) | 24 configs; worst permuted balanced accuracy = 0.514 |
| TODO | CheXpert evaluation set | official 500-study test images unavailable; using 162 test images from the radiologist-labelled validation set (patient-grouped split). Report this deviation. |
| PASS | Class counts match the proposal's 'verify' items | all counts match |
| PASS | Majority-class floor equals the largest class share | floor accuracy 0.6695 = largest share 0.6695 |
| PASS | Blank-image control runs; predicted-class distribution recorded | 272 rows -> results/gate1_blank_pilot.csv |
| SKIP | CLIP pipeline reproduces published ImageNet zero-shot accuracy | ImageNet was not supplied - this sanity check of the CLIP preprocessing was skipped |