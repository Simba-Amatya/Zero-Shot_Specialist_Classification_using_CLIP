# GATE2 - Two models and the floor (Week-6 checkpoint)
**Result: PASSED**

| status | check | detail |
|---|---|---|
| PASS | Prompt style S3 frozen on the development split; test split opened only after this point | results/frozen_prompts.json frozen hash matches current prompts |
| PASS | Families (a), (b), (c) run end to end on all specialties and all four prompt styles | 24/24 configurations + majority floor |
| PASS | Accuracy / balanced-accuracy table complete for all configurations at natural prevalence | results/gate2_natural_table.csv |
| TODO | BiomedCLIP reproduces its published zero-shot LC25000 result | measured lung3=0.7377, colon2=0.8873. Fill gates.biomedclip_lc25000.published in config.yaml from the BiomedCLIP paper, then re-run. |
| MANUAL | Repository link submitted with the table and the Phase 1 control outputs | submit your repo URL + results/gate2_natural_table.csv + results/gates/gate1.md |