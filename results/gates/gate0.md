# GATE0 - Benchmark and literature audit
**Result: PASSED**

| status | check | detail |
|---|---|---|
| PASS | HAM10000 class counts regenerated from metadata | {'nv': 6705, 'mel': 1113, 'bkl': 1099, 'bcc': 514, 'akiec': 327, 'vasc': 142, 'df': 115} |
| TODO | CheXpert evaluation set | official 500-study test images are not in the public download; using the radiologist-labelled validation set split by patient (162 test / 40 dev images) |
| PASS | LC25000 class counts regenerated | {'lung_n': 5000, 'lung_aca': 5000, 'lung_scc': 5000, 'colon_n': 5000, 'colon_aca': 5000} |
| SKIP | ImageNet validation folder present | ImageNet not supplied - Gate 1 reproduction check will be skipped |
| PASS | OpenAI CLIP ViT-B/16 weights load |  |
| PASS | BiomedCLIP weights load |  |
| MANUAL | Key papers located and read | tick this off yourself (Section 12 of the proposal) |
| MANUAL | CheXpert data-use terms accepted | Stanford AIMI terms of use |