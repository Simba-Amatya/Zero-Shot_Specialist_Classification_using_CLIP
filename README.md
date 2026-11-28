# Zero-Shot Specialist Classification using CLIP

> **Does the model that scores highest on accuracy also catch the disease the specialist is looking for?**
> UCS532 sessional - Amatya Simba, Roll No. 1024170346

A complete, gated, reproducible pipeline that implements the proposal: two frozen CLIP-family models
(OpenAI CLIP ViT-B/16, BiomedCLIP) + a majority-class floor, evaluated on dermatology (HAM10000),
radiology (CheXpert) and histopathology (LC25000), with a **prompt manipulation** (S1-S4), an **exact prevalence sweep**
(1 / 5 / 10 / 50 %), **both error directions counted separately**, calibration, negative controls,
specialty routing, 17 figures, auto-generated report and dashboard.

> **Status:** the pipeline runs end-to-end and all gates pass on **synthetic demo data** (`--demo`); the unit tests pass, and the launcher's dataset readers were checked on small mock folders.
> It has **not** been run on the real datasets or real model weights (they cannot be downloaded in the environment it was written in).
> The first real run will probably need small path fixes in `src/zsc/data.py` - that is exactly what Gate 0 is for.
> Numbers marked *verify* (ImageNet 68.3 %, BiomedCLIP LC25000 published values) must be confirmed against the papers.

## 1. Pipeline at a glance

```mermaid
flowchart LR
  subgraph P0[Phase 0]
    A[00_verify_data] --> G0{{Gate 0}}
  end
  subgraph P1[Phase 1]
    B[01_embed<br/>cache once] --> C[02_gate1<br/>harness + controls] --> G1{{Gate 1}}
  end
  subgraph P2[Phase 2]
    D[03_gate2<br/>dev table, FREEZE prompts,<br/>BiomedCLIP reproduction] --> G2{{Gate 2<br/>Week-6}}
  end
  subgraph P3[Phase 3]
    E[04_run_grid<br/>96 conditions] --> G3{{05_gate3}}
  end
  subgraph P4[Phase 4]
    F[06_stratify_controls] --> H[07_figures] --> G4{{08_gate4 + report}}
  end
  G0 --> B
  G1 --> D
  G2 --> E
  G3 --> F
```

```mermaid
flowchart TD
  IMG[image] --> IE[frozen image encoder] --> CACHE[(cached embeddings)]
  TXT[prompts S1 S2 S3] --> TE[frozen text encoder] --> CACHE
  CACHE --> S4[S4 = mean S1..S3]
  CACHE --> SIM[cosine x logit-scale -> softmax -> argmax]
  S4 --> SIM
  SIM --> PRED[predictions + confidence]
  PRED --> SESP[Se, Sp unweighted]
  SESP --> EQ2["Acc(pi) = pi*Se + (1-pi)*Sp  (Eq.2)"]
  SESP --> EQ3["pi* = (1-Sp)/(1+Se-Sp)  (Eq.3)"]
  SESP --> HARM["H- = 1-Se, H+ = 1-Sp  (Eq.4)"]
  PRED --> ECE["ECE (Eq.5)"]
  EQ2 --> RA[rank by accuracy]
  SESP --> RW["rank by worst-class recall min(Se,Sp)"]
  RA --> RHO{{Spearman rho per prevalence}}
  RW --> RHO
```

### Key design decisions (why the code looks the way it does)
| Proposal idea | Where / how |
|---|---|
| Nothing trained; embed once, everything else is a matrix op | `embed.py` -> `cache/`; `analysis.py` only uses cached arrays |
| Prompts frozen before the test split is opened | `03_gate2.py` writes a SHA-256 of all prompt text; `04_run_grid.py` **refuses to run** if it is missing or changed |
| Exact prevalence axis | `prevalence.py` Eq.1-3, checked against weighted accuracy and Monte-Carlo resampling in Gate 1 |
| Paired comparisons | one bootstrap weight matrix per specialty is shared by *all* configurations (`bootstrap.py`) |
| HAM10000 clustered by lesion | `cluster = lesion_id`; also the dev/test split is grouped by lesion |
| Same predictions feed both rankings | `analysis.run_grid` -> `grid_table` + `rank_corr_tables` |
| Majority floor excluded from rho | `FLOOR` rows are added to tables but never to rank correlations |
| Gates stop the run | each gate script exits non-zero; `run_all.sh` uses `set -e` |

## 2. Install on Linux + VS Code

```bash
# 0. system packages (Ubuntu/Debian)
sudo apt update && sudo apt install -y python3 python3-venv python3-pip git build-essential
# VS Code: https://code.visualstudio.com/docs/setup/linux  (or: sudo snap install code --classic)

# 1. get the project and open it
cd ~/zeroshot_specialist          # wherever you unzipped it
code .

# 2. virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# 3a. DEMO only (no GPU, no torch, ~1 minute)
pip install numpy pandas scipy matplotlib pyyaml pillow pytest tqdm

# 3b. REAL runs: also install PyTorch for your hardware, then the rest
#     NVIDIA GPU (CUDA 12.1):  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
#     CPU only:                pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**In VS Code:** install the recommended extensions when prompted (Python, Pylance, Markdown Mermaid, YAML);
press `Ctrl+Shift+P` -> *Python: Select Interpreter* -> choose `.venv`. Then:
* **Terminal -> Run Task...** -> *Demo: run whole pipeline (synthetic)*
* or **Run and Debug (Ctrl+Shift+D)** -> pick e.g. `04 Primary experiment [DEMO]` and press F5 (breakpoints work)
* **Testing** sidebar -> run the pytest tests
* open `README.md` and press `Ctrl+Shift+V` to see the Mermaid diagrams

## 3. Run it - the launcher asks for your datasets

```bash
source .venv/bin/activate
python run.py --demo        # 1 minute, synthetic data: proves your setup works
python run.py               # REAL run: asks where each dataset is, checks it, runs every gate, opens the dashboard
```
`python run.py` (or `bash run_all.sh`) walks you through three steps:
1. **Datasets** - it asks for the folder of HAM10000, CheXpert, LC25000 and (optionally) ImageNet. Each folder is read with the project's own loaders and you see image counts / class counts straight away; a wrong folder is rejected and asked again. Your answers are remembered (`.zsc_last_paths.json`), so next time Enter re-uses them.
2. **Settings** - batch size and data-loader workers (device is auto-detected).
3. **Run** - Gate 0 -> embed -> Gate 1 -> Gate 2 -> grid -> Gate 3 -> controls -> figures -> Gate 4, then it prints the headline numbers and opens `results/dashboard.html`.

Nothing is *trained*: both models are pretrained and **frozen** - that is what "zero-shot" means. The slow step is embedding every image once; everything after that is matrix maths on the cache.
Non-interactive: `python run.py --ham10000 ~/d/ham --chexpert ~/d/cx --lc25000 ~/d/lc --skip-imagenet --yes`. See `python run.py --help`.
Outputs go to `results_demo/` (tables `*.csv`, `figures/`, `gates/gate*.md`, `REPORT.md`, `dashboard.html`).
Every demo figure is stamped **SYNTHETIC DEMO DATA** (yellow label) and the dashboard shows a yellow demo banner. Those numbers are generated, not findings.

## 4. Real run

### 4.1 Put the data here
```
data/
  ham10000/    HAM10000_metadata.csv  + the image folders (part_1, part_2 ...)           # Harvard Dataverse / Kaggle "kmader/skin-cancer-mnist-ham10000"
  chexpert/    valid.csv, groundtruth.csv (500-study test labels) + the image folders     # Stanford AIMI (accept terms); test labels: github.com/rajpurkarlab/cheXpert-test-set-labels
                                                                                          # https://www.kaggle.com/datasets/ashery/chexpert used for the report.
  lc25000/     ...lung_image_sets/{lung_n,lung_aca,lung_scc}, colon_image_sets/{colon_n,colon_aca}   # Kaggle "andrewmvd/lung-and-colon-cancer-histopathological-images"
  imagenet/val/<wnid>/*.JPEG                                                               # image-net.org (registration) https://huggingface.co/datasets/mlx-vision/imagenet-1k/tree/main
```
Paths/filenames are configurable in `config.yaml`. CheXpert images are resolved flexibly (leading path components are stripped until the file is found).
If your ImageNet copy is huge/slow set `datasets.imagenet.n_images: 10000` (Gate 1 tolerance is then slightly looser statistically).

### 4.2 Fill in the two "verify" values in `config.yaml`
* `gates.imagenet.expected_acc` - CLIP ViT-B/16 ImageNet zero-shot (default 0.683; check the CLIP paper / open_clip results table).
* `gates.biomedclip_lc25000.published` - the lung (3-way) and colon (2-way) accuracies from the BiomedCLIP paper. While they are `null`, Gate 2 shows **TODO** and prints your measured values.

### 4.3 Go, gate by gate (this is what `python run.py` does for you)
```bash
python scripts/00_verify_data.py --check-models    # Gate 0: builds metadata, regenerates class counts, loads weights
python scripts/01_embed.py --batch-size 128 --num-workers 8      # GPU recommended; resumable chunk checkpoints
python scripts/02_gate1.py                         # ImageNet reproduction, unit tests, Eq.3 brute force, controls
python scripts/03_gate2.py --no-freeze             # print DEV-split table; refine S3 in src/zsc/prompts.py; repeat
python scripts/03_gate2.py                         # freeze prompts, open test split, BiomedCLIP reproduction
python scripts/04_run_grid.py                      # Phase 3: 96 conditions + rank correlation + failure pairs
python scripts/05_gate3.py
python scripts/06_stratify_controls.py && python scripts/07_make_figures.py && python scripts/08_gate4_report.py
# or all of it:  bash run_all.sh      (ALLOW_TODO=1 bash run_all.sh  to continue past TODO items)
```
Rough compute: ~36k medical images + 50k ImageNet through two ViT-B/16 encoders: well under a day on one modest GPU (hours; on CPU use the ImageNet subset).

### 4.4 If something fails
| Symptom | Likely cause |
|---|---|
| Gate 1 ImageNet number off by > 1 point | preprocessing / checkpoint / template error - **stop and fix**, everything downstream depends on it |
| BiomedCLIP LC25000 mismatch | check split, image size, prompt wording *before* suspecting the code |
| Label-permutation control fails | leakage (file names, image statistics) **or** a model that is *anti*-informative on a binary task (swapping labels then helps) - inspect `results/gate1_label_permutation_dev.csv` |
| `hf-hub` download errors | `pip install huggingface_hub transformers timm`; behind a proxy set `HF_ENDPOINT`/`HTTPS_PROXY` |
| `FileNotFoundError ... HAM10000_metadata.csv` | data folder layout (section 4.1) |
| `REFUSING TO OPEN THE TEST SPLIT` | run Gate 2 first (this is intentional) |

## 5. What every output means
| File (in `results/`) | Content |
|---|---|
| `grid_96.csv`, `grid_full.csv` | 4 styles x 3 specialties x 2 models x 4 prevalences (+ natural, + floor): Se, Sp, acc, balanced acc, worst-class recall, H-, H+, pi*, bootstrap CIs, ranks |
| `rank_corr_pooled.csv`, `rank_corr_stratified.csv` | **O1/O4** Spearman rho per prevalence, overall and by specialty / model / prompt style |
| `preregistered_verdict.json` | the pre-registered criterion (rho < 0.5 at prevalence <= 10 %) |
| `multiclass_metrics.csv`, `per_class.csv`, `chexpert_findings.csv` | 7-/5-way accuracy, balanced accuracy, macro-F1, per-class recall, ECE |
| `label_permutation.csv`, `control_blank.csv`, `control_out_of_specialty.csv` | negative controls, **O6** |
| `routing_*.csv` | **O7** specialty routing and its carry-over to diagnosis |
| `failures/` | image pairs for every claimed failure (Fig. 4 evidence) |
| `gates/gate0-4.md` | the pass/fail records to hand in at checkpoints |
| `REPORT.md`, `dashboard.html` | auto-generated summary |

Figures: 1 design, **2 two rankings (primary)**, 3 accuracy vs prevalence + pi*, 4 failure pairs, 5 reliability/ECE, 6 stratified rho, and extras:
7 harms, 8 metric heatmap, 9 prompt sensitivity, 10 confusion matrices, 11 per-class recall, 12 pi* forest, 13 bootstrap of rho,
14 blank control, 15 out-of-specialty confidence, 16 routing, 17 work plan.

## 6. Things to do yourself (the code cannot)
1. Write/refine prompt **S3** in `src/zsc/prompts.py` using the **dev split only**; declare any LLM help in `docs/AI_DECLARATION.md` and set `STATUS: COMPLETE`.
2. Confirm the two *verify* numbers (4.2) and the class counts at Gate 0.
3. Read the results honestly: if rho stays high at every prevalence, the report must say accuracy is an adequate proxy (a legitimate negative result).
4. PMC-CLIP stretch arm: add a model entry plus a loader in `embed.load_model` only after Gate 2/3 pass.
5. For the CVPR-format report, take the PDFs from `results/figures/` (every figure is also saved as PDF) and the tables from `results/*.csv`.

## 7. Layout
```
run.py  config.yaml  run_all.sh  requirements.txt  .vscode/
src/zsc/   prompts  data  cache  embed  classify  metrics  prevalence  bootstrap  analysis  controls  gates  figures  report  synthetic
scripts/   00_verify_data ... 08_gate4_report
tests/     metric / prevalence / bootstrap unit tests + end-to-end smoke test
docs/      LIMITATIONS.md  AI_DECLARATION.md
```


## CheXpert note (read this if the launcher says "0 usable test studies")
The 500-study radiologist **test set images are not part of the public CheXpert download** (it is a hidden competition set; the Kaggle / Stanford `CheXpert-v1.0-small` folder has `train` + `valid` only). Only its labels (`groundtruth.csv`) are public.
With `chexpert.test_source: auto` (default in `config.yaml`) the pipeline detects this and instead splits the **200 radiologist-labelled validation studies** (`valid.csv`) by patient into dev (20 %) and test (80 %). Gate 0 records this as a TODO so the deviation is visible in the dashboard, and it must be stated in the report: the CheXpert test set is ~160 studies, not 500, so its confidence intervals are wider.
