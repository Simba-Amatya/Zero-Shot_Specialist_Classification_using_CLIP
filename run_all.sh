#!/usr/bin/env bash
# Interactive full run: asks for your dataset folders, then runs every gate and writes results/dashboard.html
#   ./run_all.sh --demo     synthetic data, no GPU/datasets/torch needed (tests the whole pipeline in ~1 min)
#   ./run_all.sh            asks where HAM10000 / CheXpert / LC25000 (/ ImageNet) are, then runs on them
# Extra flags are passed to run.py (see: python run.py --help). Stops at the first failing gate.
set -euo pipefail
cd "$(dirname "$0")"
exec "${PYTHON:-python}" run.py "$@"
