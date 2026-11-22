#!/usr/bin/env bash
# Recompute every public reading, the calibration, the unified CV table and the README figures (CPU, a few minutes).
set -euo pipefail
cd "$(dirname "$0")"
run() { echo; echo "=== $*"; python "$@"; }
run eda/k10_analyze.py
run eda/k12_analyze.py          # also writes logbook/eda_outputs/k12_features.csv
run eda/k07_analyze.py
run eda/econ_public_readings.py
run eda/build_params.py
run eda/cv_unified.py
run eda/k13_analyze.py
run eda/k16_analyze.py
if [ -f eda/seed_variance.py ]; then run eda/seed_variance.py; fi
run eda/make_readme_figs.py
