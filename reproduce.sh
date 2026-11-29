#!/usr/bin/env bash
# Recompute every public-data number in the paper from the shipped readings (CPU, a few minutes).
set -euo pipefail
cd "$(dirname "$0")"
if command -v sha256sum >/dev/null; then echo "=== verifying input checksums"; sha256sum --quiet -c MANIFEST.sha256; fi
run() { echo; echo "=== $*"; python "$@"; }
run eda/k10_analyze.py
run eda/k12_analyze.py          # also writes logbook/eda_outputs/k12_features.csv
run eda/k07_analyze.py
run eda/econ_public_readings.py
run eda/cv_unified.py           # condition 1: one protocol for every method (fresh seeds primary)
run eda/seed_variance.py        # independent-seed reruns
run eda/resample_runs.py        # resampled deployed-size runs (conditional on the attempt pool)
run eda/build_params.py         # threshold compatibility check + calibration-vs-deployment differences
run eda/k13_analyze.py
run eda/k16_analyze.py
run eda/make_readme_figs.py
