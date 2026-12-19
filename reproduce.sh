#!/usr/bin/env bash
# Recompute every public-data number in the paper from the shipped readings (CPU, a few minutes).
set -euo pipefail
cd "$(dirname "$0")"
command -v sha256sum >/dev/null || { echo "sha256sum is required to verify MANIFEST.sha256" >&2; exit 1; }
echo "=== verifying input checksums"; sha256sum --quiet -c MANIFEST.sha256
run() { echo; echo "=== $*"; python "$@"; }
run eda/k10_analyze.py
run eda/k12_analyze.py          # also writes logbook/eda_outputs/k12_features.csv
run eda/k07_analyze.py
run eda/econ_public_readings.py
run eda/cv_unified.py           # condition 1: one protocol for every method (fresh seeds primary)
run eda/balanced_accuracy.py    # balanced accuracy of the seven rules, frozen and refit thresholds
run eda/seed_variance.py        # independent-seed reruns
run eda/resample_runs.py        # resampled deployed-size runs (conditional on the attempt pool)
run eda/build_params.py         # threshold compatibility check + calibration-vs-deployment differences
run eda/k13_analyze.py
run eda/k16_analyze.py
run eda/make_readme_figs.py
run report/scripts/make_figs.py   # paper figures (Fig. 2, Fig. 3) into report/figs/
