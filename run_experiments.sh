#!/usr/bin/env bash
# The four experiments of report.ipynb one after another, then the pictures and the report.
# Finished experiments are skipped, so it can be started again. It needs a GPU with 8 GB of memory.
# Usage: ./run_experiments.sh
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-.venv/bin/python}"
DATA="RAVIR Dataset/train_cv"

run() {  # run <experiment> [settings of cv.py]
    local out="cv_runs/$1"
    shift
    if grep -qs '"summary"' "$out/cv_results.json"; then
        echo "$out is finished, skipped"
    else
        "$PYTHON" cv.py "$DATA" --out "$out" "$@"
    fi
}

run 1_baseline --set augment=false dice_weight=0 cldice_weight=0
run 2_augment --set dice_weight=0 cldice_weight=0
run 3_augment_loss
run 4_channels --set channels=clahe_tophat channel_dropout=0.3

"$PYTHON" report_figures.py
"$PYTHON" -m nbconvert --to notebook --execute --inplace report.ipynb
