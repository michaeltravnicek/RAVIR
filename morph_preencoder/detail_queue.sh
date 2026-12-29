#!/bin/bash
# The shortcut in the full resolution and the enlarged input, one seed each, the same setting as crop_queue.sh. Finished trainings are skipped.
cd "$(dirname "$0")"
exec 9> results/night.lock; flock -n 9 || { echo "already running"; exit 1; }
for i in 0 1; do ../.venv/bin/python -W ignore ravir_small.py --crop --all --folder ravir_small_test --jobs results/jobs_small_detail.txt --part $i --parts 2 > results/jobs_small_detail.txt_$i.out 2>&1 9>&- & done
wait; date > results/jobs_small_detail.txt.done
