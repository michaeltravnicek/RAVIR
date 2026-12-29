#!/bin/bash
# Continues the trainings of the small U-Net where they stopped; finished ones are skipped. Can be started from any folder, survives closing the terminal:
#   nohup ~/RAVIR/morph_preencoder/night.sh > /dev/null 2>&1 &
cd "$(dirname "$0")"
exec 9> results/night.lock; flock -n 9 || { echo "already running"; exit 1; }
for jobs in jobs_small_conv jobs_small; do
  for i in 0 1; do ../.venv/bin/python -W ignore ravir_small.py --jobs results/$jobs.txt --part $i --parts 2 > results/${jobs}.txt_$i.out 2>&1 9>&- & done
  wait; date > results/$jobs.txt.done
done
