#!/bin/bash
# RAVIR, one split, one training at a time
cd "$(dirname "$0")"
until [ -f results/jobs_final4.txt.done ]; do sleep 2; done
for seed in 42 1 2; do for v in none0 morph4 conv4; do ../.venv/bin/python -W ignore ravir_deep.py --variant $v --seed $seed >> results/ravir_deep.out 2>&1; done; done
date > results/ravir_deep.done
