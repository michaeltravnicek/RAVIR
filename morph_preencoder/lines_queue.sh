#!/bin/bash
# Six trainings of the networks with lines, strictly one at a time (memory of the GPU).
cd "$(dirname "$0")"
mkdir -p results/lines
for seed in 42 1 2; do for kind in morph_unet conv_unet; do
  ../.venv/bin/python -W ignore lines_cv.py $kind $seed > results/lines/${kind}_$seed.out 2>&1 || echo "$kind $seed failed" >> results/lines/failed
done; done
date > results/lines/queue.done
