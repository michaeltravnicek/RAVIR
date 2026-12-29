#!/bin/bash
# the comparison with convolutions, one training at a time (5.4 GB each)
cd "$(dirname "$0")"
while pgrep -f "unet_cv.py morph_unet 1" > /dev/null; do sleep 2; done
for seed in 42 1; do ../.venv/bin/python -W ignore unet_cv.py conv_unet $seed > results/unet/conv_unet_$seed.out 2>&1; done
date > results/unet/queue.done
