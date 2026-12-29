#!/bin/bash
# the third seed of both networks, after unet_queue.sh
cd "$(dirname "$0")"
until [ -f results/unet/queue.done ]; do sleep 2; done
for kind in conv_unet morph_unet; do ../.venv/bin/python -W ignore unet_cv.py $kind 2 > results/unet/${kind}_2.out 2>&1; done
date > results/unet/queue2.done
