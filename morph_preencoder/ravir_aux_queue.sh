#!/bin/bash
# After the lines: six trainings with the auxiliary output, one at a time. $1 = learning rate of the blocks.
cd "$(dirname "$0")"
until [ -f results/lines/queue.done ] && ! pgrep -f "python.*(lines_cv|lines_after).py" > /dev/null; do sleep 5; done
for seed in 42 1 2; do for kind in morph4 conv4; do
  save=$([ $seed = 42 ] && echo --save)
  ../.venv/bin/python -W ignore ravir_aux.py --variant $kind+aux --seed $seed --block-lr $1 --folder ravir_aux $save > results/ravir_aux/${kind}_$seed.out 2>&1 || echo "$kind $seed failed" >> results/ravir_aux/failed
done; done
date > results/ravir_aux/queue.done
