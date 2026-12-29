#!/bin/bash
# After the generated pictures: 40 trainings of the small U-Net, two at once.
cd "$(dirname "$0")"; rm -f results/jobs_small.txt.done
until [ -f results/jobs_aux_final.txt.done ] && ! pgrep -f "toy_aux" > /dev/null; do sleep 5; done
for i in 0 1; do ../.venv/bin/python -W ignore ravir_small.py --jobs results/jobs_small.txt --part $i --parts 2 > results/jobs_small.txt_$i.out 2>&1 & done
wait; date > results/jobs_small.txt.done
