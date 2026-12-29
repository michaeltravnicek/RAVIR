#!/bin/bash
# After small_queue.sh: the missing control, the convolutional pre-encoder without the auxiliary output.
cd "$(dirname "$0")"; rm -f results/jobs_small_conv.txt.done
until [ -f results/jobs_small.txt.done ] && ! pgrep -f "ravir_small.py" > /dev/null; do sleep 5; done
for i in 0 1; do ../.venv/bin/python -W ignore ravir_small.py --jobs results/jobs_small_conv.txt --part $i --parts 2 > results/jobs_small_conv.txt_$i.out 2>&1 & done
wait; date > results/jobs_small_conv.txt.done
