#!/bin/bash
# toy_aux_queue.sh jobs.txt : two processes at once
cd "$(dirname "$0")"; rm -f "$1.done"
for i in 0 1; do ../.venv/bin/python -W ignore toy_aux.py --jobs "$1" --part $i --parts 2 > "results/$(basename $1)_$i.out" 2>&1 & done
wait; date > "$1.done"
