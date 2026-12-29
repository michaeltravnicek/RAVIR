#!/bin/bash
# queue.sh jobs.txt parts: runs the jobs in `parts` processes and writes jobs.txt.done at the end
cd "$(dirname "$0")"; rm -f "$1.done"
for i in $(seq 0 $(($2-1))); do ../.venv/bin/python -W ignore twice.py --jobs "$1" --part $i --parts $2 > "results/$(basename $1)_$i.out" 2>&1 & done
wait; date > "$1.done"
