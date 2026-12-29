#!/bin/bash
# first the deeper blocks without the pasted objects, then the rest of the second experiment with 2048 pictures
cd "$(dirname "$0")"; P="../.venv/bin/python -W ignore"
while pgrep -f jobs_stage1_missing > /dev/null; do sleep 2; done
./queue_deep.sh results/jobs_final4b.txt 2
$P jobs_twice.py tune3 2048 && ./queue_twice.sh results/jobs_tune3.txt 2
N=$(ls results/tune3/*_2048_*.json | wc -l); S=$(ls results/stage1/2048_*.json | wc -l); echo "tuning $N of 48, first trainings $S of 12"
[ "$N" = 48 ] && [ "$S" = 12 ] && $P jobs_twice.py final3 2048 && ./queue_twice.sh results/jobs_final3.txt 2
date > results/last_all.done
