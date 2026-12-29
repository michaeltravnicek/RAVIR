#!/bin/bash
# waits for the running tuning, then the final runs, the interpretation and the two improvements
cd "$(dirname "$0")"; P="../.venv/bin/python -W ignore"
until [ -f results/jobs_tune_blocks.txt.done ]; do sleep 2; done
$P jobs.py final && ./queue.sh results/jobs_final.txt 2
$P jobs.py tune2 && ./queue.sh results/jobs_tune2.txt 2
$P jobs.py final2 && ./queue.sh results/jobs_final2.txt 2
date > results/all.done
