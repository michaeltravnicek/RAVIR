#!/bin/bash
# the second experiment for one number of pictures: first trainings and choices, tuning, final runs
cd "$(dirname "$0")"; P="../.venv/bin/python -W ignore"
until [ -f results/all_twice_16.done ]; do sleep 2; done
$P jobs_twice.py stage1 $1 && ./queue_twice.sh results/jobs_stage1.txt 2
$P jobs_twice.py tune3 $1 && ./queue_twice.sh results/jobs_tune3.txt 2
$P jobs_twice.py final3 $1 && ./queue_twice.sh results/jobs_final3.txt 2
date > results/all_twice_$1.done
