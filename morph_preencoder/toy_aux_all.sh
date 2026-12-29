#!/bin/bash
cd "$(dirname "$0")"
./toy_aux_queue.sh results/jobs_aux_tune.txt && ../.venv/bin/python toy_aux_choose.py > results/aux_choice.txt 2>&1 && ./toy_aux_queue.sh results/jobs_aux_final.txt
