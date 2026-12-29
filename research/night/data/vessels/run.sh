#!/bin/bash
# 50 trainings of the vessel task, started after the comparison of large blocks
cd /home/michael/RAVIR/morph_inception
until [ -f ../research/night/data/blocks/finished ]; do sleep 5; done
for s in 0 1 2 3 4; do for n in 16 2048; do for v in choice gated lines copies plain; do echo $v $n $s; done; done; done |
  xargs -P 3 -L 1 sh -c '../.venv/bin/python vessels.py $0 --pictures $1 --seed $2 > ../research/night/data/vessels/$0_$1_$2.txt 2>&1'
echo finished > ../research/night/data/vessels/finished
