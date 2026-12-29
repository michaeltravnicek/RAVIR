#!/bin/bash
# 50 trainings of the task with spreading of the class
cd /home/michael/RAVIR/morph_inception
for s in 0 1 2 3 4; do for n in 2048 16; do for v in geo_morph geo_conv local unet unet_large; do echo $v $n $s; done; done; done |
  xargs -P 3 -L 1 sh -c '../.venv/bin/python spreading.py $0 --pictures $1 --seed $2 > ../research/night/data/spreading/$0_$1_$2.txt 2>&1'
echo finished > ../research/night/data/spreading/finished
