#!/bin/bash
# second round of the task with spreading of the class: 40 trainings with the repaired spreading
cd /home/michael/RAVIR/morph_inception
for n in 16 2048; do for s in 0 1 2 3 4; do for v in geo_marker unet_marker geo_limited conv_marker; do echo $v $n $s; done; done; done |
  xargs -P 4 -L 1 sh -c '../.venv/bin/python spreading.py $0 --pictures $1 --seed $2 > ../research/night/data/spreading/$0_$1_$2.txt 2>&1'
echo finished > ../research/night/data/spreading/finished2
