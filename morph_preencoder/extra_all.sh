#!/bin/bash
# after RAVIR and the second experiment: the deeper blocks without the pasted objects, the choice with 2048 pictures
cd "$(dirname "$0")"
until [ -f results/all_twice_2048.done ]; do sleep 2; done
./queue_deep.sh results/jobs_final4b.txt 2
date > results/extra_all.done
