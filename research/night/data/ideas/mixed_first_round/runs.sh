seq 0 4 | xargs -P 5 -I{} sh -c '../.venv/bin/python train.py mixed --se normalized --seed {} --out /tmp/claude-1000/s/907821225147/scratchpad/mi/mixed/var > /tmp/claude-1000/s/907821225147/scratchpad/mi/mixed/normalized_{}.txt 2>&1'
seq 0 4 | xargs -P 5 -I{} sh -c '../.venv/bin/python train.py mixed --se softmax --seed {} --out /tmp/claude-1000/s/907821225147/scratchpad/mi/mixed/var > /tmp/claude-1000/s/907821225147/scratchpad/mi/mixed/softmax_{}.txt 2>&1'
echo done > /tmp/claude-1000/s/907821225147/scratchpad/mi/mixed/var_done
