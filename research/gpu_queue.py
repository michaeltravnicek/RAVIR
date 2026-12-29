# Description:
# Queue of trainings for one GPU. Every line of queue.txt is "needed GB | name | command"; a job starts as soon as enough
# memory is free and at most MAX_JOBS run. Output of a job: logs/<name>.log, finished jobs: done.txt.
# Usage: python gpu_queue.py <folder with queue.txt>     (new lines can be added while it runs, the line "STOP" ends it)
import subprocess
import sys
import time
from pathlib import Path

MAX_JOBS, RESERVE_GB, SETTLE_S = 3, 0.35, 45  # a new job needs some time until it occupies its memory


def free_gb() -> float:
    query = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    return float(subprocess.run(query, capture_output=True, text=True).stdout.split()[0]) / 1024


folder = Path(sys.argv[1])
(folder / "logs").mkdir(exist_ok=True)
position, running, last_start = 0, {}, 0.0
while True:
    for name in [name for name, process in running.items() if process.poll() is not None]:
        with open(folder / "done.txt", "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {name} exit {running.pop(name).returncode}\n")
    lines = [line for line in (folder / "queue.txt").read_text().splitlines() if line.strip()]
    if position < len(lines) and len(running) < MAX_JOBS and time.time() - last_start > SETTLE_S:
        if lines[position].strip() == "STOP":
            if not running:
                break
        else:
            need, name, command = (part.strip() for part in lines[position].split("|", 2))
            if free_gb() > float(need) + RESERVE_GB:
                log = open(folder / "logs" / f"{name}.log", "w")
                running[name] = subprocess.Popen(command, shell=True, stdout=log, stderr=subprocess.STDOUT,
                                                 cwd=Path(__file__).resolve().parent.parent)
                position, last_start = position + 1, time.time()
    time.sleep(2)
