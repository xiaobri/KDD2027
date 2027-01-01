"""Schedule independent graph/seed trials on available CUDA cards and resume them."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from round19 import OUT
from round19.craft import SETTINGS

METHODS = ("craft", "craft_r", "dygformer")


def card_memory() -> dict[int, int]:
    values = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        text=True)
    return {int(row[0]): int(row[1]) for row in (line.split(",") for line in values.splitlines())}


def budget(name: str, method: str) -> int:
    # Minimum *free* MiB. Each process additionally limits its own allocator.
    if method == "dygformer":
        return 6400 if name == "flight" else 5200
    return {"WikiLink": 8100, "Taobao": 7000, "flight": 6800, "coin": 6700}.get(name, 5400)


def trials() -> list[tuple[str, str, int]]:
    work = []
    for name in SETTINGS:
        inputs = json.loads((OUT / name / "inputs/index.json").read_text())
        n = inputs["panels"]["original"]["lists"]
        for method in METHODS:
            size = n * (3.5 if method == "dygformer" else 1.)
            if method != "dygformer":
                size += (inputs["dst_max"] - inputs["dst_min"]) * 2
            for seed in range(5):
                work.append((size, (name, method, seed)))
    return [job for _, job in sorted(work, key=lambda pair: -pair[0])]


def done(job: tuple[str, str, int]) -> bool:
    name, method, seed = job
    return (OUT / name / method / f"done_{seed}.json").is_file()


def launch(cards: list[int], active: dict[int, int]) -> None:
    logs = OUT / "logs"
    logs.mkdir(exist_ok=True)
    lock = (logs / "sweep.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    tasks = trials()
    workers = {}
    rejected = {}
    last = -1
    while True:
        for card, (worker, jobs) in list(workers.items()):
            if worker.poll() is not None:
                del workers[card]
                for job in jobs:
                    if not done(job):
                        rejected.setdefault(job, set()).add(card)
                        print("incomplete", card, job, worker.returncode, flush=True)
        active = {g: pid for g, pid in active.items() if Path(f"/proc/{pid}").exists()}
        occupied = {job for _, jobs in workers.values() for job in jobs}
        remaining = [j for j in tasks if not done(j)]
        if len(remaining) != last:
            print(time.strftime("%F %T"), "completed", len(tasks)-len(remaining), "/", len(tasks),
                  flush=True)
            last = len(remaining)
        if not remaining and not active and not workers:
            return
        free = [card for card in cards if card not in workers and card not in active]
        mem = card_memory() if free else {}
        for card in sorted(free, key=lambda g: -mem[g]):
            ready = [j for j in remaining if j not in occupied and
                     mem[card] >= budget(*j[:2]) and card not in rejected.get(j, set())]
            if not ready:
                continue
            name, method, seed = ready[0]
            # Bundle small cases to amortize imports, graph loading and JIT compilation.
            total = json.loads((OUT/name/"inputs/index.json").read_text())["panels"]["original"]["lists"]
            limit = 5 if total < 300000 else 1
            jobs = [j for j in ready if j[:2] == (name, method)][:limit]
            seeds = [str(j[2]) for j in jobs]
            batch = 256 if method == "dygformer" else 384
            cmd = [sys.executable, "-u", "-m", "round19.experiment", name, method, *seeds,
                   "--batch", str(batch)]
            log = logs / f"{name}_{method}_{seed}.log"
            with log.open("a") as stream:
                worker = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(card)))
            occupied.update(jobs)
            workers[card] = worker, jobs
            print(time.strftime("%F %T"), "start", card, name, method, seeds, worker.pid, flush=True)
        if not workers and not active and remaining and all(
                set(cards) <= rejected.get(job, set()) for job in remaining):
            raise RuntimeError(f"Failed jobs: {remaining}")
        time.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-pid", nargs="*", default=[], help="Wait for existing GPU:PID jobs")
    args = parser.parse_args()
    gpus = [int(x) for x in os.getenv("GPUS", "0").split()]
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("Specify unique cards")
    launch(gpus, dict(tuple(map(int, pair.split(":"))) for pair in args.wait_pid))
