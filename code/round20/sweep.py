"""Restartable one-job-per-GPU queue. No changes to another process's devices."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from round19.craft import SETTINGS
from round19.sweep import card_memory
from round20 import OUT
from round20.config import METHODS


def tasks() -> list[tuple]:
    order = ('UCI', 'Wikipedia', 'LastFM', 'Flights', 'Reddit', 'GoogleLocal',
             'review', 'YouTube', 'Flickr', 'Taobao', 'Yelp', 'WikiLink', 'coin', 'flight')
    assert set(order) == set(SETTINGS)
    return [(g, m, seed) for g in order for seed in range(5) for m in METHODS]


def done(job: tuple) -> bool:
    name, method, seed = job
    return (OUT / name / method / f"done_{seed}.json").exists()


def busy(pid: int) -> list[tuple]:
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().decode().strip('\0').split('\0')
        start = args.index("round20.experiment")+1
        return [(args[start], args[start+1], int(s)) for s in args[start+2:] if s.isdigit()]
    except (ValueError, IndexError, FileNotFoundError, ProcessLookupError):
        return []


def launch(cards: list[int], pending: dict[int, int]) -> None:
    logs = OUT / "logs"
    logs.mkdir(exist_ok=True)
    with (logs / "sweep.lock").open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        trials = tasks()
        workers, rejected = {}, {}
        last = -1
        while True:
            for card, (worker, job) in list(workers.items()):
                if worker.poll() is not None:
                    del workers[card]
                    if not done(job):
                        rejected.setdefault(job, set()).add(card)
                        print("incomplete", card, job, worker.returncode, flush=True)
            pending = {g: pid for g, pid in pending.items() if busy(pid)}
            occupied = {job for _, job in workers.values()}
            for pid in pending.values():
                occupied.update(busy(pid))
            remaining = [j for j in trials if not done(j)]
            if len(remaining) != last:
                print(time.strftime("%F %T"), "completed", len(trials)-len(remaining), "/",
                      len(trials), flush=True)
                last = len(remaining)
            if not remaining and not pending and not workers:
                return
            free = [card for card in cards if card not in workers and card not in pending]
            mem = card_memory() if free else {}
            paused = set((logs / "paused").read_text().split()) if (logs / "paused").exists() else set()
            for card in sorted(free, key=lambda g: -mem[g]):
                ready = [j for j in remaining if j not in occupied and
                         mem[card] >= (22000 if j[1] == 'dygformer' else 16000)
                         and j[1] not in paused and card not in rejected.get(j, set())]
                if not ready:
                    continue
                job = name, method, seed = ready[0]
                cmd = [sys.executable, "-u", "-m", "round20.experiment", name, method, str(seed)]
                log = logs / f"{name}_{method}_{seed}.log"
                with log.open("a") as stream:
                    worker = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                              env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(card)))
                occupied.add(job)
                workers[card] = worker, job
                print(time.strftime("%F %T"), "start", card, name, method, seed,
                      worker.pid, flush=True)
            if not workers and not pending and remaining and all(
                    set(cards) <= rejected.get(job, set()) for job in remaining):
                raise RuntimeError(f"Failed jobs: {remaining}")
            time.sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-pid", nargs="*", default=[])
    args = parser.parse_args()
    gpus = [int(x) for x in os.getenv("GPUS", "0").split()]
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("Specify unique cards")
    launch(gpus, dict(tuple(map(int, pair.split(":"))) for pair in args.wait_pid))
