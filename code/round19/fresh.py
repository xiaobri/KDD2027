"""Exploratory WikiLink CRAFT sensitivity. Never replace a primary trial."""
import argparse
import json

import numpy as np
import torch

from round16.effects import blocks, write_csv
from round16.protocol import digest, load
from round17.panels import train_ids
from round19 import OUT, PREVIOUS
from round19.data import Data, EPOCHS, file_hash, schedule
from round19.experiment import Job, atomic, init
from round19.prepare import lookup, verify
from round19.report import MODES, SEEDS, paired_draws

NAME = "WikiLink"
ROOT = OUT / "diagnostic" / NAME
FIXED = OUT / NAME / "craft"


def prepare() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    data = Data(NAME, "cpu")
    cfg = data.info["split"]
    n, cut, stop = cfg["train_rows"], cfg["cut"], cfg["fit_end"]
    events = load(NAME)[0]
    uv = np.ascontiguousarray(events[:, :2], dtype=np.int32)
    time = np.ascontiguousarray(events[:, 2], dtype=np.int64)
    index = uv, time, data.offset.numpy(), data.neighbor.numpy(), data.when.numpy()
    rng = np.random.default_rng(1207)
    choices = [schedule(s, n, 101)[0].numpy() for s in SEEDS]
    targets, hashes = [], {}
    for e in range(EPOCHS):
        rows = np.sort(rng.choice(stop-cut, n, replace=False)).astype(np.int64) + cut
        if e == 0:
            if digest(rows) != cfg["train_rows_sha256"]:
                raise ValueError("First training rows changed")
            ids = np.load(PREVIOUS / NAME / "train_ids.npy", "r")
        else:
            ids = train_ids(events[:stop], cut, rows, 100)
        pick = np.column_stack([np.zeros(n, np.int64)] + [c[:, e] for c in choices])
        candidates = np.take_along_axis(ids, pick, axis=1)
        end = lookup(index, rows, candidates)
        verify(index, rows, candidates, end)
        targets.append(ids[:, 0].copy())
        path = ROOT / f"epoch_{e}.npz"
        np.savez(path, rows=rows, src=uv[rows, 0], t=time[rows], ids=candidates, end=end)
        hashes[path.name] = file_hash(path)
        print(e+1, "epochs", len(np.unique(targets)), "targets", flush=True)
    atomic(ROOT / "meta.json", dict(epochs=EPOCHS, cut=cut, fit_end=stop, hashes=hashes,
                                   seed=1207, targets=len(np.unique(targets))))


class Fresh(Data):
    def training(self, seed: int) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        hashes = json.loads((ROOT / "meta.json").read_text())["hashes"]
        n = self.info["split"]["train_rows"]
        _, order = schedule(seed, n, 101)
        items = []
        for e in range(EPOCHS):
            path = ROOT / f"epoch_{e}.npz"
            if file_hash(path) != hashes[path.name]:
                raise ValueError("Diagnostic input changed")
            with np.load(path) as x:
                ids = x["ids"][:, [0] + [seed+1]*EPOCHS].copy()
                end = x["end"][:, [0, 1] + [seed+2]*EPOCHS].copy()
                items.append((x["src"], x["t"], ids, end))
        columns = tuple(torch.from_numpy(np.concatenate(col)).to(self.device) for col in zip(*items))
        return columns, (order + n * torch.arange(EPOCHS)[:, None]).to(self.device)


def run(seed: int) -> None:
    if (ROOT / f"done_{seed}.json").exists():
        return
    init()
    with torch.cuda.stream(torch.cuda.Stream()):
        data = Fresh(NAME)
        task = Job(data, "craft", seed, 384, False)
        task.root = ROOT
        task.done = ROOT / f"done_{seed}.json"
        task.checkpoint = ROOT / f"best_{seed}.pt"
        task.meta["resampled_rows_sha256"] = file_hash(ROOT / "meta.json")
        task.run()


def export() -> None:
    events, rows, _, mult = load(NAME)
    dates = blocks(NAME, events[rows, 2])
    pos = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1])+1]
    counts = np.add.reduceat(mult.astype(np.int64), pos)
    details = []
    for panel in MODES:
        mass = np.empty((len(pos), 1, 2, 5))
        for s in SEEDS:
            info = [json.loads((folder / f"done_{s}.json").read_text()) for folder in (FIXED, ROOT)]
            values = []
            for i, folder in enumerate((FIXED, ROOT)):
                record = info[i]
                path = folder / f"{panel}_rank2_{s}.npy"
                if (record["panels"][panel]["rank2_sha256"] != file_hash(path)
                        or record["checkpoint_sha256"] != file_hash(folder / f"best_{s}.pt")
                        or record["seed"] != s or record["method"] != "craft"
                        or len(record["metrics"]) != EPOCHS or any(
                            m["steps"] != 256 for m in record["metrics"])):
                    raise ValueError("Invalid diagnostic")
                r = np.load(path, "r")
                if len(r) != len(mult) or r.min() < 2 or r.max() > 202:
                    raise ValueError("Invalid rank")
                mass[:, 0, i, s] = np.add.reduceat(mult * (2./r), pos)
                with np.load(ROOT / "epoch_0.npz") as first:
                    unique = len(np.unique(first["ids"][:, 0]))
                if i:
                    labels = []
                    for e in range(record["best_epoch"]):
                        with np.load(ROOT / f"epoch_{e}.npz") as d:
                            labels.append(d["ids"][:, 0])
                    unique = len(np.unique(labels))
                values.append(dict(epoch=record["best_epoch"], cal=record["best_cal"],
                                   targets=unique, mrr=mass[:, 0, i, s].sum()/counts.sum()))
            a, b = info
            if (b["resampled_rows_sha256"] != file_hash(ROOT / "meta.json")
                    or a["panels"][panel]["candidates_sha256"] != b["panels"][panel]["candidates_sha256"]
                    or any(a[k] != b[k] for k in ("config", "index_sha256", "lr", "batch", "parameters"))):
                raise ValueError("Changed scoring protocol")
            details.append(dict(graph=NAME, panel=panel, seed=s,
                                **{f"{key}_{k}": v for key, row in zip(("fixed", "fresh"), values)
                                   for k, v in row.items()}, delta=values[1]["mrr"]-values[0]["mrr"],
                                low="", high=""))
        lo, hi = np.quantile(paired_draws(NAME, mass, counts, ((1, 0),)), [.025, .975])
        avg = {k: np.mean([r[k] for r in details[-5:]]) for k in details[-1]
               if k not in ("graph", "panel", "seed", "low", "high")}
        details.append(dict(graph=NAME, panel=panel, seed="mean", **avg, low=lo, high=hi))
    write_csv(OUT / "wikilink_fresh.csv", details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "export"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "export":
        export()
    elif args.seed is not None:
        run(args.seed)
    else:
        parser.error("run requires --seed")
