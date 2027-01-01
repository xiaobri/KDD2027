"""Replay 64 evenly spaced lists per Round 20 test panel on CPU in FP32."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
import torch

from round16.effects import write_csv
from round16.ppr import label
from round16.protocol import digest, load
from round16.rank import MODES, SEEDS
from round19.audit import model_for, verified_inputs
from round19.craft import SETTINGS
from round19.data import Data, file_hash
from round20 import OUT
from round20.config import METHODS, settings
from round20.data import Batch, take
from round20.dygformer import DyGFormer
from round20.pairs import score, widths

COUNT = 64


class ReplayData(Data):
    """Share each verified, memory-mapped panel across seeds and padding checks."""

    def __init__(self, name: str):
        super().__init__(name, 'cpu')
        self.panels = {}

    def panel(self, name: str) -> Batch:
        if name not in self.panels:
            self.panels[name] = super().panel(name)
        return self.panels[name]


def plans(hist: Data, panel: Batch, selected: np.ndarray, cfg: dict) -> dict[tuple, list[int]]:
    """Recover each sampled list's widths from its entire original logical batch."""
    batch = cfg["batch"]
    by_batch, by_width = {}, defaultdict(list)
    for i, row in enumerate(selected):
        start = int(row) // batch * batch
        if start not in by_batch:
            whole = take(panel, start, start + batch)
            plan, = widths(hist, whole, cfg, joint=True).tolist()
            if plan[:2] != plan[2:]:
                raise ValueError("Test positives and negatives need a common padding policy")
            by_batch[start] = tuple(plan[:2])
        by_width[by_batch[start]].append(i)
    return by_width


def predict(net: torch.nn.Module, data: Data, inputs: Batch, groups: dict | None) -> np.ndarray:
    """Score only the selected lists, bounding CPU memory for long sequences."""
    if groups is None:
        return np.vstack([net(*data.craft(*take(inputs, i, i + 8), net.length)).numpy()
                          for i in range(0, len(inputs[0]), 8)])
    logits = np.full(inputs[2].shape, np.nan, np.float32)
    for shape, indices in groups.items():
        chunk = max(1, min(8, 65536 // (max(shape) * logits.shape[1])))
        for i in range(0, len(indices), chunk):
            ix = indices[i:i + chunk]
            part = tuple(x[ix] for x in inputs)
            logits[ix] = score(net, data, part, shape).numpy()
    return logits


def compare(logits: np.ndarray, ref: np.ndarray) -> dict:
    if (logits.ndim != 2 or not np.isfinite(logits).all() or ref.shape != (len(logits),)
            or not len(ref) or ref.min() < 2 or ref.max() > 2 * logits.shape[1]):
        raise ValueError("Invalid CPU logits or stored doubled ranks")
    ranks = 2 * rankdata(-logits, method="average", axis=1)[:, 0]
    diff = 2. / ref - 2. / ranks
    return dict(lists=len(ref), positions=len(ref) * (logits.shape[1] + 1),
                mismatched=int(np.count_nonzero(ref != ranks)),
                max_rank_diff=np.abs(ref - ranks).max() / 2,
                gpu_mrr=(2. / ref).mean(), cpu_mrr=(2. / ranks).mean(),
                mean_delta=diff.mean(), mean_abs_delta=np.abs(diff).mean())


def checkpoint(name: str, method: str, seed: int, data: Data, folder: Path,
               record: dict) -> torch.nn.Module:
    path = folder / f"best_{seed}.pt"
    meta = record["meta"]
    cfg = settings(name, method)
    indices = (data.root, OUT / name / "inputs", OUT / name / ("val_" + cfg["validation"]))
    if (meta["smoke"] or (meta["name"], meta["method"], meta["seed"]) != (name, method, seed)
            or meta["cfg"] != cfg or record["checkpoint_sha256"] != file_hash(path)
            or meta["digests"] != [file_hash(p / "index.json") for p in indices]):
        raise ValueError(f"Unexpected replay metadata at {path}")
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if saved["meta"] != meta or saved["best"] != record["chosen"]:
        raise ValueError(f"Checkpoint/record mismatch at {path}")
    if method != "dygformer":
        return model_for(name, method, saved["state"], data.vocab)
    model = DyGFormer(name)
    model.load_state_dict(saved["state"], strict=True, assign=True)
    return model.eval()


@torch.inference_mode()
def check(name: str, jobs: list[tuple[str, int]]) -> list[dict]:
    data = ReplayData(name)
    events, rows, _, _ = load(name)
    if len(rows) < COUNT or digest(events) != data.info["history_sha256"]:
        raise ValueError(f"Unexpected history or incomplete panel for {name}")
    selected = np.linspace(0, len(rows) - 1, COUNT, dtype=int)
    row_hash = digest(rows)
    inputs, groups = {}, {}
    for mode in MODES:
        panel = data.info["panels"][mode]
        if panel["lists"] != len(rows) or panel["rows_sha256"] != row_hash:
            raise ValueError(f"Unexpected query lists for {name}/{mode}")
        inputs[mode] = verified_inputs(data, mode, events, rows, COUNT)
        if any(m == "dygformer" for m, _ in jobs):
            groups[mode] = plans(data, data.panel(mode), selected, settings(name, "dygformer"))
    result = []
    for method, seed in jobs:
        folder = OUT / name / method
        record = json.loads((folder / f"done_{seed}.json").read_text())
        net = checkpoint(name, method, seed, data, folder, record)
        for mode in MODES:
            path = folder / f"{mode}_rank2_{seed}.npy"
            panel = record["panels"][mode]
            ranks = np.load(path, "r")
            if (ranks.shape != rows.shape or ranks.dtype != np.uint8 or panel["ranked"] != len(rows)
                    or panel["rank2_sha256"] != file_hash(path)
                    or any(panel[k] != v for k, v in data.info["panels"][mode].items())):
                raise ValueError(f"Invalid rank file or panel metadata at {path}")
            plan = groups[mode] if method == "dygformer" else None
            values = compare(predict(net, data, inputs[mode], plan), ranks[selected])
            result.append(dict(graph=label(name), method=method, seed=seed, panel=mode, **values))
        del net
    print(name, len(jobs), "checkpoints verified,", sum(r["mismatched"] for r in result),
          "CPU rank differences", flush=True)
    return result


def export(partial: bool = False) -> Path:
    jobs = {}
    for name in SETTINGS:
        ready = [(m, s) for m in METHODS for s in SEEDS
                 if (OUT / name / m / f"done_{s}.json").is_file()]
        if not partial and len(ready) != len(METHODS) * len(SEEDS):
            raise ValueError(f"Incomplete checkpoints for {name}. Use --partial for completed runs.")
        if ready:
            jobs[name] = ready
    if not jobs:
        raise ValueError("No completed Round 20 checkpoints")
    results = [r for name, ready in jobs.items() for r in check(name, ready)]
    if not partial and len(results) != 420:
        raise ValueError("Expected 420 complete panels")
    dest = OUT / "partial" if partial else OUT
    dest.mkdir(parents=True, exist_ok=True)
    write_csv(dest / "replay.csv", results)
    return dest / "replay.csv"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Replay completed checkpoints only")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    print(export(parser.parse_args().partial))
