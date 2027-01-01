"""Freeze the authors' one-negative validation draws and strict history cursors."""
import argparse
import json

import numpy as np

from round15.small import candidates
from round16.protocol import PUBLISHED, SMALL, TGB, digest, load
from round19.craft import config
from round19.prepare import lookup, save, verify
from round20 import OUT, ROUND19
from round20.prepare import history

SEEDS = {"craft": 1, "dygformer": 0}


def random_targets(n: int, sources: int, targets: np.ndarray, batch: int,
                   seed: int) -> np.ndarray:
    """Both samplers draw a source vector first, even though it is discarded."""
    rng = np.random.RandomState(seed)
    result = np.empty(n, dtype=np.int32)
    for start in range(0, n, batch):
        size = min(batch, n - start)
        rng.randint(0, sources, size)
        result[start:start + size] = targets[rng.randint(0, len(targets), size)]
    return result


def prepare(name: str) -> None:
    root = OUT / name / "inputs"
    old = ROUND19 / name / "inputs"
    info = json.loads((root / "index.json").read_text())
    ref = json.loads((old / "index.json").read_text())
    events = load(name)[0]
    start, stop = info["train_end"], info["val_end"]
    if (info["name"] != name or info["history_sha256"] != ref["history_sha256"]
            or not 0 < start < stop < len(events)):
        raise ValueError("Invalid validation inputs")
    data = history(events, old, ref)
    src = np.ascontiguousarray(data[0][start:stop, 0])
    times = data[1][start:stop]
    rows = np.arange(start, stop, dtype=np.int64)
    full_src, full_dst = [np.load(root / f"{k}.npy", "r") for k in ("full_src", "full_dst")]
    for key, x in (("full_src", full_src), ("full_dst", full_dst),
                   ("val_src", src), ("val_time", times)):
        if digest(x) != info["files"][key]:
            raise ValueError(f"Changed validation input {key}")
    batch = config(name)["batch"]
    for method, seed in SEEDS.items():
        if method == "dygformer" and name in TGB:
            continue
        collision_check = method == "craft" and name in SMALL
        if collision_check:
            # R15 implements CRAFT's undirected same-time exclusion and draws
            # choice(..., replace=False) per event. Here we retain every row.
            sampled, ids = candidates(events, start, stop, seed, size=len(rows), negatives=1)
            np.testing.assert_array_equal(sampled, rows)
        else:
            ids = np.empty((len(rows), 2), np.int32)
            ids[:, 0] = data[0][start:stop, 1]
            ids[:, 1] = random_targets(len(rows), len(full_src), full_dst, batch, seed)
        end = lookup(data, rows, ids)
        verify(data, rows, ids, end)
        dest = root.parent / f"val_{method}"
        dest.mkdir(exist_ok=True)
        files = {}
        for k, x in (("src", src), ("time", times), ("ids", ids), ("end", end)):
            files[f"val_{k}"] = save(dest, f"val_{k}", x)
        manifest = dict(name=name, method=method, seed=seed, batch=batch,
                        collision_check=collision_check, history_sha256=ref["history_sha256"],
                        lists=len(rows), files=files)
        tmp = dest / "index.tmp"
        tmp.write_text(json.dumps(manifest, indent=2))
        tmp.replace(dest / "index.json")
        print(name, method, len(rows), "collisions", int((ids[:, 0] == ids[:, 1]).sum()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", choices=tuple(PUBLISHED), nargs="+")
    for graph in parser.parse_args().graphs:
        prepare(graph)
