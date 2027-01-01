"""Prepare all training and validation positives against the frozen Round 19 history."""
import argparse
import json
from pathlib import Path
import random

import numpy as np

from round16.protocol import PUBLISHED, SMALL, digest, load
from round19.prepare import index, lookup, save, verify
from round20 import OUT, ROUND19

CSR = ("offset", "neighbor", "when")


def dyg_training(events: np.ndarray, train_end: int) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce DyGLib's seeded new-node holdout on the original five graphs."""
    src, dst = (events[:, i].astype(np.longlong, copy=False) for i in (0, 1))
    count = len(set(src) | set(dst))
    later = set(src[train_end:]).union(set(dst[train_end:]))
    # Python 3.10 random.sample(set, k) used tuple(set), preserving iteration order.
    held = random.Random(2020).sample(tuple(later), int(0.1 * count))
    held = np.asarray(sorted(held), dtype=np.int32)
    train = events[:train_end]
    keep = ~np.isin(train[:, 0], held) & ~np.isin(train[:, 1], held)
    return train[keep], held


def history(events: np.ndarray, old: Path, ref: dict) -> tuple[np.ndarray, ...]:
    """Reuse Round 19's unfiltered CSR. No test lists or histories are rebuilt."""
    if digest(events) != ref["history_sha256"]:
        raise ValueError("Changed event history")
    arrays = tuple(np.load(old / f"{key}.npy", mmap_mode="r") for key in CSR)
    for key, x in zip(CSR, arrays, strict=True):
        if digest(x) != ref["files"][key]:
            raise ValueError(f"Changed Round 19 {key}")
    uv = np.ascontiguousarray(events[:, :2], dtype=np.int32)
    times = np.ascontiguousarray(events[:, 2], dtype=np.int64)
    return uv, times, *arrays


def panel(root: Path, info: dict, key: str, data: tuple[np.ndarray, ...],
          start: int, stop: int) -> None:
    """Keep every event in file order, including duplicates and tied timestamps."""
    uv, times = data[:2]
    rows = np.arange(start, stop, dtype=np.int64)
    src = np.ascontiguousarray(uv[start:stop, 0])
    ids = np.ascontiguousarray(uv[start:stop, 1:2])
    end = lookup(data, rows, ids)
    verify(data, rows, ids, end)
    files = info["files"]
    for k, values in (("src", src), ("time", times[start:stop]), ("ids", ids), ("end", end)):
        files[f"{key}_{k}"] = save(root, f"{key}_{k}", values)
    info["panels"][key] = dict(lists=len(rows), width=1)
    if key != "val":
        info[f"{key}_src_count"] = len(np.unique(src))
        files[f"{key}_dst"] = save(root, f"{key}_dst", np.unique(ids))


def prepare(name: str) -> None:
    old = ROUND19 / name / "inputs"
    ref = json.loads((old / "index.json").read_text())
    events, rows, _, mult = load(name)
    train_end = ref["split"]["train_end"]
    val_end = len(events) - int(mult.sum())
    if (ref["name"] != name or not 0 < train_end < val_end < len(events)
            or any(events[i - 1, 2] >= events[i, 2] for i in (train_end, val_end))
            or digest(events[:train_end]) != ref["split"]["stream_sha256"]
            or digest(rows) != ref["panels"]["original"]["rows_sha256"]):
        raise ValueError(f"Changed split for {name}")
    data = history(events, old, ref)
    root = OUT / name / "inputs"
    root.mkdir(exist_ok=True, parents=True)
    info = {key: ref[key] for key in ("name", "history_sha256", "dst_min", "dst_max", "units")}
    info.update(train_end=train_end, val_end=val_end, panels={}, files={})
    for i, key in enumerate(("full_src", "full_dst")):
        info["files"][key] = save(root, key, np.unique(data[0][:, i]))
    panel(root, info, "train", data, 0, train_end)
    panel(root, info, "val", data, train_end, val_end)
    if name in SMALL:
        train, held = dyg_training(events, train_end)
        info.update(dyg_held_count=len(held), dyg_held_sha256=digest(held))
        filtered = index(train)
        for key, values in zip(CSR, filtered[2:], strict=True):
            info["files"][f"dyg_{key}"] = save(root, f"dyg_{key}", values)
        panel(root, info, "dyg", filtered, 0, len(train))
    tmp = root / "index.tmp"
    tmp.write_text(json.dumps(info, indent=2))
    tmp.replace(root / "index.json")
    print(name, {k: p["lists"] for k, p in info["panels"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", choices=tuple(PUBLISHED), nargs="+")
    for graph in parser.parse_args().graphs:
        prepare(graph)
