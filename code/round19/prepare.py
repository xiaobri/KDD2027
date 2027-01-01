"""Prepare strict-history address tables without materializing candidate histories."""
import argparse
import csv
import ctypes as ct
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from round16.ppr import label
from round16.protocol import PUBLISHED, digest, load
from round17.train import checked_split
from round19 import OUT, PREVIOUS


@lru_cache(maxsize=1)
def engine() -> ct.CDLL:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "history.so"
        subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC",
                        str(Path(__file__).with_name("history.cpp")), "-o", str(path)], check=True)
        lib = ct.CDLL(str(path))
    i, p = ct.c_int, ct.c_void_p
    lib.fill.argtypes = [i, i, p, p, p, p, p]
    lib.lookup.argtypes = [i, p, p, p, i, p, i, p, p]
    lib.fill.restype = lib.lookup.restype = None
    return lib


def index(events: np.ndarray) -> tuple[np.ndarray, ...]:
    if (len(events) == 0 or len(events) >= 2**30 or events[:, :2].min() < 0
            or events[:, :2].max() >= 2**30 or np.any(np.diff(events[:, 2]) < 0)):
        raise ValueError("Invalid chronological stream")
    uv = np.ascontiguousarray(events[:, :2], dtype=np.int32)
    time = np.ascontiguousarray(events[:, 2], dtype=np.int64)
    offset = np.empty(int(uv.max()) + 2, np.int32)
    neighbor = np.empty(2 * len(uv), np.int32)
    when = np.empty(2 * len(uv), np.int64)
    engine().fill(len(uv), len(offset)-1, *(x.ctypes.data for x in (uv, time, offset, neighbor, when)))
    return uv, time, offset, neighbor, when


def lookup(data: tuple[np.ndarray, ...], rows: np.ndarray, ids: np.ndarray) -> np.ndarray:
    uv, time, offset, _, _ = data
    if (rows.dtype != np.int64 or not rows.flags.c_contiguous or not len(rows)
            or rows.min() < 0 or rows.max() >= len(uv) or np.any(np.diff(time[rows]) < 0)
            or ids.dtype != np.int32 or not ids.flags.c_contiguous or ids.ndim != 2
            or ids.min() < 0 or ids.max() >= len(offset)-1
            or not np.array_equal(ids[:, 0], uv[rows, 1])):
        raise ValueError("Misaligned candidates")
    out = np.empty((len(rows), ids.shape[1] + 1), np.int32)
    engine().lookup(len(offset)-1, uv.ctypes.data, time.ctypes.data, offset.ctypes.data, len(rows),
                    rows.ctypes.data, ids.shape[1], ids.ctypes.data, out.ctypes.data)
    return out


def save(root: Path, key: str, x: np.ndarray) -> str:
    tmp = root / f"{key}.tmp.npy"
    np.save(tmp, x)
    tmp.replace(root / f"{key}.npy")
    return digest(x)


def verify(data: tuple[np.ndarray, ...], rows: np.ndarray, ids: np.ndarray, end: np.ndarray) -> None:
    uv, time, offset, neighbor, when = data
    ix = np.linspace(0, len(rows)-1, min(len(rows), 256), dtype=int)
    nodes = np.column_stack((uv[rows[ix], 0], ids[ix]))
    t = time[rows[ix], None]
    hi = end[ix]
    left, right = offset[nodes], offset[nodes + 1]
    if not (np.all((hi >= left) & (hi <= right))
            and np.all((hi == left) | (when[hi-1] < t))
            and np.all((hi == right) | (when[hi.clip(max=len(neighbor)-1)] >= t))):
        raise ValueError("History not strictly before query")


def prepare(name: str) -> None:
    root = OUT / name / "inputs"
    root.mkdir(exist_ok=True, parents=True)
    old = PREVIOUS / name
    split = checked_split(old)
    events, rows, ids, mult = load(name)
    data = index(events)
    uv, time, offset, neighbor, when = data
    with (PREVIOUS / "audit.csv").open() as f:
        refs = {r["panel"]: r for r in csv.DictReader(f) if r["graph"] == label(name)}
    if digest(events[:split["train_end"]]) != split["stream_sha256"]:
        raise ValueError("Changed training stream")
    history, lists = digest(events), digest(rows)
    files = {k: save(root, k, v) for k, v in zip(
        ("offset", "neighbor", "when"), (offset, neighbor, when), strict=True)}
    panels = {}
    for panel in ("train", "cal", "original", "uniform"):
        if panel in ("train", "cal"):
            ix, choices = (np.load(old / f"{panel}_{k}.npy", "r") for k in ("rows", "ids"))
        else:
            ix = rows
            choices = ids if panel == "original" else np.load(
                PREVIOUS.parent / "round16" / name / "uniform_ids.npy", "r")
            ref = refs[panel]
            if ((ref["history_sha256"], ref["rows_sha256"], ref["candidates_sha256"]) !=
                    (history, lists, digest(choices)) or int(ref["events"]) != mult.sum()):
                raise ValueError("Changed test data")
        end = lookup(data, ix, choices)
        verify(data, ix, choices, end)
        panels[panel] = dict(candidates_sha256=digest(choices), rows_sha256=digest(ix),
                             lists=len(ix), width=choices.shape[1])
        for k, v in (("src", uv[ix, 0]), ("time", time[ix]), ("ids", choices), ("end", end)):
            key = f"{panel}_{k}"
            files[key] = save(root, key, np.ascontiguousarray(v))
        del end
        print(name, panel, panels[panel]["lists"], flush=True)
    # Only the destination vocabulary is used for bipartite source histories.
    lo = int(uv[:, 1].min())
    hi = int(uv[:, 1].max())
    if not (uv[:, 0].min() > hi or uv[:, 0].max() < lo):
        lo, hi = int(uv.min()), int(uv.max())
    info = dict(name=name, split=split, history_sha256=history, files=files, panels=panels,
                dst_min=lo, dst_max=hi, units=1000 if name == "Reddit" else 1)
    tmp = root / "index.tmp"
    tmp.write_text(json.dumps(info, indent=2))
    tmp.replace(root / "index.json")
    print(name, "prepared", lo, hi, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("graphs", choices=tuple(PUBLISHED), nargs="+")
    for name in p.parse_args().graphs:
        prepare(name)
