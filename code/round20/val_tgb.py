"""Restore every official TGB v2 validation query in chronological event order."""
import argparse
import json

import numpy as np

from round7.data import SIZES, boundaries, folder
from round16.protocol import digest, load
from round19.prepare import lookup, save
from round20 import OUT, ROUND19
from round20.prepare import history

# Round 7 stores one official list per distinct (source, destination, time).
# These int32 arrays were checked against every key in the v2 validation archives.
OFFICIAL = {
    "review": "c1771172a0b43e69e5860117ab2246affaf46eeba09a6f91a0c2722106b5162b",
    "coin": "0b11eed5d33869b4430a3b4b901c8c4589e2c3558512ec2966c6bd7f234bf042",
    "flight": "57658fc739439cfc20f97907da9ab60a3cb60ba217ac6a885d7759c48be898d2",
}


def restore(events: np.ndarray, start: int, stop: int, rows: np.ndarray,
            mult: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Invert round7.data.compress, including nonadjacent copies at the same timestamp."""
    if (not 0 <= start < stop <= len(events) or rows.ndim != 1 or mult.shape != rows.shape
            or ids.dtype != np.int32 or ids.ndim != 2 or len(ids) != len(rows) or ids.shape[1] < 2):
        raise ValueError("Invalid compressed validation panel")
    src, dst, time = events[start:stop].T
    order = np.lexsort((dst, src, time))
    sorted_events = events[order + start]
    cuts = np.r_[0, np.flatnonzero((sorted_events[1:] != sorted_events[:-1]).any(axis=1)) + 1,
                 len(order)]
    if (not np.array_equal(rows, order[cuts[:-1]] + start)
            or not np.array_equal(mult, np.diff(cuts))
            or not np.array_equal(ids[:, 0], events[rows, 1])):
        raise ValueError("Validation rows, counts or positives disagree with the event stream")
    owner = np.empty(len(order), np.int32)
    owner[order] = np.repeat(np.arange(len(rows), dtype=np.int32), mult)
    # Keep zero-based graph IDs for both positives and negatives. Data.dyg adds one.
    return ids[owner]


def verify(data: tuple[np.ndarray, ...], rows: np.ndarray, ids: np.ndarray, end: np.ndarray) -> None:
    """Check both sides of the strict history cutoff for every source and candidate."""
    uv, time, offset, _, when = data
    if end.shape != (len(rows), ids.shape[1] + 1):
        raise ValueError("Invalid history panel shape")
    for i in range(0, len(rows), 32768):
        sl = slice(i, i + 32768)
        nodes = np.column_stack((uv[rows[sl], 0], ids[sl]))
        t, hi = time[rows[sl], None], end[sl]
        left, right = offset[nodes], offset[nodes + 1]
        if (np.any(hi < left) or np.any(hi > right)
                or np.any((hi > left) & (when[hi - 1] >= t))
                or np.any((hi < right) & (when[hi.clip(max=len(when) - 1)] < t))):
            raise ValueError("History cursor does not select exactly the strictly earlier events")


def prepare(name: str) -> None:
    source = ROUND19 / name / "inputs"
    info = json.loads((source / "index.json").read_text())
    events, test_rows, _, _ = load(name)
    start, stop = boundaries(events[:, 2])
    if info["name"] != name or info["split"]["train_end"] != start or test_rows.min() != stop:
        raise ValueError("Validation boundaries or history differ from round 19")
    data = history(events, source, info)
    uv, time = data[:2]
    unique, mult, choices = (np.load(folder(name) / f"val_{k}.npy", "r")
                             for k in ("rows", "mult", "ids"))
    if choices.shape != (len(unique), SIZES[name] + 1) or digest(choices) != OFFICIAL[name]:
        raise ValueError(f"Unexpected official validation candidates for {name}")
    ids = restore(events, start, stop, unique, mult, choices)
    rows = np.arange(start, stop, dtype=np.int64)
    end = lookup(data, rows, ids)
    verify(data, rows, ids, end)
    root = OUT / name / "val_tgb"
    root.mkdir(parents=True, exist_ok=True)
    arrays = dict(val_src=np.ascontiguousarray(uv[rows, 0]), val_time=time[rows],
                  val_ids=ids, val_end=end)
    files = {k: save(root, k, v) for k, v in arrays.items()}
    panel = dict(lists=len(rows), width=ids.shape[1], rows_sha256=digest(rows),
                 candidates_sha256=files["val_ids"], unique_triples=len(unique),
                 compressed_ids_sha256=OFFICIAL[name])
    output = dict(name=name, method="dygformer", lists=len(rows),
                  history_sha256=info["history_sha256"], files=files,
                  panels={"val": panel}, units=info["units"], dst_min=info["dst_min"],
                  dst_max=info["dst_max"])
    tmp = root / "index.tmp"
    tmp.write_text(json.dumps(output, indent=2) + "\n")
    tmp.replace(root / "index.json")
    print(name, len(rows), "events,", len(unique), "distinct triples,", SIZES[name],
          "official negatives per event", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="+", choices=tuple(SIZES))
    for graph in parser.parse_args().graphs:
        prepare(graph)
