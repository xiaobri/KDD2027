"""Independently audit completed Round 20 jobs without rerunning the models."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from round16.effects import write_csv
from round16.ppr import label
from round16.protocol import PUBLISHED, SMALL, TGB, digest, load
from round16.rank import MODES, SEEDS
from round19 import PREVIOUS, SOURCES
from round19.craft import Craft
from round19.data import file_hash
from round19.report import read_index
from round20 import OUT, ROUND19
from round20.config import METHODS, settings
from round20.dygformer import DyGFormer
from round20.prepare import dyg_training

METRICS = ("ap", "auc", "mrr")


def archive(root: Path, name: str, history: str) -> tuple[dict, str]:
    path = root / "index.json"
    info = json.loads(path.read_text())
    if info["name"] != name or info["history_sha256"] != history:
        raise ValueError(f"History mismatch at {root}")
    return info, file_hash(path)


def array(root: Path, info: dict, key: str) -> np.ndarray:
    path = root / f"{key}.npy"
    x = np.load(path, "r")
    if digest(x) != info["files"][key]:
        raise ValueError(f"Changed input {path}")
    return x


def panel(root: Path, info: dict, key: str, events: np.ndarray, width: int) -> tuple:
    src, t, ids, end = (array(root, info, f"{key}_{k}") for k in ("src", "time", "ids", "end"))
    n = len(events)
    if (ids.shape != (n, width) or end.shape != (n, width + 1)
            or (src.dtype, t.dtype, ids.dtype, end.dtype) != (np.int32, np.int64, np.int32, np.int32)
            or not np.array_equal(src, events[:, 0]) or not np.array_equal(t, events[:, 2])
            or not np.array_equal(ids[:, 0], events[:, 1])):
        raise ValueError(f"Incomplete or reordered {root}/{key}")
    return src, end


def references(name: str, methods: set[str], frozen: dict) -> dict:
    """Verify inputs once per graph against Round 17, including TGB multiplicities."""
    events, rows, original, mult = load(name)
    history, row_hash = digest(events), digest(rows)
    test_events = int(mult.sum())
    old, root = ROUND19 / name / "inputs", OUT / name / "inputs"
    full, index_hash = archive(old, name, history)
    inputs, inputs_hash = archive(root, name, history)
    split = json.loads((PREVIOUS / name / "split.json").read_text())
    start, stop = split["train_end"], len(events) - test_events
    if (full["split"] != split or not 0 < start < stop < len(events)
            or (inputs["train_end"], inputs["val_end"]) != (start, stop)
            or digest(events[:start]) != split["stream_sha256"]):
        raise ValueError(f"Changed split for {name}")
    tests = {}
    for mode in MODES:
        row = frozen[label(name), mode]
        width = original.shape[1] if mode == "original" else 101
        ref = dict(lists=len(rows), width=width, rows_sha256=row_hash,
                   candidates_sha256=row["candidates_sha256"])
        if (int(row["events"]) != test_events or int(row["ppr_lists"]) != len(rows)
                or row["history_sha256"] != history or row["rows_sha256"] != row_hash
                or (mode == "original" and digest(original) != ref["candidates_sha256"])
                or full["panels"][mode] != ref
                or full["files"][f"{mode}_ids"] != ref["candidates_sha256"]):
            raise ValueError(f"Changed test candidates for {name}/{mode}")
        panel(old, full, mode, events[rows], width)
        tests[mode] = ref
    meta, validations = {}, {}
    vocab = full["dst_max"] - full["dst_min"] + 1
    train = {"train": events[:start]}
    if name in SMALL and "dygformer" in methods:
        train["dyg"], held = dyg_training(events, start)
        if inputs["dyg_held_sha256"] != digest(held):
            raise ValueError(f"Changed new-node split for {name}")
    for key, stream in train.items():
        panel(root, inputs, key, stream, 1)
        array(root, inputs, f"{key}_dst")
        if key == "dyg":
            for field in ("offset", "neighbor", "when"):
                array(root, inputs, f"dyg_{field}")
    for method in methods:
        cfg = settings(name, method)
        key = cfg["validation"]
        if key not in validations:
            path = root.parent / f"val_{key}"
            val, val_hash = archive(path, name, history)
            width = original.shape[1] if key == "tgb" else 2
            if val["lists"] != stop - start or val["method"] != (
                    "dygformer" if key == "tgb" else key):
                raise ValueError(f"Wrong validation set at {path}")
            if key != "tgb" and (val["batch"] != cfg["batch"]
                                 or val["collision_check"] != cfg["collision"]
                                 or val["seed"] != int(key == "craft")):
                raise ValueError(f"Wrong validation sampler at {path}")
            panel(path, val, "val", events[start:stop], width)
            validations[key] = val_hash
        with torch.device("meta"):
            model = (DyGFormer(name) if method == "dygformer" else
                     Craft(name, method == "craft_r", vocab, device="meta"))
        params = sum(p.numel() for p in model.parameters())
        expected = dict(name=name, method=method, cfg=cfg, smoke=False, parameters=params,
                        n_train=len(train["dyg" if cfg["filtered"] else "train"]), n_val=stop-start,
                        digests=[index_hash, inputs_hash, validations[key]])
        meta[method] = expected, model.state_dict()
    return dict(meta=meta, tests=tests, events=test_events, history_sha256=history)


def selection(record: dict) -> list[dict]:
    """Reconstruct each decision from the metric history, including the first legal stop."""
    meta, metrics = record["meta"], record["metrics"]
    cfg, n = meta["cfg"], meta["n_train"]
    rule = cfg["criterion"]
    keys = ("mrr",) if rule == "mrr" else ("ap", "auc")
    if rule not in ("ap", "ap_auc", "mrr") or not 1 <= len(metrics) <= cfg["epochs"]:
        raise ValueError("Invalid criterion or epoch count")
    best, history = None, []
    for i, row in enumerate(metrics, 1):
        if (row["epoch"] != i or row["rows"] != n
                or any(type(row[k]) is not int for k in ("epoch", "rows", "steps", "skipped"))
                or row["steps"] < 1 or row["skipped"] < 0
                or row["steps"] + row["skipped"] != math.ceil(n / cfg["batch"])
                or (meta["method"] == "dygformer" and row["skipped"])
                or not math.isfinite(row["loss"]) or row["loss"] < 0
                or not 0 < row["train_seconds"] <= row["seconds"] < math.inf
                or any(not 0 <= row[k] <= 1 for k in keys)):
            raise ValueError(f"Invalid epoch {i}")
        if best is None:
            improved = True
        elif rule == "ap":
            improved = row["ap"] > best["ap"]
        else:
            improved = all(row[k] >= best[k] for k in keys)
        if improved:
            best = row
        stop = i == cfg["epochs"] or i - best["epoch"] >= cfg["patience"]
        if stop != (i == len(metrics)):
            raise ValueError(f"Incorrect stopping epoch at {i}")
        history.append(dict(**{k: row[k] for k in ("epoch", "rows", "steps", "skipped", "loss",
                                                   "train_seconds", "seconds")},
                            **{k: row.get(k, "") for k in METRICS}, improved=improved,
                            best_epoch=best["epoch"], selected=i == record["chosen"]["epoch"]))
    check = record["check"]
    if (best != record["chosen"] or set(check) != set(keys)
            or any(not (0 <= check[k] <= 1 and abs(check[k] - best[k]) <= 1e-6) for k in keys)):
        raise ValueError("Incorrect checkpoint selection or reloaded validation")
    return history


def checkpoint(path: Path, record: dict, expected: dict) -> None:
    if record["checkpoint_sha256"] != file_hash(path):
        raise ValueError(f"Changed checkpoint {path}")
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = saved["state"]
    if (saved["meta"] != record["meta"] or saved["best"] != record["chosen"]
            or state.keys() != expected.keys()):
        raise ValueError(f"Checkpoint metadata mismatch at {path}")
    for key, ref in expected.items():
        value = state[key]
        if value.shape != ref.shape or value.dtype != ref.dtype:
            raise ValueError(f"Unexpected tensor {path}/{key}")
        for chunk in value.reshape(-1).split(1 << 22):
            if not np.isfinite(chunk.numpy()).all():
                raise ValueError(f"Nonfinite tensor {path}/{key}")


def ranks(root: Path, seed: int, panels: dict, tests: dict) -> dict:
    if set(panels) != set(MODES):
        raise ValueError(f"Missing test panel at {root}")
    fields = {}
    for mode in MODES:
        path = root / f"{mode}_rank2_{seed}.npy"
        x = np.load(path, "r")
        ref = tests[mode]
        checksum = file_hash(path)
        if (panels[mode] != dict(**ref, ranked=ref["lists"], rank2_sha256=checksum)
                or x.dtype != np.uint8 or x.shape != (ref["lists"],)
                or x.min() < 2 or x.max() > 2 * ref["width"]):
            raise ValueError(f"Invalid or incomplete ranks at {path}")
        fields[f"{mode}_candidates_sha256"] = ref["candidates_sha256"]
        fields[f"{mode}_rank2_sha256"] = checksum
    return fields


def check(name: str, method: str, seed: int, refs: dict) -> tuple[dict, list[dict]]:
    root = OUT / name / method
    path = root / f"done_{seed}.json"
    doc = json.loads(path.read_text())
    expected, tensors = refs["meta"][method]
    if doc["meta"] != dict(**expected, seed=seed):
        raise ValueError(f"Wrong run, input, or configuration at {path}")
    trained = root / f"trained_{seed}.json"
    if trained.exists():
        saved = json.loads(trained.read_text())
        if (saved["peak"] > doc["peak"]
                or any(doc[k] != v for k, v in saved.items() if k != "peak")):
            raise ValueError(f"Inconsistent training record at {path}")
    history = selection(doc)
    if (not sum(x["seconds"] for x in history) <= doc["elapsed"] < math.inf
            or not 0 < doc["eval_seconds"] < math.inf or doc["peak"] <= 0
            or type(doc["restarts"]) is not int or doc["restarts"] < 0):
        raise ValueError(f"Invalid resource accounting at {path}")
    checkpoint(root / f"best_{seed}.pt", doc, tensors)
    hashes = ranks(root, seed, doc["panels"], refs["tests"])
    ident = dict(graph=label(name), method=method, seed=seed)
    cfg, best, digests = expected["cfg"], doc["chosen"], expected["digests"]
    source = SOURCES["CRAFT" if method != "dygformer" else "DyGLib"]
    if method == "dygformer" and name not in SMALL:
        source = ("fc2af7e09e132133a1e45602927ffedb69b6ab1b" if name in TGB else
                  "c1ee801ea4301c2f944f5b3da10cbc5310fa4f68")
    summary = dict(
        **ident, resumed=bool(doc["restarts"]), restarts=doc["restarts"],
        n_train=expected["n_train"], n_val=expected["n_val"], epochs=len(history),
        limit=cfg["epochs"], patience=cfg["patience"], criterion=cfg["criterion"],
        stop="limit" if len(history) == cfg["epochs"] else "patience",
        steps=sum(x["steps"] for x in history), skipped=sum(x["skipped"] for x in history),
        batch=cfg["batch"], lr=cfg["lr"], parameters=expected["parameters"], best_epoch=best["epoch"],
        **{f"best_{k}": best.get(k, "") for k in METRICS},
        **{f"check_{k}": doc["check"].get(k, "") for k in METRICS},
        train_seconds=sum(x["train_seconds"] for x in history), elapsed=doc["elapsed"],
        eval_seconds=doc["eval_seconds"], peak_bytes=doc["peak"], upstream=source,
        index_sha256=digests[0], inputs_sha256=digests[1], validation_sha256=digests[2],
        checkpoint_sha256=doc["checkpoint_sha256"], lists=refs["tests"]["original"]["lists"],
        events=refs["events"], history_sha256=refs["history_sha256"],
        rows_sha256=refs["tests"]["original"]["rows_sha256"], **hashes,
        config=json.dumps(cfg, sort_keys=True))
    return summary, [dict(**ident, **row) for row in history]


def export(partial: bool = False) -> None:
    jobs = [(g, m, s) for g in PUBLISHED for m in METHODS for s in SEEDS]
    done = {(g, m, s) for g, m, s in jobs if (OUT / g / m / f"done_{s}.json").is_file()}
    if not done or (not partial and len(done) != len(jobs)):
        raise ValueError(f"Only {len(done)}/{len(jobs)} jobs complete")
    frozen = read_index(PREVIOUS / "audit.csv", ("graph", "panel"))
    training, epochs = [], []
    for name in PUBLISHED:
        tasks = [(m, s) for g, m, s in jobs if g == name and (g, m, s) in done]
        if not tasks:
            continue
        refs = references(name, {m for m, _ in tasks}, frozen)
        for method, seed in tasks:
            summary, history = check(name, method, seed, refs)
            training.append(summary)
            epochs.extend(history)
        print(name, len(tasks), "jobs verified", flush=True)
    dest = OUT / "partial" if partial else OUT
    dest.mkdir(parents=True, exist_ok=True)
    write_csv(dest / "training.csv", training)
    write_csv(dest / "epochs.csv", epochs)
    print(dest, len(training), "jobs", len(epochs), "epochs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    export(parser.parse_args().partial)
