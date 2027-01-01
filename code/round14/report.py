"""Aggregate stored query-level scores, preserving multiplicities, seeds and time blocks."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from round7.data import SIZES
from round8.run import SEEDS
from round10.report import calendar
from round11.report import read
from round13.evaluate import ranks_file
from round13.report import describe
from round13.train import GRAPHS
from round14.count import OUT
from round14.evaluate import APPROX

KEYS = (*APPROX, "projected")
PAIRS = (("split", "recent"), ("split", "mean"), ("projected", "split"),
         ("projected", "recent"), ("projected", "mean"))
MRR_PAIRS = PAIRS + tuple((k, "wide") for k in KEYS) + (
    ("count", "base"), ("wide", "count"), ("split", "count"),
    ("projected", "count"), ("wide", "base"))


def ranks(name: str, n: int, width: int) -> dict[str, np.ndarray]:
    def source(key: str, seed: int) -> Path:
        old = {"wide": "fixed", "mean": "swap", "base": "base"}
        if key in old:
            return ranks_file(name, old[key], seed, local=name in SIZES)
        return OUT / name / f"{key}_{seed}.npy"

    return {k: np.stack([read(source(k, s), n, width) for s in SEEDS])
            for k in ("base", "count", "wide", *KEYS)}


def errors(name: str, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    root = OUT / name
    results = []
    for seed in SEEDS:
        a = np.load(root / f"errors_{seed}.npy", mmap_mode="r")
        b = np.load(root / f"projected_errors_{seed}.npy", mmap_mode="r")
        if a.shape != (n, 3, 5) or b.shape != (n, 4):
            raise ValueError("Wrong scores or seed panel")
        results.append((a, b))
    return results


def summary(data: dict[str, np.ndarray], w: np.ndarray, blocks: np.ndarray, name: str,
            pairs: tuple = PAIRS, *, lower_is_better: bool = True) -> dict:
    stats = describe(data, w, blocks, name, pairs)
    stats["values"] = stats.pop("mrr")
    if lower_is_better:
        for a, b in pairs:
            x = stats["values"][a]["seeds"]
            y = stats["values"][b]["seeds"]
            stats["contrasts"][f"{a}-{b}"]["wins"] = sum(i < j for i, j in zip(x, y, strict=True))
    return stats


def report(name: str) -> dict:
    blocks, w = calendar(name, "test")
    n = len(w)
    width = SIZES.get(name, 100)
    rr = ranks(name, n, width)
    counts = np.load(OUT / name / "counts.npy")
    if counts.shape != (n, 5) or (counts[:, 1] > counts[:, 0]).any():
        raise ValueError("Bad candidate counts")
    out = {"mrr": summary(rr, w, blocks, name, MRR_PAIRS, lower_is_better=False)}
    changed = {k: (rr[k] != rr["wide"]).astype(float) for k in KEYS}
    out["rank_change"] = summary(changed, w, blocks, name)
    easy = counts[:, 2] <= 2
    out["sparse_events"] = int(w[easy].sum())
    out["sparse_changed"] = {k: int((changed[k][:, easy] * w[easy]).sum()) for k in KEYS}
    hit = counts[:, 3] > 0
    for k, group in (("hit", hit), ("miss", ~hit)):
        if group.any():
            out[k] = summary({label: arr[:, group] for label, arr in rr.items()},
                             w[group], blocks[group], name, MRR_PAIRS, lower_is_better=False)
    del rr, changed
    candidates = int(w.sum()) * (width+1)
    large = counts[:, 0].astype(np.float64)
    out.update(candidates=candidates, multirecord=int(w @ large),
               supported=int(w @ counts[:, 4]))
    panels = errors(name, n)
    for col, key in enumerate(("mae", "l2", "mae3", "l2_3")):
        # The reported quantity is a candidate-weighted average, including
        # zero-error candidates. For m>=3 use position counts within each row.
        denom = np.full(n, width+1) if col < 2 else large
        take = denom > 0
        values = {}
        for j, label in enumerate(KEYS):
            values[label] = np.stack([(a[:, j, col] if j < 3 else b[:, col])[take]
                                      for a, b in panels]) / denom[take]
        out[key] = summary(values, w[take]*denom[take], blocks[take], name)
        if out[key]["events"] != (candidates if col < 2 else out["multirecord"]):
            raise ValueError("Wrong candidate weights")
    dest = OUT / name / "report.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, allow_nan=False, indent=2) + "\n")
    tmp.replace(dest)
    print(name, *(str(k)+"="+str([round(v["mean"], 7) for v in out[k]["values"].values()])
                  for k in ("mrr", "mae", "l2", "rank_change")), flush=True)
    return out


def export() -> None:
    fields = ["graph", "metric", "unit_count", "blocks", "arm_or_difference", "mean",
              "sd", "low", "high", *(f"seed_{s}" for s in SEEDS)]
    choices_ready = all((OUT / g / "choices.json").exists() for g in GRAPHS)
    with (OUT / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for name in GRAPHS:
            data = json.loads((OUT / name / "report.json").read_text())
            if choices_ready:
                choices = json.loads((OUT / name / "choices.json").read_text())
                if choices["positions"] != data["multirecord"] or choices["seeds"] != list(SEEDS):
                    raise ValueError("Inconsistent choice panel")
                np.testing.assert_allclose(choices["recent"]["seeds"],
                                           data["mae3"]["values"]["recent"]["seeds"],
                                           atol=1e-9, rtol=1e-7)
                for key in ("uniform", "minimum"):
                    entry = choices[key]
                    entry["sd"] = float(np.std(entry["seeds"], ddof=1))
                    data["mae3"]["values"][key] = entry
            for k, stats in data.items():
                if not isinstance(stats, dict) or "values" not in stats:
                    continue
                common = dict(graph=name, metric=k, unit_count=stats["events"], blocks=stats["blocks"])
                for arm, entry in stats["values"].items():
                    writer.writerow(dict(**common, arm_or_difference=arm, mean=entry["mean"],
                                         sd=entry["sd"], **dict(zip(fields[-5:], entry["seeds"]))))
                for pair, entry in stats["contrasts"].items():
                    lo, hi = entry["interval"]
                    writer.writerow(dict(**common, arm_or_difference=pair, mean=entry["mean"],
                                         low=lo, high=hi))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="*", metavar="GRAPH")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    for graph in args.graphs:
        if graph not in GRAPHS:
            parser.error("Unknown graph")
        report(graph)
    if args.export:
        export()
