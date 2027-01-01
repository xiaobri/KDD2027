"""Post-hoc diagnostic of training-target coverage under the fixed row budget."""
import argparse
import json

import numpy as np

from round16.effects import write_csv
from round16.ppr import label
from round16.protocol import PUBLISHED, load
from round19 import OUT, PREVIOUS
from round19.report import BASELINES, MODES, SEEDS, rank_path


def masks(prefix: np.ndarray, sampled: np.ndarray, targets: np.ndarray) -> dict[str, np.ndarray]:
    """Partition positive test targets by their use as *positive* training labels."""
    seen = np.zeros(int(max(prefix.max(), sampled.max(), targets.max()))+1, np.uint8)
    seen[prefix] = 1
    if np.any(seen[sampled] == 0):
        raise ValueError("Target outside the training prefix")
    seen[sampled] = 2
    cohort = seen[targets]
    return dict(sampled=cohort == 2, prefix_only=cohort == 1, new_target=cohort == 0)


def diagnostic(name: str, scores: bool = True) -> tuple[dict, list[dict]]:
    root = PREVIOUS / name
    split = json.loads((root / "split.json").read_text())
    events, rows, _, mult = load(name)
    cut = split["fit_end"]
    ix = np.load(root / "train_rows.npy")
    prefix, sampled, test = events[:cut, 1], events[ix, 1], events[rows, 1]
    groups = masks(prefix, sampled, test)
    mass = {k: int(mult[take].sum()) for k, take in groups.items()}
    if sum(mass.values()) != int(mult.sum()):
        raise ValueError("Missing or double-counted events")
    summary = dict(graph=label(name), fit_end=cut, train_rows=len(ix), distinct_rows=len(np.unique(ix)),
                   prefix_targets=len(np.unique(prefix)), sampled_targets=len(np.unique(sampled)),
                   test_targets=len(np.unique(test)), events=int(mult.sum()), **mass)
    result = []
    if scores:
        for panel in MODES:
            ref = np.load(root / f"{panel}_rank2.npy", "r")
            for method in ("flow_counts", *BASELINES):
                acc = {k: [] for k in groups}
                for s in SEEDS:
                    ranks = ref[:, s, -1] if method == "flow_counts" else np.load(
                        rank_path(name, method, panel, s), "r")
                    for key, take in groups.items():
                        if mass[key]:
                            acc[key].append(float(np.average(2./ranks[take], weights=mult[take])))
                # In all nonempty cohorts, retain the matched event denominator.
                for key, values in acc.items():
                    result.append(dict(graph=label(name), panel=panel, cohort=key, method=method,
                                       events=mass[key], mean=float(np.mean(values)) if values else "",
                                       **{f"seed_{s}": values[s] if values else "" for s in SEEDS}))
    return summary, result


def export(only_counts: bool = False) -> None:
    totals, scores = [], []
    for name in PUBLISHED:
        row, details = diagnostic(name, not only_counts)
        totals.append(row)
        scores.extend(details)
    write_csv(OUT / "targets.csv", totals)
    if scores:
        write_csv(OUT / "target_scores.csv", scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only-counts", action="store_true")
    export(parser.parse_args().only_counts)
