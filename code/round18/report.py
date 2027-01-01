"""Event-weighted ablations by directed history and PPR confidence."""

import argparse
from dataclasses import dataclass

import numpy as np

from round10.stability import DRAWS
from round15.extension import NAMES
from round15.flow import GRAPHS
from round16.effects import blocks, write_csv
from round16.ppr import label
from round16.protocol import PUBLISHED, load
from round16.rank import MODES, SEEDS
from round17 import OUT as PREVIOUS
from round17.report import METRICS, seed_fields
from round18 import BANDS, METHODS, OUT

GROUPS = ("all", "first", "repeat", *BANDS)
# Keep the direction of the matched 19-parameter comparison from round 16.
PAIRS = tuple(
    (j, i) if (METHODS[i], METHODS[j]) == ("counts", "flow") else (i, j)
    for i in range(1, len(METHODS)) for j in range(i)
)
CHUNK = 8192


@dataclass
class Totals:
    # Rows are the two history groups followed by the four confidence groups.
    counts: np.ndarray  # group, block
    mass: np.ndarray  # group, block, metric, method, seed
    changes: np.ndarray  # group, non-PPR method, seed, change

    def select(self, group: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Drop blocks without events and count each event once in the overall group."""
        def pick(x: np.ndarray) -> np.ndarray:
            return x[:2].sum(axis=0) if group == "all" else x[GROUPS.index(group) - 1]

        counts = pick(self.counts)
        present = counts > 0
        return counts[present], pick(self.mass)[present], pick(self.changes)


def totals(
    rank2: np.ndarray, mult: np.ndarray, dates: np.ndarray,
    repeat: np.ndarray, confidence: np.ndarray, width: int,
) -> Totals:
    """Aggregate the history by confidence cross-tabulation in one pass over ranks."""
    if (
        mult.ndim != 1 or not len(mult) or mult.dtype.kind not in "iu" or np.any(mult < 1)
        or rank2.shape != (len(mult), len(SEEDS), len(METHODS))
        or rank2.dtype != np.uint8 or not 2 <= width <= 101
        or dates.shape != mult.shape or np.any(dates[1:] < dates[:-1])
        or repeat.shape != mult.shape or repeat.dtype != bool
        or confidence.shape != mult.shape or confidence.dtype != np.uint8
        or confidence.max() >= len(BANDS)
    ):
        raise ValueError("Invalid ranks, multiplicities or group labels")
    bins = dates[np.r_[True, dates[1:] != dates[:-1]]]
    size = 2 * len(BANDS) * len(bins)
    counts = np.zeros(size, np.int64)
    mass = np.zeros((size, len(METRICS), len(METHODS), len(SEEDS)))
    changes = np.zeros((size, len(METHODS) - 1, len(SEEDS), 4), np.int64)
    for start in range(0, len(mult), CHUNK):
        sl = slice(start, start + CHUNK)
        panel = rank2[sl]
        if (panel.min() < 2 or panel.max() > 2 * width
                or not np.all(panel[:, :, 0] == panel[:, :1, 0])):
            raise ValueError("Invalid midrank or varying PPR across seeds")
        cell = repeat[sl].astype(np.int64) * len(BANDS) + confidence[sl]
        keys = cell * len(bins) + np.searchsorted(bins, dates[sl])
        order = np.argsort(keys, kind="stable")
        keys = keys[order]
        starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
        idx = keys[starts]
        w = mult[sl][order].astype(np.int64)
        counts[idx] += np.add.reduceat(w, starts)
        r = panel[order].transpose(0, 2, 1)
        weights = w[:, None, None]
        for m, values in enumerate((2.0 / r, r == 2, r <= 20)):
            mass[idx, m] += np.add.reduceat(values * weights, starts, axis=0)
        ppr, other = r[:, :1], r[:, 1:]
        flags = (
            (ppr > 2) & (other == 2),
            (ppr == 2) & (other > 2),
            other < ppr,
            other > ppr,
        )
        for k, flag in enumerate(flags):
            changes[idx, :, :, k] += np.add.reduceat(flag * weights, starts, axis=0)
    if counts.sum() != mult.sum():
        raise ValueError("Lost events during aggregation")

    def margins(x: np.ndarray) -> np.ndarray:
        grid = x.reshape(2, len(BANDS), len(bins), *x.shape[1:])
        return np.concatenate((grid.sum(axis=1), grid.sum(axis=0)))

    return Totals(margins(counts), margins(mass), margins(changes).sum(axis=1))


def paired_draws(name: str, mass: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Share the round 17 block and seed draws across all 55 contrasts."""
    graph = (*GRAPHS, *NAMES).index(name)
    n, b = len(SEEDS), len(counts)
    seeds = np.random.default_rng(1717 + graph).integers(n, size=(DRAWS, n))
    rng = np.random.default_rng(717 + graph)
    # Resample each method once before differencing. Each draw has one common
    # event denominator, including every repeated occurrence of a sampled block.
    x = np.ascontiguousarray(mass.transpose(1, 2, 3, 0))
    scores = np.empty((*x.shape[:2], DRAWS))
    for start in range(0, DRAWS, 256):
        sl = slice(start, start + 256)
        fit = seeds[sl]
        idx = np.arange(len(fit))[:, None]
        sample = rng.integers(b, size=(len(fit), b)) + idx * b
        freq = np.bincount(sample.ravel(), minlength=len(fit) * b).reshape(-1, b).astype(float)
        sums = (x.reshape(-1, b) @ freq.T).reshape(*x.shape[:3], len(fit))
        scores[..., sl] = sums[..., fit, idx].mean(-1) / (freq @ counts)
    return np.stack([scores[:, i] - scores[:, j] for i, j in PAIRS], axis=1)


def current(name: str, mode: str) -> bool:
    root = OUT / name
    path = root / f"{mode}_stats.npz"
    if not path.exists():
        return False
    sources = (root / f"{mode}_rank2.npy", root / f"{mode}_group.npy",
               PREVIOUS / name / "repeat.npy", PREVIOUS / name / f"{mode}_rank2.npy")
    stamp = path.stat().st_mtime_ns
    return all(p.stat().st_mtime_ns <= stamp for p in sources)


def result(name: str, modes: tuple[str, ...] = MODES) -> None:
    """Cache a graph independently so workers can aggregate panels as they finish."""
    events, rows, ids, mult = load(name)
    dates = blocks(name, events[rows, 2])
    root, previous = OUT / name, PREVIOUS / name
    repeat = np.load(previous / "repeat.npy", "r")
    for mode in modes:
        ranks = np.load(root / f"{mode}_rank2.npy", "r")
        confidence = np.load(root / f"{mode}_group.npy", "r")
        reference = np.load(previous / f"{mode}_rank2.npy", "r")
        width = ids.shape[1] if mode == "original" else 101
        for i, arm in enumerate(("ppr", "sum8", "fixed", "full")):
            np.testing.assert_array_equal(ranks[:, :, METHODS.index(arm)], reference[:, :, i])
        if np.any(ranks[confidence == BANDS.index("zero"), 0, 0] != width + 1):
            raise ValueError("Zero-mass PPR rows must tie across all candidates")
        stats = totals(ranks, mult, dates, repeat, confidence, width)
        path = root / f"{mode}_stats.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, graph=name, panel=mode, methods=METHODS, metrics=METRICS, groups=GROUPS,
                 counts=stats.counts, mass=stats.mass, changes=stats.changes)
        tmp.replace(path)
        print(name, mode, "events", dict(zip(GROUPS[1:], stats.counts.sum(1).tolist())),
              flush=True)


def read(name: str, mode: str) -> Totals:
    if not current(name, mode):
        raise ValueError(f"Missing or stale statistics for {name} {mode}")
    with np.load(OUT / name / f"{mode}_stats.npz") as d:
        if (d["graph"] != name or d["panel"] != mode
                or not np.array_equal(d["methods"], METHODS)
                or not np.array_equal(d["metrics"], METRICS)
                or not np.array_equal(d["groups"], GROUPS)):
            raise ValueError(f"Unexpected statistics for {name} {mode}")
        return Totals(d["counts"], d["mass"], d["changes"])


def transition_rows(base: dict, correct: int, changes: np.ndarray) -> list[dict]:
    """Pool events before computing conditional correction and damage rates."""
    events = base["events"]
    wrong = events - correct
    rows = []
    for method, values in zip(METHODS[1:], changes, strict=True):
        corrected, broken, improved, worsened = values.T
        same = events - improved - worsened
        if (np.any(values < 0) or np.any(same < 0)
                or np.any(corrected > np.minimum(improved, wrong))
                or np.any(broken > np.minimum(worsened, correct))):
            raise ValueError("Inconsistent PPR transitions")
        stats = np.column_stack((values, corrected - broken, same))
        for seed in (*SEEDS, "mean"):
            fixed, lost, up, down, net, unchanged = (
                stats.mean(axis=0) if seed == "mean" else stats[seed]
            )
            rows.append(dict(
                **base, method=method, seed=seed, ppr_wrong=wrong, ppr_correct=correct,
                corrected=fixed, broken=lost, net=net,
                corrected_rate=fixed / wrong if wrong else "",
                broken_rate=lost / correct if correct else "",
                improved=up, same=unchanged, worsened=down,
            ))
    return rows


def tables(mode: str, data: dict[str, Totals]) -> tuple[list[dict], list[dict], list[dict]]:
    details, contrasts, transitions = [], [], []
    groups = {label(g): (g,) for g in data}
    groups["all14"] = tuple(data)
    groups["without_taobao"] = tuple(g for g in data if g != "Taobao")
    for group in GROUPS:
        by_graph = {name: t.select(group) for name, t in data.items()}
        draws, means = {}, {}
        for name, (counts, mass, changes) in by_graph.items():
            if not len(counts):
                continue
            hits = mass[:, METRICS.index("hits1")].sum(axis=0)
            np.testing.assert_array_equal(hits[1:] - hits[:1], changes[..., 0] - changes[..., 1])
            means[name] = mass.sum(axis=0) / counts.sum()
            draws[name] = paired_draws(name, mass, counts)
        for title, members in groups.items():
            names = [g for g in members if g in means]
            events = sum(int(by_graph[g][0].sum()) for g in names)
            base = dict(graph=title, panel=mode, group=group, graphs=len(names), events=events)
            if len(members) == 1:
                sizes = by_graph[members[0]][0]
                base.update(blocks=len(sizes), largest_block=int(sizes.max(initial=0)))
            else:
                base.update(blocks="", largest_block="")
            # Exclude graphs without events in this group from macro scores and draws.
            if names:
                per_graph = np.stack([means[g] for g in names])
                scores = per_graph.mean(axis=0)
                samples = sum(draws[g] for g in names) / len(names)
                low, high = np.quantile(samples, [0.025, 0.975], axis=-1)
            for m, metric in enumerate(METRICS):
                for k, method in enumerate(METHODS):
                    values = scores[m, k] if names else None
                    details.append(dict(**base, metric=metric, method=method,
                                        mean=values.mean() if names else "", **seed_fields(values)))
                for p, (i, j) in enumerate(PAIRS):
                    delta = per_graph[:, m, i] - per_graph[:, m, j] if names else None
                    contrasts.append(dict(
                        **base, metric=metric, comparison=f"{METHODS[i]}-{METHODS[j]}",
                        delta=delta.mean() if names else "",
                        low=low[m, p] if names else "", high=high[m, p] if names else "",
                        graphs_up=int((delta.mean(axis=1) > 0).sum()) if names else 0,
                        seed_pairs_up=int((delta > 0).sum()) if names else 0,
                        **seed_fields(delta.mean(axis=0) if names else None),
                    ))
            correct = sum(int(by_graph[g][1][:, METRICS.index("hits1"), 0, 0].sum()) for g in names)
            changes = sum((by_graph[g][2] for g in names),
                          start=np.zeros((len(METHODS) - 1, len(SEEDS), 4), np.int64))
            transitions.extend(transition_rows(base, correct, changes))
    return details, contrasts, transitions


def export() -> None:
    results = [[], [], []]
    for mode in MODES:
        data = {g: read(g, mode) for g in PUBLISHED}
        for rows, extra in zip(results, tables(mode, data), strict=True):
            rows.extend(extra)
    for stem, rows in zip(("seeds", "contrasts", "corrections"), results, strict=True):
        write_csv(OUT / f"{stem}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", nargs="*", metavar="GRAPH")
    parser.add_argument("--mode", choices=(*MODES, "both"), default="both")
    parser.add_argument("--export", action="store_true", help="Fill missing totals and export")
    parser.add_argument("--export-only", "--cached", action="store_true",
                        help="Export only from existing block totals")
    args = parser.parse_args()
    if not set(args.graphs).issubset(PUBLISHED):
        parser.error("Unknown graph")
    if (args.export or args.export_only) and (args.graphs or args.mode != "both"):
        parser.error("Export requires both panels of all graphs")
    if not args.export_only:
        for graph in args.graphs or PUBLISHED:
            modes = MODES if args.mode == "both" else (args.mode,)
            needed = tuple(m for m in modes if not args.export or not current(graph, m))
            if needed:
                result(graph, needed)
    if args.export or args.export_only:
        export()
