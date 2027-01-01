"""Compare frozen round 17 predictions with complete five-seed baseline panels."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from round10.stability import DRAWS
from round15.extension import NAMES
from round15.flow import GRAPHS
from round16.effects import blocks, write_csv
from round16.ppr import label
from round16.protocol import OUT as PANELS, PUBLISHED, digest, load
from round16.rank import MODES, SEEDS
from round17 import METHODS as FROZEN, OUT as PREVIOUS
from round17.report import GROUPS, METRICS, Totals, seed_fields

OUT = PREVIOUS.parent / "round19"
BASELINES = ("craft", "craft_r", "dygformer")
METHODS = FROZEN + BASELINES
CHUNK = 32768


def rank_path(name: str, method: str, panel: str, seed: int) -> Path:
    return OUT / name / method / f"{panel}_rank2_{seed}.npy"


def marker(name: str, method: str, seed: int) -> Path:
    return OUT / name / method / f"done_{seed}.json"


def coverage(methods: tuple[str, ...]) -> tuple[tuple[str, ...], list[dict]]:
    """Use the same set of graphs for every method, panel and seed in a report."""
    graphs, rows = [], []
    for name in PUBLISHED:
        status = []
        for method in methods:
            present = {
                panel: [s for s in SEEDS if rank_path(name, method, panel, s).is_file()]
                for panel in MODES
            }
            done = [s for s in SEEDS if marker(name, method, s).is_file()]
            paired = [s for s in done if all(s in present[p] for p in MODES)]
            status.append(dict(
                graph=label(name), method=method,
                **{f"{p}_seeds": " ".join(map(str, seeds)) for p, seeds in present.items()},
                done_seeds=" ".join(map(str, done)),
                paired_seeds=" ".join(map(str, paired)), complete=len(paired) == len(SEEDS),
            ))
        include = all(r["complete"] for r in status)
        if include:
            graphs.append(name)
        rows.extend(dict(r, included=include) for r in status)
    return tuple(graphs), rows


def pairs(methods: tuple[str, ...]) -> tuple[tuple[int, int], ...]:
    """Retain round 17 signs and use reference minus baseline for new comparisons."""
    return tuple(
        (j, i) if j < len(FROZEN) <= i else (i, j)
        for i in range(1, len(methods)) for j in range(i)
    )


def totals(
    reference: np.ndarray, extra: list[list[np.ndarray]], mult: np.ndarray,
    dates: np.ndarray, repeat: np.ndarray, width: int,
) -> Totals:
    """Combine memory-mapped rank files in chunks, retaining TGB event weights."""
    if (
        mult.ndim != 1 or not len(mult) or mult.dtype.kind not in "iu" or np.any(mult < 1)
        or dates.shape != mult.shape or np.any(dates[1:] < dates[:-1])
        or repeat.shape != mult.shape or repeat.dtype != bool or not 2 <= width <= 101
        or reference.shape != (len(mult), len(SEEDS), len(FROZEN)) or reference.dtype != np.uint8
        or not extra or any(len(files) != len(SEEDS) for files in extra)
        or any(r.shape != mult.shape or r.dtype != np.uint8 for files in extra for r in files)
    ):
        raise ValueError("Invalid or incomplete rank panel")
    bins = dates[np.r_[True, dates[1:] != dates[:-1]]]
    k = len(FROZEN) + len(extra)
    counts = np.zeros((2, len(bins)), np.int64)
    mass = np.zeros((*counts.shape, len(METRICS), k, len(SEEDS)))
    changes = np.zeros((2, k - 1, len(SEEDS), 4), np.int64)
    for start in range(0, len(mult), CHUNK):
        sl = slice(start, start + CHUNK)
        panel = np.empty((len(mult[sl]), len(SEEDS), k), np.uint8)
        panel[:, :, :len(FROZEN)] = reference[sl]
        for j, files in enumerate(extra, len(FROZEN)):
            for s, ranks in enumerate(files):
                panel[:, s, j] = ranks[sl]
        if (panel.min() < 2 or panel.max() > 2 * width
                or not np.all(panel[:, :, 0] == panel[:, :1, 0])):
            raise ValueError("Invalid doubled ranks or varying PPR across seeds")
        for g, take in enumerate((~repeat[sl], repeat[sl])):
            if not take.any():
                continue
            t = dates[sl][take]
            offsets = np.r_[0, np.flatnonzero(t[1:] != t[:-1]) + 1]
            idx = np.searchsorted(bins, t[offsets])
            w = mult[sl][take].astype(np.int64)
            counts[g, idx] += np.add.reduceat(w, offsets)
            r = panel[take].transpose(0, 2, 1)
            for m, v in enumerate((2. / r, r == 2, r <= 20)):
                mass[g, idx, m] += np.add.reduceat(v * w[:, None, None], offsets, axis=0)
            p, other = r[:, :1], r[:, 1:]
            for i, flag in enumerate(((p > 2) & (other == 2), (p == 2) & (other > 2),
                                      other < p, other > p)):
                changes[g, :, :, i] += (flag * w[:, None, None]).sum(axis=0)
    if counts.sum() != mult.sum():
        raise ValueError("Lost events during aggregation")
    return Totals(counts, mass, changes)


def checksum(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_index(path: Path, keys: tuple[str, ...]) -> dict:
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {tuple(r[k] for k in keys): r for r in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate rows in {path}")
    return index


def completion(name: str, method: str, seed: int) -> dict:
    path = marker(name, method, seed)
    info = json.loads(path.read_text())
    if ((info.get("name"), info.get("method"), info.get("seed")) != (name, method, seed)
            or not isinstance(info.get("panels"), dict)
            or any(not isinstance(info["panels"].get(p), dict) for p in MODES)):
        raise ValueError(f"Invalid completion record {path}")
    return info["panels"]


def result(name: str, baselines: tuple[str, ...], frozen: dict) -> tuple[dict, list[dict]]:
    """Validate both candidate and reference fingerprints, then audit each new seed."""
    events, rows, original, mult = load(name)
    dates = blocks(name, events[rows, 2])
    previous = PREVIOUS / name
    repeat = np.load(previous / "repeat.npy", "r")
    history_hash, rows_hash = digest(events), digest(rows)
    records = {(m, s): completion(name, m, s) for m in baselines for s in SEEDS}
    stats, audit = {}, []
    for panel in MODES:
        ids = original if panel == "original" else np.load(PANELS / name / "uniform_ids.npy", "r")
        width = original.shape[1] if panel == "original" else 101
        path = previous / f"{panel}_rank2.npy"
        ref = frozen[label(name), panel]
        if (ids.shape != (len(rows), width) or ids.dtype != np.int32
                or not np.array_equal(ids[:, 0], original[:, 0])
                or int(ref["events"]) != mult.sum() or int(ref["ppr_lists"]) != len(rows)
                or history_hash != ref["history_sha256"] or rows_hash != ref["rows_sha256"]
                or digest(ids) != ref["candidates_sha256"] or checksum(path) != ref["rank2_sha256"]):
            raise ValueError(f"Round 17 fingerprint mismatch for {name}/{panel}")
        files = [[rank_path(name, method, panel, seed) for seed in SEEDS] for method in baselines]
        extra = [[np.load(f, "r") for f in group] for group in files]
        t = totals(np.load(path, "r"), extra, mult, dates, repeat, width)
        stats[panel] = t
        # Independently check scores from a histogram of midranks for each new file.
        scores = t.mass.sum(axis=(0, 1)) / mult.sum()
        for i, method in enumerate(baselines):
            for s, r in enumerate(extra[i]):
                rank_hash = checksum(files[i][s])
                saved = records[method, s][panel]
                if (saved.get("rank2_sha256") != rank_hash
                        or saved.get("candidates_sha256") != ref["candidates_sha256"]):
                    raise ValueError(f"Rank or candidate hash mismatch for {files[i][s]}")
                hist = np.bincount(r, weights=mult, minlength=2 * width + 1)
                values = np.array([(hist[2:] * (2. / np.arange(2, len(hist)))).sum(),
                                   hist[2], hist[:21].sum()]) / mult.sum()
                np.testing.assert_allclose(values, scores[:, i + len(FROZEN), s], rtol=0, atol=1e-11)
                audit.append(dict(
                    graph=label(name), panel=panel, method=method, seed=s, lists=len(rows),
                    events=int(mult.sum()), negatives=width - 1,
                    **dict(zip(METRICS, values, strict=True)), history_sha256=history_hash,
                    rows_sha256=rows_hash, candidates_sha256=ref["candidates_sha256"],
                    round17_rank2_sha256=ref["rank2_sha256"], rank2_sha256=rank_hash,
                ))
    return stats, audit


def paired_draws(name: str, mass: np.ndarray, counts: np.ndarray,
                 comparisons: tuple[tuple[int, int], ...]) -> np.ndarray:
    """Cross one seed draw with one nonempty time-block draw, shared by all methods."""
    graph = (*GRAPHS, *NAMES).index(name)
    n, b = len(SEEDS), len(counts)
    seeds = np.random.default_rng(1717 + graph).integers(n, size=(DRAWS, n))
    rng = np.random.default_rng(717 + graph)
    x = np.ascontiguousarray(mass.transpose(1, 2, 3, 0))
    scores = np.empty((*x.shape[:2], DRAWS))
    for start in range(0, DRAWS, 256):
        sl = slice(start, start + 256)
        fit = seeds[sl]
        idx = np.arange(len(fit))[:, None]
        sampled = rng.integers(b, size=(len(fit), b)) + idx * b
        freq = np.bincount(sampled.ravel(), minlength=len(fit) * b).reshape(-1, b).astype(float)
        sums = (x.reshape(-1, b) @ freq.T).reshape(*x.shape[:3], len(fit))
        scores[..., sl] = sums[..., fit, idx].mean(-1) / (freq @ counts)
    return np.stack([scores[:, i] - scores[:, j] for i, j in comparisons], axis=1)


def transition_rows(base: dict, correct: int, changes: np.ndarray,
                    methods: tuple[str, ...]) -> list[dict]:
    wrong = base["events"] - correct
    rows = []
    for method, values in zip(methods[1:], changes, strict=True):
        corrected, broken, improved, worsened = values.T
        same = base["events"] - improved - worsened
        if (np.any(same < 0) or np.any(corrected > np.minimum(improved, wrong))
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


def tables(
    panel: str, data: dict[str, Totals], methods: tuple[str, ...],
) -> tuple[list[dict], list[dict], list[dict]]:
    details, contrasts, transitions = [], [], []
    comparisons = pairs(methods)
    groups = {label(g): (g,) for g in data}
    groups["all14" if methods == METHODS else "completed"] = tuple(data)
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
            draws[name] = paired_draws(name, mass, counts, comparisons)
        for title, members in groups.items():
            names = [g for g in members if g in means]
            events = sum(int(by_graph[g][0].sum()) for g in names)
            base = dict(graph=title, panel=panel, group=group, graphs=len(names), events=events)
            if title in ("all14", "completed", "without_taobao"):
                base.update(blocks="", largest_block="")
            else:
                sizes = by_graph[members[0]][0]
                base.update(blocks=len(sizes), largest_block=int(sizes.max(initial=0)))
            if names:
                per_graph = np.stack([means[g] for g in names])
                scores = per_graph.mean(axis=0)
                samples = sum(draws[g] for g in names) / len(names)
                low, high = np.quantile(samples, [0.025, 0.975], axis=-1)
            for m, metric in enumerate(METRICS):
                for k, method in enumerate(methods):
                    values = scores[m, k] if names else None
                    details.append(dict(**base, metric=metric, method=method,
                                        mean=values.mean() if names else "", **seed_fields(values)))
                for p, (i, j) in enumerate(comparisons):
                    delta = per_graph[:, m, i] - per_graph[:, m, j] if names else None
                    contrasts.append(dict(
                        **base, metric=metric, comparison=f"{methods[i]}-{methods[j]}",
                        delta=delta.mean() if names else "",
                        low=low[m, p] if names else "", high=high[m, p] if names else "",
                        graphs_up=int((delta.mean(axis=1) > 0).sum()) if names else 0,
                        seed_pairs_up=int((delta > 0).sum()) if names else 0,
                        **seed_fields(delta.mean(axis=0) if names else None),
                    ))
            correct = sum(int(by_graph[g][1][:, METRICS.index("hits1"), 0, 0].sum()) for g in names)
            changes = sum((by_graph[g][2] for g in names),
                          start=np.zeros((len(methods) - 1, len(SEEDS), 4), np.int64))
            transitions.extend(transition_rows(base, correct, changes, methods))
    return details, contrasts, transitions


def verify_frozen(scores: list[dict], contrasts: list[dict], partial: bool) -> None:
    """Reproduce existing graph/seed metrics and all six round 17 paired intervals."""
    for stem, rows, field in (("seeds", scores, "method"), ("contrasts", contrasts, "comparison")):
        keys = ("graph", "panel", "group", "metric", field)
        reference = read_index(PREVIOUS / f"{stem}.csv", keys)
        for row in rows:
            if partial and row["graph"] in ("completed", "without_taobao"):
                continue
            if not set(row[field].split("-")).issubset(FROZEN):
                continue
            ref = reference[tuple(row[k] for k in keys)]
            for k, value in row.items():
                if k in keys:
                    continue
                if value == "" or ref[k] == "":
                    valid = value == ref[k]
                else:
                    valid = abs(float(value) - float(ref[k])) < 1e-11
                if not valid:
                    raise ValueError(f"Round 17 mismatch in {k} for {row}")


def export(partial: str | None = None) -> Path:
    if partial is not None and partial not in BASELINES:
        raise ValueError("Unknown baseline")
    baselines = BASELINES if partial is None else (partial,)
    target = OUT if partial is None else OUT / "partial" / partial
    graphs, progress = coverage(baselines)
    target.mkdir(parents=True, exist_ok=True)
    write_csv(target / "coverage.csv", progress)
    if not graphs or (partial is None and len(graphs) != len(PUBLISHED)):
        raise ValueError(
            f"Insufficient complete panels ({len(graphs)} graphs), see {target / 'coverage.csv'}"
        )
    frozen = read_index(PREVIOUS / "audit.csv", ("graph", "panel"))
    data, audit = {}, []
    for name in graphs:
        stats, records = result(name, baselines, frozen)
        data[name] = stats
        audit.extend(records)
        print(name, "verified", len(records), "rank files", flush=True)
    output = {"seeds": [], "contrasts": [], "corrections": []}
    for panel in MODES:
        by_graph = {g: data[g][panel] for g in graphs}
        values = tables(panel, by_graph, FROZEN + baselines)
        for rows, extra in zip(output.values(), values, strict=True):
            rows.extend(extra)
    verify_frozen(output["seeds"], output["contrasts"], partial is not None)
    for stem, rows in {**output, "audit": audit}.items():
        write_csv(target / f"{stem}.csv", rows)
    print("Reported", len(graphs), "graphs in", target, flush=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Export all complete results (default)")
    parser.add_argument("--partial", choices=BASELINES,
                        help="Compare one baseline with the four references on jointly complete graphs")
    args = parser.parse_args()
    export(args.partial)
