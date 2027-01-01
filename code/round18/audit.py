"""Check every paired rank and exported summary before releasing round 18."""

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from round16.effects import write_csv
from round16.ppr import label
from round16.protocol import PUBLISHED, load
from round16.rank import MODES, SEEDS
from round17 import METHODS as OLD_METHODS, OUT as PREVIOUS
from round18 import METHODS, OUT
from round18.report import PAIRS

GROUPS = ("all", "first", "repeat", "low", "mid", "high", "zero")
METRICS = ("mrr", "hits1", "hits10")
SHARED = tuple("full" if m == "flow_counts" else m for m in OLD_METHODS)
KEY = ("graph", "panel", "group")
SEED_FIELDS = tuple(f"seed_{s}" for s in SEEDS)


def checksum(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def index(path: Path, *fields: str) -> dict[tuple, dict]:
    table = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in fields)
            if key in table:
                raise ValueError(f"Duplicate row in {path}: {key}")
            table[key] = row
    return table


@dataclass
class Summary:
    events: int
    scores: np.ndarray  # metric, method, seed
    changes: np.ndarray  # method, seed, corrected/broken/improved/worsened


def partitions(x: np.ndarray) -> np.ndarray:
    """Recover both exhaustive partitions from the same eight disjoint cells."""
    return np.stack((x.sum((0, 1)), *x.sum(0), *x.sum(1)))


def summarize(
    ranks: np.ndarray, old: np.ndarray, group: np.ndarray, repeat: np.ndarray,
    mult: np.ndarray, width: int,
) -> dict[str, Summary]:
    """Recompute point estimates from joint histograms of PPR and model midranks."""
    n = len(mult)
    if (not n or mult.shape != (n,) or mult.dtype.kind not in "iu" or mult.min() < 1
            or group.shape != (n,) or group.dtype != np.uint8 or group.max() > 3
            or repeat.shape != (n,) or repeat.dtype != bool
            or ranks.shape != (n, len(SEEDS), len(METHODS)) or ranks.dtype != np.uint8
            or old.shape != (n, len(SEEDS), len(SHARED)) or old.dtype != np.uint8
            or not 2 <= width <= 101 or ranks.min() < 2 or ranks.max() > 2 * width):
        raise ValueError("Invalid rank, event weight or group panel")
    for k, method in enumerate(SHARED):
        if not np.array_equal(ranks[:, :, METHODS.index(method)], old[:, :, k]):
            raise ValueError(f"Changed round 17 ranks for {method}")
    ppr = ranks[:, 0, 0]
    if not np.all(ranks[:, :, 0] == ppr[:, None]) or np.any(ppr[group == 3] != width + 1):
        raise ValueError("PPR varies across seeds or has a non-tied zero-mass list")

    size = 2 * width + 1
    cells = group.astype(np.int64) * 2 + repeat
    weights = mult.astype(np.float64)
    events = partitions(np.bincount(cells, weights, minlength=8).reshape(4, 2))
    # Encode [group, repeat, PPR rank, method rank] for one method and seed.
    # The histogram size depends only on the candidate width.
    offset = (cells * size + ppr) * size
    mass = np.zeros((4, 2, len(METRICS), len(METHODS), len(SEEDS)))
    changes = np.zeros((4, 2, len(METHODS), len(SEEDS), 4), np.int64)
    rr = 2.0 / np.arange(2, size)
    for k in range(len(METHODS)):
        for s in SEEDS:
            hist = np.bincount(offset + ranks[:, s, k], weights, minlength=8 * size * size)
            joint = hist.reshape(4, 2, size, size)
            counts = joint.sum(axis=2)
            mass[:, :, 0, k, s] = counts[:, :, 2:] @ rr
            mass[:, :, 1, k, s] = counts[:, :, 2]
            mass[:, :, 2, k, s] = counts[:, :, :21].sum(-1)
            changes[:, :, k, s, 0] = joint[:, :, 3:, 2].sum(-1)
            changes[:, :, k, s, 1] = joint[:, :, 2, 3:].sum(-1)
            changes[:, :, k, s, 2] = np.tril(joint, -1).sum((-2, -1))
            changes[:, :, k, s, 3] = np.triu(joint, 1).sum((-2, -1))
    return {
        name: Summary(int(n), values / max(1, n), flips)
        for name, n, values, flips in zip(
            GROUPS, events, partitions(mass), partitions(changes), strict=True
        )
    }


def check_panel(name: str, mode: str, ref: dict) -> tuple[dict[str, Summary], dict]:
    _, rows, ids, mult = load(name)
    path = OUT / name / f"{mode}_rank2.npy"
    old = PREVIOUS / name / path.name
    group = OUT / name / f"{mode}_group.npy"
    repeat = PREVIOUS / name / "repeat.npy"
    if (len(rows) != int(ref["ppr_lists"]) or mult.sum() != int(ref["events"])
            or checksum(old) != ref["rank2_sha256"]):
        raise ValueError(f"Round 17 reference mismatch for {name} {mode}")
    data = summarize(
        np.load(path, "r"), np.load(old, "r"), np.load(group, "r"), np.load(repeat, "r"),
        mult, ids.shape[1] if mode == "original" else 101,
    )
    record = dict(
        graph=label(name), panel=mode, lists=len(rows), events=data["all"].events,
        shared_ranks_checked=len(rows) * len(SEEDS) * len(SHARED),
        **{g + "_events": data[g].events for g in GROUPS[1:]},
        candidates_sha256=ref["candidates_sha256"], round17_rank2_sha256=ref["rank2_sha256"],
        rank2_sha256=checksum(path), group_sha256=checksum(group), repeat_sha256=checksum(repeat),
    )
    return data, record


def check_values(row: dict, fields: tuple, expected: tuple) -> None:
    for field, value in zip(fields, expected, strict=True):
        if value is None:
            valid = row[field] == ""
        else:
            valid = abs(float(row[field]) - value) <= 1e-10
        if not valid:
            raise ValueError(f"Unexpected {field}, expected {value} in {row}")


def check_seeds(row: dict, field: str, values: np.ndarray | None) -> None:
    fields = (field, "sd", *SEED_FIELDS)
    expected = ((None,) * len(fields) if values is None
                else (values.mean(), values.std(ddof=1), *values))
    check_values(row, fields, expected)


def check_previous(scores: dict) -> None:
    old = index(PREVIOUS / "seeds.csv", *KEY, "metric", "method")
    fields = ("graphs", "events", "mean", "sd", *SEED_FIELDS)
    for key, row in scores.items():
        if key[2] in GROUPS[:3] and key[-1] in SHARED:
            match = old.pop((*key[:-1], OLD_METHODS[SHARED.index(key[-1])]))
            check_values(row, fields, tuple(float(match[k]) if match[k] else None for k in fields))
    if old:
        raise ValueError("Missing round 17 comparisons")


def check_group(
    key: tuple, members: list[Summary], scores: dict, pairs: dict, flips: dict,
) -> None:
    active = [m for m in members if m.events]
    n = sum(m.events for m in active)

    def take(table: dict, *suffix: str) -> dict:
        row = table.pop((*key, *suffix))
        check_values(row, ("events", "graphs"), (n, len(active)))
        return row

    if active:
        per_graph = np.stack([m.scores for m in active])
        means = per_graph.mean(0)
    for m, metric in enumerate(METRICS):
        for k, method in enumerate(METHODS):
            row = take(scores, metric, method)
            check_seeds(row, "mean", means[m, k] if active else None)
        for i, j in PAIRS:
            row = take(pairs, metric, f"{METHODS[i]}-{METHODS[j]}")
            check_seeds(row, "delta", means[m, i] - means[m, j] if active else None)
            if not active:
                check_values(row, ("low", "high", "graphs_up", "seed_pairs_up"), (None, None, 0, 0))
                continue
            if not -1 <= float(row["low"]) <= float(row["high"]) <= 1:
                raise ValueError(f"Invalid interval in {row}")
            diff = per_graph[:, m, i] - per_graph[:, m, j]
            # Different summation orders can flip the sign of numerical ties.
            for field, v in (("graphs_up", diff.mean(1)), ("seed_pairs_up", diff)):
                bounds = np.count_nonzero(v > 1e-10), np.count_nonzero(v > -1e-10)
                if not bounds[0] <= int(row[field]) <= bounds[1]:
                    raise ValueError(f"Invalid {field} in {row}")

    correct = sum(round(m.events * m.scores[1, 0, 0]) for m in active)
    wrong = n - correct
    changes = np.sum([m.changes for m in members], axis=0)
    fields = ("ppr_correct", "ppr_wrong", "corrected", "broken", "net", "improved",
              "worsened", "same", "corrected_rate", "broken_rate")
    for k, method in enumerate(METHODS[1:], 1):
        fixed, lost, up, down = changes[k].T
        # Subtract integer counts before averaging to avoid large cancellation errors.
        counts = np.column_stack((fixed, lost, fixed - lost, up, down, n - up - down))
        for s in (*SEEDS, "mean"):
            row = take(flips, method, str(s))
            values = counts.mean(0) if s == "mean" else counts[s]
            check_values(row, fields, (
                correct, wrong, *values,
                values[0] / wrong if wrong else None, values[1] / correct if correct else None,
            ))


def audit() -> None:
    scores = index(OUT / "seeds.csv", *KEY, "metric", "method")
    pairs = index(OUT / "contrasts.csv", *KEY, "metric", "comparison")
    flips = index(OUT / "corrections.csv", *KEY, "method", "seed")
    check_previous(scores)
    refs = index(PREVIOUS / "audit.csv", "graph", "panel")
    records = []
    groups = {label(g): (g,) for g in PUBLISHED}
    groups["all14"] = tuple(PUBLISHED)
    groups["without_taobao"] = tuple(g for g in PUBLISHED if g != "Taobao")
    for mode in MODES:
        data = {}
        for name in PUBLISHED:
            data[name], record = check_panel(name, mode, refs.pop((label(name), mode)))
            records.append(record)
            print(name, mode, "checked", record["shared_ranks_checked"], "shared ranks", flush=True)
        for title, members in groups.items():
            for group in GROUPS:
                check_group((title, mode, group), [data[g][group] for g in members],
                            scores, pairs, flips)
    if scores or pairs or flips or refs:
        raise ValueError("Unexpected result rows")
    write_csv(OUT / "audit.csv", records)


def package() -> None:
    source = Path(__file__).resolve().parent
    files = {p.name: p for p in sorted(OUT.glob("*.csv"))}
    files.update({"README.md": source / "README.md", "PLAN.md": source / "PLAN.md",
                  "ROUND18.md": source.parent / "ROUND18.md"})
    # Published reports use relative image links inside the bundle.
    for name in ("ROUND18.md", "ROUND18.pdf"):
        if (OUT / name).is_file():
            files[name] = OUT / name
    for image in sorted((OUT / "figures").glob("*")):
        if image.suffix in (".pdf", ".png"):
            files["figures/" + image.name] = image
    hashes = {name: checksum(path) for name, path in files.items()}
    manifest = "".join(f"{digest}  {name}\n" for name, digest in hashes.items()).encode()
    dest = OUT / "round18-results.zip"
    tmp = dest.with_suffix(".tmp.zip")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for name, path in files.items():
            z.write(path, name)
        z.writestr("SHA256SUMS", manifest)
    with ZipFile(tmp) as z:
        if z.read("SHA256SUMS") != manifest or any(
            sha256(z.read(name)).hexdigest() != value for name, value in hashes.items()
        ):
            raise ValueError("Corrupt round 18 result archive")
    tmp.replace(dest)
    print("Verified", dest, checksum(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", action="store_true", help="Bundle CSVs, reports and figures")
    args = parser.parse_args()
    audit()
    if args.package:
        package()
