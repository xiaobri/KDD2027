"""Apply the Round 17 paired bootstrap to its four references and both baseline rounds."""
import argparse
import json
from pathlib import Path

import numpy as np

from round16.effects import blocks, write_csv
from round16.ppr import label
from round16.protocol import OUT as PANELS, PUBLISHED, digest, load
from round17 import METHODS as FROZEN, OUT as PREVIOUS
from round19 import report as old
from round19.report import MODES, SEEDS, METRICS, BASELINES, checksum, read_index
from round20 import OUT, ROUND19

PRIOR = tuple("r19_" + m for m in BASELINES)
ALL = FROZEN + PRIOR + BASELINES


def coverage(required: tuple) -> tuple[list, list]:
    graphs, rows = [], []
    for name in PUBLISHED:
        states = []
        for m in BASELINES:
            root = OUT / name / m
            files = {p: [s for s in SEEDS if (root / f"{p}_rank2_{s}.npy").exists()]
                     for p in MODES}
            ready = [s for s in SEEDS if (root / f"done_{s}.json").is_file()
                     and all(s in files[p] for p in MODES)]
            states.append(dict(graph=label(name), method=m,
                               **{f"{p}_seeds": ' '.join(map(str, files[p])) for p in MODES},
                               paired_seeds=' '.join(map(str, ready)), complete=len(ready)==len(SEEDS)))
        include = all(s['complete'] for s in states if s['method'] in required)
        if include:
            graphs.append(name)
        rows.extend(dict(s, included=include and s['method'] in required) for s in states)
    return graphs, rows


def ranked(name: str, method: str, mode: str, seed: int, ref: dict, lists: int,
           width: int) -> tuple[np.ndarray, str]:
    prior = method.startswith('r19_')
    model = method.removeprefix('r19_')
    folder = (ROUND19 if prior else OUT) / name / model
    mark = json.loads((folder / f'done_{seed}.json').read_text())
    meta = mark if prior else mark['meta']
    saved = mark["panels"][mode]
    path = folder / f'{mode}_rank2_{seed}.npy'
    key = checksum(path)
    if (meta['smoke'] or (meta["name"], meta["method"], meta["seed"]) != (name, model, seed)
            or saved["ranked"] != lists or saved["lists"] != lists or saved["width"] != width
            or saved["rank2_sha256"] != key
            or saved["rows_sha256"] != ref["rows_sha256"]
            or saved["candidates_sha256"] != ref["candidates_sha256"]):
        raise ValueError(f"Changed test file {path}")
    return np.load(path, "r"), key


def result(name: str, extra: tuple, frozen: dict) -> tuple[dict, list]:
    events, rows, original, mult = load(name)
    dates = blocks(name, events[rows, 2])
    repeat = np.load(PREVIOUS / name / "repeat.npy", "r")
    history, ids = digest(events), digest(rows)
    data, audit = {}, []
    for mode in MODES:
        candidates = (original if mode == 'original' else np.load(
            PANELS / name / 'uniform_ids.npy', 'r'))
        ref = frozen[label(name), mode]
        path = PREVIOUS / name / f"{mode}_rank2.npy"
        if ((history, ids, digest(candidates), checksum(path)) !=
                tuple(ref[k] for k in ("history_sha256", "rows_sha256", "candidates_sha256",
                                      "rank2_sha256")) or int(ref["events"]) != mult.sum()
                or not np.array_equal(candidates[:, 0], original[:, 0])):
            raise ValueError(f"Frozen panel mismatch {name}/{mode}")
        width = candidates.shape[1]
        files = [[ranked(name, m, mode, s, ref, len(rows), width) for s in SEEDS] for m in extra]
        data[mode] = old.totals(np.load(path, 'r'), [[x for x, _ in r] for r in files],
                                mult, dates, repeat, width)
        means = data[mode].mass.sum(axis=(0, 1)) / mult.sum()
        for i, method in enumerate(extra):
            for seed, (r, key) in enumerate(files[i]):
                hist = np.bincount(r, weights=mult, minlength=width*2+1)
                values = np.array([(hist[2:]*2/np.arange(2, len(hist))).sum(),
                                   hist[2], hist[:21].sum()])/mult.sum()
                np.testing.assert_allclose(values, means[:, len(FROZEN)+i, seed], rtol=0, atol=1e-11)
                audit.append(dict(graph=label(name), panel=mode, method=method, seed=seed,
                                  lists=len(rows), events=int(mult.sum()), negatives=width-1,
                                  **dict(zip(METRICS, values, strict=True)), history_sha256=history,
                                  rows_sha256=ids, candidates_sha256=ref['candidates_sha256'],
                                  rank2_sha256=key))
    return data, audit


def verify_prior(output: dict, partial: bool) -> None:
    old.verify_frozen(output["seeds"], output["contrasts"], partial)
    for stem, field in (("seeds", "method"), ("contrasts", "comparison")):
        keys = ("graph", "panel", "group", "metric", field)
        prev = read_index(ROUND19 / f"{stem}.csv", keys)
        n = 0
        for row in output[stem]:
            if partial and row["graph"] in ("completed", "without_taobao"):
                continue
            if set(row[field].split("-")).intersection(BASELINES):
                continue
            baseline = dict(row, **{field: row[field].replace("r19_", "")})
            original = prev[tuple(baseline[k] for k in keys)]
            for k, v in baseline.items():
                if k in keys:
                    continue
                if v == "" or original[k] == "":
                    same = v == original[k]
                else:
                    same = abs(float(v) - float(original[k])) < 1e-11
                if not same:
                    raise ValueError(f"Round 19 mismatch {k} for {row}")
            n += 1
        if not partial and len(prev) != n:
            raise ValueError(f"Missing Round 19 {stem}")
        print("Round 19", stem, n, "verified", flush=True)


def export(partial: str | None = None) -> Path:
    required = BASELINES if partial in (None, "joint") else (partial,)
    if not set(required) <= set(BASELINES):
        raise ValueError(partial)
    target = OUT / "partial" / partial if partial else OUT
    target.mkdir(exist_ok=True, parents=True)
    graphs, status = coverage(required)
    write_csv(target / 'coverage.csv', status)
    if not graphs or (partial is None and len(graphs) != len(PUBLISHED)):
        raise ValueError(f"Only {len(graphs)} graphs complete")
    reference = read_index(PREVIOUS / 'audit.csv', ('graph', 'panel'))
    extra = PRIOR + required
    data, audit = {}, []
    for name in graphs:
        data[name], records = result(name, extra, reference)
        audit.extend(records)
        print(name, len(records), "files verified", flush=True)
    output = {"seeds": [], "contrasts": [], "corrections": []}
    for p in MODES:
        values = old.tables(p, {g: data[g][p] for g in graphs}, FROZEN + extra)
        for rows, new in zip(output.values(), values, strict=True):
            for r in new:
                if not partial and r['graph'] == 'completed':
                    r['graph'] = 'all14'
                rows.append(r)
    verify_prior(output, partial is not None)
    for key, rows in dict(output, audit=audit).items():
        write_csv(target / f'{key}.csv', rows)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", choices=(*BASELINES, "joint"))
    print(export(parser.parse_args().partial))
