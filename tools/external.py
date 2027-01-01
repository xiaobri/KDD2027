"""Recompute external baselines on the frozen test candidate lists."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(runs: Path, dest: Path) -> None:
    graphs = pd.read_csv(runs / 'round39/prior/graphs.csv')
    main = pd.read_csv(runs / 'round39/final/scores.csv').set_index(['graph', 'panel', 'method'])
    short = pd.read_csv(runs / 'round19/seeds.csv')
    short = short[(short.group == 'all') & (short.metric == 'mrr')]
    short = short.set_index(['graph', 'panel', 'method'])
    audit = pd.read_csv(runs / 'round17/audit.csv').set_index(['graph','panel'])
    assert not graphs.graph.duplicated().any()
    rows = []
    for graph in graphs.itertuples():
        code = graph.code
        base = runs / 'round7' / code
        path = base / 'test_mult.npy'
        w = np.load(path, 'r') if graph.lists != graph.events else np.ones(graph.lists, dtype='i4')
        assert w.sum() == graph.events
        for panel in ('original', 'uniform'):
            for s in range(5):
                x = f'seed_{s}'
                assert abs(main.loc[(graph.graph, panel, 'A10'), f'mrr_{s}'] -
                           short.loc[(graph.graph, panel, 'flow_counts'), x]) < 1e-10
            hashes = set()
            for method in ('craft', 'craft_r', 'dygformer'):
                folder = runs / 'round20' / code / method
                for s in range(5):
                    rec = dict(graph=graph.graph, panel=panel, method=method, seed=s,
                               fixed_budget=short.loc[(graph.graph, panel, method), f'seed_{s}'])
                    f = folder / f'done_{s}.json'
                    if f.exists():
                        model = json.loads(f.read_text())
                        meta = model['meta']
                        assert (meta['name'], meta['method'], meta['seed']) == (code, method, s)
                        assert not meta['smoke']
                        result = model['panels'][panel]
                        hashes.add((result['candidates_sha256'], result['rows_sha256']))
                        rank = np.load(folder / f'{panel}_rank2_{s}.npy', 'r')
                        assert rank.shape == w.shape and len(rank) == result['ranked']
                        assert digest(folder / f"{panel}_rank2_{s}.npy") == result['rank2_sha256']
                        assert rank.min() >= 2 and rank.max() <= 2 * result['width']
                        rec.update(validation_selected=np.average(2. / rank, weights=w),
                                   epoch=model['chosen']['epoch'], epochs=len(model['metrics']),
                                   criterion=meta['cfg']['criterion'], patience=meta['cfg']['patience'])
                    rows.append(rec)
            ref = audit.loc[graph.graph, panel]
            assert hashes == {(ref.candidates_sha256, ref.rows_sha256)}
        print(graph.graph, 'checked', flush=True)
    df = pd.DataFrame(rows)
    assert len(df) == 420
    df.to_csv(dest, index=False, float_format='%.13g')
    print(df.groupby(['method', 'panel']).validation_selected.agg(['size','count','mean']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    export(args.runs, args.dest)
