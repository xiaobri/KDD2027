"""Post-hoc decomposition. Each graph has total mass 1 before conditioning."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / 'final'
METHODS = ['fixed', 'A9', 'A10', 'refit', 'tight']
PANELS = ['original', 'uniform', 'period']


def compute() -> None:
    records, contrasts = [], []
    groups = pd.read_csv(ROOT / 'groups.csv')
    labels = pd.read_csv(ROOT / 'audit.csv').graph.to_list()
    assert len(set(labels)) == 14
    draws = np.random.default_rng(3927).integers(14, size=(10000, 14))
    for panel in PANELS:
        g = groups[groups.panel == panel].set_index(['group', 'method', 'graph']).sort_index()

        def values(group, method, metric):
            return g.loc[(group, method), metric].reindex(labels).to_numpy()

        def share(group):
            return values(group, 'A10', 'share')

        miss, feasible, blocked = map(share, ['neither', 'mixable', 'blocked'])
        np.testing.assert_allclose(miss, feasible + blocked, atol=1e-11, rtol=0)
        assert np.all(feasible > 0) and np.all(blocked > 0)
        for method in METHODS:
            hit = values('neither', method, 'hit_mass')
            ordinary = values('all', method, 'hit_mass')
            assert np.all(hit <= miss + 1e-11)
            if method == 'fixed':
                assert np.all(hit <= feasible + 1e-11)
            for i, graph in enumerate(labels + ['all14']):
                def at(a):
                    return a[i] if i < 14 else a.mean()
                records.append(dict(panel=panel, graph=graph, method=method, both_miss=at(miss),
                                    blocked=at(blocked), scalar_on_miss=at(feasible) / at(miss),
                                    model_on_miss=at(hit) / at(miss), factor=at(hit) / at(feasible),
                                    excess_mass=at(hit - feasible),
                                    scalar_overall=1 - at(blocked), model_overall=at(ordinary)))
            v = hit - feasible
            target = values('blocked', 'A10', 'rr_mass') - values('blocked', method, 'rr_mass')
            for metric, x in [('model_minus_scalar_miss_h1_mass', v), ('A10_minus_model_blocked_mrr_mass', target)]:
                ci = np.quantile(x[draws].mean(1), [.025, .975])
                contrasts.append(dict(panel=panel, method=method, metric=metric, delta=x.mean(),
                                      wins=(x > 1e-12).sum(), graph_lo=ci[0], graph_hi=ci[1],
                                      no_taobao=np.delete(x, labels.index('Taobao')).mean()))
    for f, rows in [('recovery', records), ('recovery_contrasts', contrasts)]:
        pd.DataFrame(rows).to_csv(ROOT / (f + '.csv'), index=False, float_format='%.13g')


if __name__ == '__main__':
    compute()
