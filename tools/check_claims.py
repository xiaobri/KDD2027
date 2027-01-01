"""Check the manuscript's denominators against subgroup masses, never rounded rates."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def equal(x, y) -> None:
    np.testing.assert_allclose(x, y, atol=2e-11, rtol=0)


def check(base: Path) -> None:
    groups = pd.read_csv(base / 'final/groups.csv').set_index(['graph', 'panel', 'group', 'method'])
    scores = pd.read_csv(base / 'final/scores.csv').set_index(['graph', 'panel', 'method'])
    recovery = pd.read_csv(base / 'final/recovery.csv').set_index(['graph', 'panel', 'method'])
    audits = pd.read_csv(base / 'final/audit.csv')
    assert audits.graph.nunique() == len(audits) == 14
    assert audits.queries.sum() == 16838707 and audits.events.sum() == 22190087
    assert audits.period.sum() == 1606705 and audits.heldout.sum() == 26862
    assert audits.duplicates.sum() == 55183 and audits.cpu_ranks.sum() == 448000
    assert audits.geometry.sum() == 17920 and audits.permutation_max.max() < 2e-14
    panels = ['original', 'uniform', 'period']
    for panel in panels:
        for graph in ['all14', *audits.graph]:
            def group(name, method='A10'):
                return groups.loc[graph, panel, name, method]
            miss = group('neither')
            dom = group('dominated')
            no_mix = group('blocked')
            feasible = group('mixable')
            rec = recovery.loc[graph, panel, 'A10']
            equal(miss.share, dom.share + group('hull').share + feasible.share)
            equal(no_mix.share, dom.share + group('hull').share)
            equal(rec.scalar_on_miss, feasible.share / miss.share)
            equal(rec.model_on_miss, miss.hit_mass / miss.share)
            equal(rec.scalar_overall, 1 - no_mix.share)
            for method in ('ppr','sum8','fixed'):
                equal(group('blocked',method).hit_mass, 0.)
            for method in ('A9','A10','fixed','refit','tight'):
                equal(group('all',method).rr_mass, scores.loc[graph,panel,method].mrr)
                equal(group('neither',method).hit_mass,
                      group('blocked',method).hit_mass + group('mixable',method).hit_mass)
            if graph == 'all14':
                delta = scores.loc[graph,panel,'A10'].mrr - scores.loc[graph,panel,'A9'].mrr
                fraction = (no_mix.rr_mass - group('blocked','A9').rr_mass) / delta
                print(f'{panel} joint miss {miss.share:.2%}, scalar {rec.scalar_on_miss:.2%}, '
                      f'monotone {1-dom.share/miss.share:.2%}, recovered {rec.model_on_miss:.2%}, '
                      f'dominated among recoveries {dom.hit_mass/miss.hit_mass:.2%}, '
                      f'infeasible share of net gain {fraction:.2%}')
                if panel == 'uniform':
                    assert f'{fraction:.2%}' == '93.54%'
                    assert f'{dom.hit_mass/miss.hit_mass:.2%}' == '66.07%'
                    assert f'{dom.share/miss.share:.2%}' == '93.45%'
    cases = pd.read_csv(base / 'final/cases.csv')
    sample = cases.query('graph=="LastFM" and panel=="original"').iloc[0]
    assert sample.p0 < sample.p1 and sample.q0 < sample.q1
    equal(sample.without + sample.protected + sample.routes, sample.margin)
    assert sample.a10 == 1 and sample.a9 == 2
    print('Checks passed for the joint-miss partition and the LastFM illustration.')


if __name__ == '__main__':
    check(Path(sys.argv[1]))
