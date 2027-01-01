"""Build the paper's numeric exhibits from the released tables."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from comparison import check_guide, compare, paper_rows


def generate(root: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    def read(name):
        return pd.read_csv(root / 'final' / (name + '.csv'))
    def emit(file, rows):
        text = '\n'.join(' & '.join(map(str, row)) + r' \\' for row in rows)
        (dest / (file + '.tex')).write_text(text + '\n')
    panels = ['original', 'uniform', 'period']
    titles = ['Original', 'Uniform', 'Earlier']
    scores = read('scores').set_index(['graph', 'panel', 'method'])
    groups = read('groups').set_index(['graph', 'panel', 'group', 'method'])
    recovery = read('recovery').set_index(['graph', 'panel', 'method'])
    differences = read('contrasts').set_index(['panel', 'method', 'ref', 'metric'])
    graphs = sorted(read('audit').graph)
    external = pd.read_csv(root / 'external.csv')
    assert len(graphs) == 14 and len(external) == 420
    counts = external.groupby(['graph', 'panel', 'method']).validation_selected.count()
    assert counts.isin([0, 5]).all()
    shared = [g for g in graphs if counts.loc[g].min() == 5]
    assert set(graphs) - set(shared) == {'tgbl-flight'}
    ext = external.groupby(['graph', 'panel', 'method']).validation_selected.mean()
    def mean(g, p, m):
        if m in ('craft', 'craft_r', 'dygformer'):
            return ext.loc[g,p,m]
        return scores.loc[g,p,m].mrr
    def number(x):
        return f'{x:.4f}' if np.isfinite(x) else '--'
    def pct(x):
        return f'{100*x:.2f}'
    base = []
    methods = ['craft','craft_r','dygformer','sum8','ppr','fixed','A9','A10']
    for m, lab in zip(methods, ['CRAFT', 'CRAFT-R', 'DyGFormer', 'Sum8', 'Decay PPR', 'Fixed mix', 'Score control', 'Last-hop']):
        fields = []
        for subset in [shared, graphs]:
            for p in panels[:2]:
                value = np.mean([mean(g,p,m) for g in subset])
                fields.append(number(value))
                if subset == graphs and m in methods[3:]:
                    np.testing.assert_allclose(value, mean('all14',p,m), atol=1e-11, rtol=0)
        base.append([lab, *fields])
    emit('baselines',base)
    comparison = compare(root)
    check_guide(comparison)
    emit('reported', paper_rows(comparison))
    by_graph = []
    for g in graphs:
        values = [number(mean(g,p,m)) for p in panels[:2] for m in ('craft','craft_r','dygformer','ppr','sum8','fixed','A9','A10')]
        by_graph.append([g] + values)
    emit('bygraph',by_graph)
    rows, gain, summary = [], [], []
    for p, label in zip(panels, titles):
        a = recovery.loc['all14', p, 'A10']
        b = recovery.loc['all14', p, 'A9']
        rows.append([label, pct(a.both_miss), pct(a.scalar_on_miss), pct(b.model_on_miss), pct(a.model_on_miss), f'{a.factor:.2f}' + r'$\times$'])
        total = differences.loc[p, 'A10', 'A9', 'mrr'].delta
        values = []
        for group in ('dominated','hull','mixable','any_hit'):
            x = groups.loc['all14',p,group,'A10'].rr_mass
            y = groups.loc['all14',p,group,'A9'].rr_mass
            values.append(x-y)
        np.testing.assert_allclose(sum(values),total,atol=1e-11,rtol=0)
        gain.append([label, *(f'{x*1000:+.3f}' for x in [sum(values[:2]),sum(values[2:]),total]), pct(sum(values[:2])/total)])
        for m in ['ppr','sum8','fixed','A9','A10']:
            s = scores.loc['all14',p,m]
            summary.append([label,m,*[f'{v:.6f}' for v in (s.mrr,s.sd,s.h1,s.h10)],pct(recovery.loc['all14',p,m].model_on_miss) if m in ('fixed','A9','A10') else '0.00'])
    emit('recovery',rows)
    emit('mass',gain)
    emit('metrics',summary)
    contrasts = []
    for m, name in [('A9','Score control'),('perm','Permuted'),('refit','Refit'),('tight','Fine strata')]:
        for p, lab in zip(panels[:2],['O','U']):
            x = differences.loc[p,'A10',m,'mrr']
            contrasts.append([name, lab, f'{x.delta*1000:.3f}', int(x.graphs), f'[{x.lo*1000:.2f}, {x.hi*1000:.2f}]'])
    emit('controls', contrasts)
    shift = read('heldout').set_index('method')
    effects = []
    for m, name in [('U_full','Standard'),('pool_full','Pooled'),('robust_full','Robust'),('rescue_full','Upweighted')]:
        row = shift.loc[m]
        fields = [number(row[k]) for k in ['U','H','D','worst']]
        effects.append([name,*fields,number(mean('all14','uniform','A10' if m=='U_full' else m))])
    emit('shift',effects)
    detail = []
    for g in graphs:
        fields = []
        for p in panels[:2]:
            a = recovery.loc[g,p,'A10']
            b = recovery.loc[g,p,'A9']
            fields += [pct(x) for x in [a.both_miss,a.scalar_on_miss,b.model_on_miss,a.model_on_miss]]
        detail.append([g,*fields])
    emit('detail',detail)
    # Two aligned scales are needed because the oracle is a recovery bound, not an MRR bound.
    lines = []
    for i, g in enumerate(sorted(graphs,key=lambda g:mean(g,'uniform','A10')-mean(g,'uniform','A9'),reverse=True)):
        rec = recovery.loc[g,'uniform','A10']
        control = recovery.loc[g,'uniform','A9']
        xs = [100*rec.scalar_on_miss,100*control.model_on_miss,100*rec.model_on_miss]
        delta = [(mean(g,p,'A10')-mean(g,p,'A9'))*1000 for p in panels[:2]]
        lines.append(r'\graphrow{' + '}{'.join([str(13-i),g,*[f'{x:.6f}' for x in xs+delta]])+'}')
    (dest/'points.tex').write_text('\n'.join(lines)+'\n')



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--dest', type=Path, default=Path('paper/tables'))
    args = parser.parse_args()
    generate(args.results, args.dest)
