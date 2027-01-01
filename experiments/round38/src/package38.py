from pathlib import Path
import ast,hashlib,zipfile,subprocess,os
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
os.chdir(root)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()
def read(n):return pd.read_csv(root/'final'/(n+'.csv'))
def check():
    a=read('audit')
    assert len(a)==14 and a.lists.sum()==16838707 and a.events.sum()==22190087
    assert a.sample_lists.sum()==1599648 and a.sample_events.sum()==1618881 and a.period_lists.sum()==1606705
    assert set(a.gpu)=={0,2,6} and not a.filter(regex='err').values.any()
    assert a.filter(regex='grad').values.max()<1e-5
    assert len(read('models'))==55 and len(read('scores'))==2445
    assert len(read('primary_gate'))==4 and read('primary_gate')['pass'].sum()==1
    assert read('recheck').rank_checks.sum()==913920 and not read('recheck').rank_diff.any()
    assert (root/'ROUND38.md').read_text().count('\n## ')==12
    assert (root/'ROUND38.html').read_text().count('data:image/png;base64,')==3
    for pattern,n in [('out/*/opt_*.npz',70),('out/*/morefit_*.npz',70),('out/*/liftfit_*.npz',70),
                      ('out/*/period*.npz',28),('out/*/*_sums.npz',28),('out/*/*_adds.npz',28),('out/*/*_lift.npz',42),('out/*/*_rescue.npz',28)]:
        assert len(list(root.glob(pattern)))==n,pattern
    for f in root.glob('src/*.py'):ast.parse(f.read_text())
    for f in root.glob('*.sh'):subprocess.run(['bash','-n',str(f)],check=True)
    subprocess.run(['sha256sum','--quiet','-c','DESIGN.sha256','SOLVER.sha256','EXTRA_FIXED.sha256','LIFT.sha256'],check=True)
    assert sha(root/'dev/before_fix.cpp') in (root/'EXTRA.sha256').read_text()
    assert len((root/'raw.sha256').read_text().splitlines())==84
def archive(stem,paths):
    target=root/(stem+'.zip')
    manifest=[]
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as bundle:
        for f in sorted(paths):
            assert f.is_file() and not f.name.endswith('.so') and '.tmp' not in f.name
            name=f.relative_to(root).as_posix()
            manifest.append(sha(f)+'  '+name)
            bundle.write(f,stem+'/'+name)
        bundle.writestr(stem+'/SHA256SUMS','\n'.join(manifest)+'\n')
    with zipfile.ZipFile(target) as bundle:assert bundle.testzip() is None
    target.with_suffix('.zip.sha256').write_text(sha(target)+'  '+target.name+'\n')
    print(stem,len(paths),'files',round(target.stat().st_size/2**20,2),'MiB')
if __name__=='__main__':
    check()
    tables=set(root.glob('final/*.csv'))
    archive('Round38_tables',tables|{root/'README.md',root/'ROUND38.pdf'})
    pats=['*.sh','*.md','ROUND38.html','ROUND38.pdf','*.sha256','src/*.py','src/*.cpp','logs/*.log','prior/*.csv',
          'out/*/*.json','out/*/*fit_*.npz','out/*/opt_*.npz','out/*/period*.npz','out/*/shifts.npz','out/*/*_sums.npz',
          'out/*/*_rescue.npz','out/*/*_adds.npz','out/*/*_lift.npz','dev/before_fix.cpp','final/*']
    paths={p for pat in pats for p in root.glob(pat) if not p.name.startswith('Round38') and p.stat().st_size>0}
    archive('Round38',paths)
