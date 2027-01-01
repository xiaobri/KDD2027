import os,subprocess,sys,hashlib,tempfile,zipfile
from pathlib import Path
root=Path(__file__).resolve().parents[1]
(root/"dev").mkdir(exist_ok=True)
def sha(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def pdf_text(path):
    return subprocess.check_output(['pdftotext','-layout',str(path),'-'])
with tempfile.TemporaryDirectory(dir=root/'dev') as d:
    with zipfile.ZipFile(root/'Round38.zip') as bundle:bundle.extractall(d)
    r=Path(d)/'Round38'
    subprocess.run(['sha256sum','-c','--quiet','SHA256SUMS'],cwd=r,check=True)
    print('All manifest checks passed',flush=True)
    to_check=[*sorted((root/'final').glob('*')),root/'ROUND38.md',root/'ROUND38.html']
    for f in to_check:
        assert sha(f)==sha(r/f.relative_to(root)),f
        (r/f.relative_to(root)).unlink()
    (r/'ROUND38.pdf').unlink()
    env=dict(PATH=os.environ['PATH'],HOME=os.environ['HOME'],PYTHON=sys.executable,PYTHONDONTWRITEBYTECODE='1',LANG='C.UTF-8')
    subprocess.run(['bash','make_report.sh'],cwd=r,env=env,check=True)
    for f in to_check:assert sha(f)==sha(r/f.relative_to(root)),f
    print('Byte-identical regenerated artifacts',len(to_check))
    assert pdf_text(root/'ROUND38.pdf')==pdf_text(r/'ROUND38.pdf')
    print('PDF has identical text and layout')
