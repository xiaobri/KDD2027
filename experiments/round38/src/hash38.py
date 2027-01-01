from pathlib import Path
import hashlib
import json
root=Path(__file__).resolve().parents[1]
records=[]
for d in sorted((root/'out').iterdir()):
    for panel in ('original','uniform'):
        for kind in ('new','extra','lift'):
            path=d/(panel+'_'+kind+'.npy')
            digest=hashlib.sha256()
            with path.open('rb') as f:
                for b in iter(lambda:f.read(4*1024**2),b''):digest.update(b)
            records.append(digest.hexdigest()+'  '+str(path.relative_to(root)))
assert len(records)==84
(root/'raw.sha256').write_text('\n'.join(records)+'\n')
