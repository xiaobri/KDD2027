"""Collect the checked aggregate exports, figures and report."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from round20 import OUT
from round20.document import read, report

COUNTS = {"seeds": 2880, "contrasts": 12960, "corrections": 5184, "coverage": 42,
          "audit": 840, "training": 210, "replay": 420, "review": 20}


def package(root: Path = OUT) -> Path:
    src = Path(__file__).resolve().parent
    n = sum(int(r["epochs"]) for r in read("training",root))
    files = {}
    for stem, expected in dict(COUNTS,epochs=n).items():
        records = read(stem,root)
        if len(records) != expected or (stem=="coverage" and any(
                r["included"] != "True" or r["complete"] != "True" for r in records)):
            raise ValueError(f"Incorrect coverage for {stem}")
        files[stem+'.csv'] = root / (stem+'.csv')
    if (root/"ROUND20.md").read_text() != report(root):
        raise ValueError("Report no longer agrees with CSVs")
    for name in ("ROUND20.md","ROUND20.pdf"):
        files[name] = root / name
    for name in ("README.md","PLAN.md"):
        files[name] = src / name
    for figure in ("changes", "overall", "per_graph", "repeats"):
        for ext in ("png","pdf"):
            name = f"figures/{figure}.{ext}"
            files[name] = root/name
    hashes = {k:sha256(p.read_bytes()).hexdigest() for k,p in files.items()}
    manifest = "".join(f"{v}  {k}\n" for k,v in hashes.items()).encode()
    dest = root / "round20-results.zip"
    tmp = dest.with_suffix(".tmp.zip")
    with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
        for k,p in files.items():
            z.write(p,k)
        z.writestr("SHA256SUMS",manifest)
    with ZipFile(tmp) as z:
        if (z.testzip() is not None or z.read('SHA256SUMS') != manifest or
                any(sha256(z.read(k)).hexdigest()!=v for k,v in hashes.items())):
            raise ValueError("Archive verification failed")
    tmp.replace(dest)
    print(dest,sha256(dest.read_bytes()).hexdigest())
    return dest


if __name__ == '__main__':
    package()
