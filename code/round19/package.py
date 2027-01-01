"""Bundle only the completed report and public aggregate exports."""
import csv
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from round19 import OUT

ROWS = {"seeds": 2016, "contrasts": 6048, "corrections": 3456, "coverage": 42,
        "audit": 420, "epochs": 2520, "training": 210, "replay": 420,
        "targets": 14, "target_scores": 336, "wikilink_fresh": 12}


def package() -> None:
    source = Path(__file__).resolve().parent
    files = {}
    for name, n in ROWS.items():
        path = OUT / f"{name}.csv"
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != n or (name == "coverage" and any(
                r["complete"] != "True" or r["included"] != "True" for r in rows)):
            raise ValueError(f"Incomplete {name} export")
        files[path.name] = path
    files.update({"README.md": source / "README.md", "PLAN.md": source / "PLAN.md",
                  "ROUND19.md": OUT / "ROUND19.md", "ROUND19.pdf": OUT / "ROUND19.pdf"})
    for stem in ("overall", "per_graph", "repeats"):
        for ext in ("png", "pdf"):
            name = f"figures/{stem}.{ext}"
            files[name] = OUT / name
    checks = {k: sha256(p.read_bytes()).hexdigest() for k, p in files.items()}
    manifest = "".join(f"{value}  {key}\n" for key, value in checks.items()).encode()
    target = OUT / "round19-results.zip"
    tmp = target.with_suffix(".tmp.zip")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for name, path in files.items():
            z.write(path, name)
        z.writestr("SHA256SUMS", manifest)
    with ZipFile(tmp) as z:
        if z.read("SHA256SUMS") != manifest or any(
                sha256(z.read(name)).hexdigest() != value for name, value in checks.items()):
            raise ValueError("Archive verification failed")
    tmp.replace(target)
    print(target, sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    package()
