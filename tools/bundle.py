"""Export aggregate evidence only. Pass the local runs directory and an empty destination."""
import argparse
import hashlib
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from external import export


def summarize(runs: Path, dest: Path) -> None:
    home = runs / "round39"
    dest.mkdir(parents=True, exist_ok=False)
    export(runs, dest / "external.csv")
    for name in ["ROUND39.pdf", "ROUND39.html", "ROUND39.md"]:
        shutil.copyfile(home / name, dest / name)
    shutil.copytree(home / "final", dest / "final")
    (dest / "prior").mkdir()
    for name in ["graphs", "splits", "scores", "contrasts"]:
        shutil.copyfile(home / "prior" / (name + ".csv"), dest / "prior" / (name + ".csv"))
    for g in sorted((home / "out").glob("*/score.json")):
        src = g.parent
        out = dest / "out" / src.name
        out.mkdir(parents=True)
        for panel in ["original", "uniform", "period"]:
            for part in ["stats", "gate", "extra"]:
                file = f"{panel}_{part}.npz"
                shutil.copyfile(src / file, out / file)
        for name in ["score.json", "swap.json", "check.json", "tight.json", "patch.json",
                     "cert.npz", "noself.npz", "challenge.npz", "challenge_tail.npz"]:
            shutil.copyfile(src / name, out / name)
        keys = {"seen": ["cal"], "env": ["stats"], "hold": ["at", "stamp", "grad", "rank", "methods"]}
        for seed in range(5):
            keys[f"fit{seed}"] = ["pool_grad", "local_grad", "refit_grad", "device", "pool_alpha", "rate"]
        for name, fields in keys.items():
            with np.load(src / f"{name}.npz", allow_pickle=False) as a:
                np.savez_compressed(out / f"{name}.npz", **{key: a[key] for key in fields})
    manifest = []
    for p in sorted(dest.rglob("*")):
        if p.is_file():
            manifest.append(hashlib.sha256(p.read_bytes()).hexdigest() + "  " + p.relative_to(dest).as_posix())
    (dest / "SHA256SUMS").write_text("\n".join(manifest) + "\n")
    with ZipFile(dest.with_suffix(".zip"), "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(dest.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(dest.parent))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    summarize(args.runs, args.destination)
