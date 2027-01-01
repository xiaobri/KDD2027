"""Verify the compact reference data against both papers with pdftotext -layout."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import unicodedata

import pandas as pd

REFERENCE = Path(__file__).resolve().parents[1] / "results" / "references.csv"
YI_SHA = "5418de7ef3efc260016bf20968f9a0383cde3e2e4f93f478e8505eda0571fcb6"
FEI_SHA = "839cce8e1d079a8b5c9d22f96f49e8b4e81fc83ae2fe0e679893f490df7f39f1"


def extract(path: Path, digest: str, page: int, headings: list[str], rows: int) -> dict:
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Check the paper version for {path}")
    raw = subprocess.check_output(["pdftotext", "-f", str(page), "-l", str(page),
                                   "-layout", str(path), "-"], encoding="utf-8")
    lines = unicodedata.normalize("NFKC", raw).splitlines()
    result = {}
    for heading in headings:
        start, = [i for i, line in enumerate(lines) if " ".join(line.split()).startswith(heading)]
        graphs = lines[start].split()[1:]
        for line in lines[start+1:start+1+rows]:
            fields = line.split()
            name = " ".join(fields[:-len(graphs)])
            assert name
            for graph, cell in zip(graphs, fields[-len(graphs):], strict=True):
                key = graph.lower().replace("tgbl-flights", "tgbl-flight")
                entries = result.setdefault(key, {})
                assert name not in entries
                if cell not in ("-", "—"):
                    mean, sd = cell.split("±")
                    entries[name] = (float(mean), float(sd))
    return result


def reference(yi_pdf: Path, fei_pdf: Path) -> pd.DataFrame:
    yi = extract(yi_pdf, YI_SHA, 8, ["Datasets ML-20M", "Datasets wikipedia"], 9)
    fei = extract(fei_pdf, FEI_SHA, 6, ["Method GoogleLocal", "Method Wikipedia"], 10)
    assert set(yi) - set(fei) == {"ml-20m", "tgbl-comment", "mooc"}
    assert len(yi) == 17 and len(fei) == 14
    names = ["GoogleLocal", "Yelp", "Taobao", "YouTube", "Flickr", "WikiLink", "tgbl-review",
             "Wikipedia", "Reddit", "LastFM", "UCI", "Flights", "tgbl-coin", "tgbl-flight"]
    rows = []
    for graph in names:
        first, second = yi[graph.lower()], fei[graph.lower()]
        # Fei et al. reuse the Yi baseline values, omitting SGNN-HN.
        shared = {k: v for k, v in first.items() if k != "SGNN-HN"}
        assert shared == {k: v for k, v in second.items() if not k.endswith("PPR")}
        assert second["Window-based PPR"][1] == second["Time-decay PPR"][1] == 0
        variant = "CRAFT" if "CRAFT" in first else "CRAFT-R"
        best = max(first, key=lambda k: first[k][0])
        rows.append([graph, variant, *first[variant], best, first[best][0],
                     second["Window-based PPR"][0], second["Time-decay PPR"][0]])
    return pd.DataFrame(rows, columns=["graph", "variant", "yi_craft", "yi_sd",
                                       "yi_winner", "yi_best", "fei_window", "fei_decay"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("yi_pdf", type=Path)
    parser.add_argument("fei_pdf", type=Path)
    args = parser.parse_args()
    pd.testing.assert_frame_equal(reference(args.yi_pdf, args.fei_pdf),
                                  pd.read_csv(REFERENCE), check_exact=True)
    print("All 14 graph references agree with the two source PDFs.")
