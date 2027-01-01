"""Compare the original-candidate panel with the two papers' main tables."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from audit_sources import REFERENCE


def compare(root: Path) -> pd.DataFrame:
    cited = pd.read_csv(REFERENCE).set_index("graph")
    scores = pd.read_csv(root / "final" / "scores.csv").query("panel == 'original'")
    means = scores.pivot(index="graph", columns="method", values="mrr").drop(index="all14")
    assert cited.index.is_unique and set(cited.index) == set(means.index)
    assert cited.variant.tolist() == ["CRAFT"] * 7 + ["CRAFT-R"] * 7
    data = cited.copy()
    for key in ["yi_craft", "yi_sd", "yi_best", "fei_window", "fei_decay"]:
        data[key] /= 100
    data["reported_best"] = data[["yi_best", "fei_window", "fei_decay"]].max(axis=1)
    winners = []
    for row in data.itertuples():
        choices = {row.yi_winner: row.yi_best, "Window PPR": row.fei_window,
                   "Decay PPR": row.fei_decay}
        winners.append(" / ".join(k for k, v in choices.items() if v == row.reported_best))
    data["reported_winner"] = winners

    runs = pd.read_csv(root / "external.csv").query("panel == 'original'")
    external = runs.pivot(index=["graph", "seed"], columns="method", values="validation_selected")
    assert external.index.get_level_values("seed").unique().sort_values().tolist() == list(range(5))
    assert (external.groupby(level=0)[["craft", "craft_r"]].count() == 5).all().all()
    data = data.join(external.groupby(level=0).mean().add_prefix("local_"))
    assert data.index[data.local_dygformer.isna()].tolist() == ["tgbl-flight"]
    data["local_variant"] = np.where(data.variant == "CRAFT", data.local_craft, data.local_craft_r)
    data["local_decay"] = means.ppr
    data["local_sum8"] = means.sum8
    data["local_score"] = means.A9
    data["last_hop"] = means.A10
    seeds = scores.query("method == 'A10'").set_index("graph").loc[data.index]
    trials = seeds[[f"mrr_{s}" for s in range(5)]]
    assert trials.notna().all().all()
    data["last_hop_sd"] = trials.std(axis=1)
    np.testing.assert_allclose(data.last_hop, trials.mean(axis=1), atol=1e-11, rtol=0)
    np.testing.assert_allclose(data.last_hop_sd, seeds.sd, atol=1e-11, rtol=0)
    data["gap_raw"] = data.last_hop - data.reported_best
    data["gap_display"] = (data.last_hop.round(4) - data.reported_best).round(4)
    data["vs_reported"] = np.sign(data.gap_display).map({-1: "lower", 0: "tie", 1: "higher"})
    data["gap_local_decay"] = data.last_hop - data.local_decay
    assert data.vs_reported.value_counts().to_dict() == {"higher": 12, "tie": 1, "lower": 1}
    assert data.at["tgbl-flight", "vs_reported"] == "tie"
    assert data.at["tgbl-coin", "vs_reported"] == "lower"
    assert data.last_hop.gt(data[["local_craft", "local_craft_r", "local_decay"]].max(axis=1)).all()
    assert data.last_hop.round(4).gt(data.fei_decay).all()
    assert data.index[data.last_hop < data.local_sum8].tolist() == [
        "tgbl-review", "tgbl-coin", "tgbl-flight"
    ]
    return data


def paper_rows(data: pd.DataFrame) -> list[list[str]]:
    def fmt(x: float) -> str:
        return f"{100*x:.2f}"

    def row(graph: str, r: pd.Series, macro: bool = False) -> list[str]:
        craft, ours = fmt(r.yi_craft), fmt(r.last_hop)
        if not macro:
            craft += r"$\pm$" + fmt(r.yi_sd)
            ours += r"$\pm$" + fmt(r.last_hop_sd)
        delta = round(r.last_hop, 4) - round(r.reported_best, 4)
        display = f"${100*delta:+.2f}$" if delta else "$0.00$"
        neural = fmt(r.local_sum8)
        if r.local_sum8 > r.last_hop:
            neural = r"\textbf{" + neural + "}"
        else:
            ours = r"\textbf{" + ours + "}"
        return [graph, craft, fmt(r.yi_best), fmt(r.fei_window), fmt(r.fei_decay),
                fmt(r.reported_best), display, fmt(r.local_variant), fmt(r.local_decay),
                neural, ours]

    rows = [row(g, r) for g, r in data.iterrows()]
    rows[7][0] = r"\midrule " + rows[7][0]
    rows.append(row(r"\midrule Macro", data.mean(numeric_only=True), macro=True))
    return rows


def check_guide(data: pd.DataFrame) -> None:
    guide = REFERENCE.with_name("COMPARISON.md").read_text(encoding="utf-8")
    rows = [line.strip("| ").replace("**", "").replace("−", "-").split(" | ")
            for line in guide.splitlines() if line.startswith("| ")][1:]
    assert len(rows) == len(data) + 1
    columns = ["yi_craft", "fei_window", "fei_decay", "reported_best",
               "local_decay", "local_sum8", "last_hop", "gap_raw"]
    for i, cells in enumerate(rows):
        macro = i == len(data)
        values = data.mean(numeric_only=True) if macro else data.iloc[i]
        if not macro:
            assert cells[0] == data.index[i]
            winner = values.reported_winner
            assert cells[5] == ("两种 PPR" if "/" in winner else winner)
        for name, index in zip(columns, [1, 2, 3, 4, 6, 7, 8, 9], strict=True):
            assert float(cells[index]) == round(values[name], 6 if macro else 4), (cells[0], name)


def check_replay(data: pd.DataFrame, path: Path) -> None:
    audit = pd.read_csv(path).set_index("graph").loc[data.index]
    np.testing.assert_allclose(audit.paper_mrr, data.fei_decay, atol=1e-12, rtol=0)
    np.testing.assert_allclose(audit.original_strict, data.local_decay, atol=1e-11, rtol=0)
    assert audit.index[audit.paper_comparison_mrr.round(4) != audit.paper_mrr].tolist() == ["UCI"]
    print("PPR replay agrees at four decimals on 13/14 graphs. UCI differs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    frame = compare(args.results)
    check_guide(frame)
    if args.replay:
        check_replay(frame, args.replay)
    frame.to_csv(args.output, float_format="%.12g")
    print(frame[["yi_craft", "yi_best", "fei_window", "fei_decay", "reported_best",
                 "local_decay", "last_hop", "gap_raw"]].mean().to_string())
