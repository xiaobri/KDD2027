"""Render the complete round 19 report with /usr/bin/python3 -m round19.figures."""

from __future__ import annotations

import math
import subprocess
from typing import Callable, NamedTuple

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from round18.figures import GRAY, INK, PANELS, RULE, SHADE, estimate, label, line, read
from round19 import OUT

WIDTH = 515
FULL = "flow_counts"
BASELINES = {"craft": "CRAFT", "craft_r": "CRAFT-R", "dygformer": "DyGFormer"}
METHODS = {"ppr": "PPR", "sum8": "Sum8", "fixed": "Fixed mixture", FULL: "Full model",
           **BASELINES}
METRICS = {"mrr": "MRR", "hits1": "Hits@1", "hits10": "Hits@10"}
SUMMARY = {"all14": "All 14 graphs", "without_taobao": "Without Taobao"}
GROUPS = {"first": "First", "repeat": "Repeat"}


class Column(NamedTuple):
    panel: str
    group: str
    metric: str


def tables() -> tuple[dict, dict, list[str]]:
    """Use the exported means and paired intervals, keeping the report's graph order."""
    scores, contrasts = {}, {}
    for row in read(OUT / "seeds.csv"):
        if row["graph"] != "all14":
            continue
        col = Column(row["panel"], row["group"], row["metric"])
        key = col, row["method"]
        score = float(row["mean"])
        count = int(row["graphs"])
        if key in scores or not 0 <= score <= 1 or not 1 <= count <= 14:
            raise ValueError(f"Invalid or duplicate mean for {key}")
        scores[key] = score, count
    for row in read(OUT / "contrasts.csv"):
        if row["metric"] != "mrr" or not row["comparison"].startswith(FULL + "-"):
            continue
        baseline = row["comparison"].split("-", 1)[1]
        if baseline not in BASELINES or (row["group"] != "all" and row["graph"] != "all14"):
            continue
        key = row["panel"], row["graph"], row["group"], baseline
        point = estimate(row)
        if key in contrasts or point is None:
            raise ValueError(f"Missing or duplicate interval for {key}")
        if row["graph"] == "all14":
            col = Column(row["panel"], row["group"], "mrr")
            full, count = scores[col, FULL]
            value, n = scores[col, baseline]
            if (count != n or count != int(row["graphs"])
                    or not math.isclose(full - value, point[0] / 1000, abs_tol=1e-11)):
                raise ValueError(f"Inconsistent comparison for {key}")
        contrasts[key] = point
    graphs = list(dict.fromkeys(g for _, g, _, _ in contrasts if g not in SUMMARY))
    if len(graphs) != 14 or "Taobao" not in graphs:
        raise ValueError("Expected the final report with 14 graphs including Taobao")
    return scores, contrasts, graphs


def shade(c: Canvas, y: float, height: float) -> None:
    c.setFillColor(HexColor(SHADE))
    c.rect(6, y - height / 2, WIDTH - 12, height, stroke=0, fill=1)


def score_table(c: Canvas, scores: dict, columns: list[Column], top: float) -> None:
    """All bars share a zero-to-one scale. Keep the printed scores outside each bar."""
    step, left = 17, 88
    width = (WIDTH - 8 - left) / len(columns)
    label(c, 9, top, "Method", 9, GRAY, True)
    for i, (method, text) in enumerate(METHODS.items()):
        y = top - 15 - i * step
        if method == FULL:
            shade(c, y, step)
        label(c, 9, y - 3, text, 9, INK, method == FULL)
    line(c, 6, top - 6, WIDTH - 6, top - 6)
    line(c, 6, top - 126, WIDTH - 6, top - 126)
    for j, col in enumerate(columns):
        x = left + j * width
        color = PANELS[col.panel][1]
        values = [scores[col, m][0] for m in METHODS]
        n = scores[col, FULL][1]
        if any(scores[col, m][1] != n for m in METHODS) or (col.group == "all" and n != 14):
            raise ValueError(f"Inconsistent graph coverage for {col}")
        title = METRICS[col.metric] if col.group == "all" else f"{GROUPS[col.group]} ({n} graphs)"
        label(c, x + width / 2, top, title, 9, color, True, "center")
        for i, value in enumerate(values):
            y = top - 15 - i * step
            length = width - 46
            line(c, x + 4, y, x + 4 + length, y, RULE, 4)
            line(c, x + 4, y, x + 4 + length * value, y, color, 4)
            label(c, x + width - 4, y - 3, f"{value:.5f}", 8.8, INK, value == max(values), "right")


def overall(c: Canvas, scores: dict) -> None:
    label(c, 9, 377, "Ranking performance across 14 graphs", 14, bold=True)
    label(c, 9, 362, "Each graph has equal weight. Scores average five seeds. "
          "Bold numbers mark the highest mean in each column.", 9, GRAY)
    for i, (panel, (title, color)) in enumerate(PANELS.items()):
        top = 340 - i * 161
        label(c, 9, top, title, 11, color, True)
        score_table(c, scores, [Column(panel, "all", metric) for metric in METRICS], top - 17)
    label(c, 9, 13, "Bars span 0 to 1. The shaded row shows the full model with last-hop evidence and historical counts.", 9, GRAY)


def signed(value: float) -> str:
    if not value:
        return "0.00"
    fmt = ".1e" if 0 < abs(value) < 0.005 else ".2f"
    return format(value, "+" + fmt).replace("-", "−")


def marker(c: Canvas, x: float, y: float, panel: str) -> None:
    c.setFillColor(HexColor(PANELS[panel][1]))
    if panel == "uniform":
        c.circle(x, y, 1.95, fill=1, stroke=0)
    else:
        c.rect(x - 1.75, y - 1.75, 3.5, 3.5, fill=1, stroke=0)


def axis(c: Canvas, center: float, radius: float, bottom: float, top: float,
         values: list[float]) -> Callable[[float], float]:
    """Use a shared linear axis and include zero in the displayed domain."""
    low, high = min(0., min(values)), max(0., max(values))
    step = next(step for step in (1, 2, 5, 10, 20, 50, 100, 200, 250, 500, 1000)
                if math.ceil(high / step) - math.floor(low / step) <= 4)
    start, end = math.floor(low / step) * step, math.ceil(high / step) * step
    if start == end:
        end = start + step

    def pos(value: float) -> float:
        return center - radius + 2 * radius * (value - start) / (end - start)

    for tick in range(start, end + 1, step):
        x = pos(tick)
        line(c, x, bottom, x, top, RULE if tick else GRAY)
        label(c, x, bottom - 11, str(tick).replace("-", "−"), 8, GRAY, align="center")
    return pos


def interval(c: Canvas, pos: Callable[[float], float], point: tuple[float, float, float],
             panel: str, y: float) -> None:
    mean, low, high = point
    color = PANELS[panel][1]
    line(c, pos(low), y, pos(high), y, color, 1.35)
    for end in (low, high):
        line(c, pos(end), y - 2, pos(end), y + 2, color, 0.85)
    marker(c, pos(mean), y, panel)


def per_graph(c: Canvas, data: dict, graphs: list[str]) -> None:
    label(c, 9, 449, "MRR differences by graph", 14, bold=True)
    label(c, 9, 434, "Full model minus each baseline, in units of 0.001 MRR. Positive differences favor the full model.", 9, GRAY)
    for i, (panel, (title, color)) in enumerate(PANELS.items()):
        x = 12 + i * 146
        marker(c, x, 419, panel)
        label(c, x + 7, 416, title, 9, color, True)
    label(c, WIDTH - 8, 416, "Points show means with paired 95% intervals.", 8.8, GRAY, align="right")
    values = [v for (_, _, group, _), p in data.items() if group == "all" for v in p]
    label(c, 9, 399, "Graph", 9, GRAY, True)
    for i, graph in enumerate([*graphs, *SUMMARY]):
        y = 382 - 22 * i
        if graph in SUMMARY:
            shade(c, y, 22)
        label(c, 9, y - 3, SUMMARY.get(graph, graph), 8.7, INK, graph in SUMMARY)
        line(c, 6, y - 11, WIDTH - 6, y - 11, width=0.45)
    line(c, 6, 393, WIDTH - 6, 393)
    for j, (baseline, title) in enumerate(BASELINES.items()):
        x = 86 + j * 141
        label(c, x + 47, 399, title, 9.4, INK, True, "center")
        label(c, x + 138, 399, "Mean", 8.4, GRAY, True, "right")
        pos = axis(c, x + 47, 43, 41, 393, values)
        for i, graph in enumerate([*graphs, *SUMMARY]):
            for k, panel in enumerate(PANELS):
                y = 387 - 22 * i - 10 * k
                p = data[panel, graph, "all", baseline]
                interval(c, pos, p, panel, y)
                label(c, x + 138, y - 2.8, signed(p[0]), 8.5, PANELS[panel][1], graph in SUMMARY, "right")
    label(c, 9, 12, "The last two rows weight graphs equally. Intervals narrower than a marker may be hidden.", 9, GRAY)


def repeats(c: Canvas, scores: dict, data: dict) -> None:
    label(c, 9, 409, "First and repeated interactions", 14, bold=True)
    label(c, 9, 393, "MRR averaged over five seeds. Graphs with events in each group have equal weight. Bars span 0 to 1.", 9, GRAY)
    for i, (title, color) in enumerate(PANELS.values()):
        label(c, 193 + i * 209, 372, title, 10.5, color, True, "center")
    score_table(c, scores, [Column(p, g, "mrr") for p in PANELS for g in GROUPS], 356)
    label(c, 9, 209, "Full model minus each baseline, in units of 0.001 MRR", 11, bold=True)
    values = [v for (_, _, group, _), p in data.items() if group in GROUPS for v in p]
    label(c, 9, 174, "Baseline", 9, GRAY, True)
    label(c, 69, 174, "Group", 9, GRAY, True)
    for i, (m, text) in enumerate(BASELINES.items()):
        line(c, 6, 167 - 40 * i, WIDTH - 6, 167 - 40 * i)
        label(c, 9, 144 - 40 * i, text, 8.7, bold=True)
        for k, title in enumerate(GROUPS.values()):
            label(c, 69, 154 - 40 * i - 20 * k, title, 8.7)
    line(c, 6, 47, WIDTH - 6, 47)
    for j, (panel, (title, color)) in enumerate(PANELS.items()):
        x = 103 + 203 * j
        label(c, x + 99, 190, title, 9.5, color, True, "center")
        label(c, x + 126, 174, "Mean", 8.3, GRAY, True, "right")
        label(c, x + 202, 174, "Paired 95% CI", 8.3, GRAY, True, "right")
        pos = axis(c, x + 44, 38, 47, 167, values)
        for i, m in enumerate(BASELINES):
            for k, group in enumerate(GROUPS):
                y = 157 - 40 * i - 20 * k
                p = data[panel, "all14", group, m]
                interval(c, pos, p, panel, y)
                label(c, x + 126, y - 3, signed(p[0]), 8.4, color, True, "right")
                label(c, x + 202, y - 3, f"[{signed(p[1])}, {signed(p[2])}]", 8.1, align="right")
    label(c, 9, 14, "Positive differences favor the full model. Intervals narrower than a marker may be hidden.", 9, GRAY)


def main() -> None:
    for style in ("Regular", "Bold"):
        font = subprocess.check_output(["fc-match", "-f", "%{file}", f"Liberation Sans:style={style}"],
                                       text=True)
        pdfmetrics.registerFont(TTFont(style, font))
    scores, data, graphs = tables()
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)
    for chart, height, args in ((overall, 398, (scores,)), (per_graph, 470, (data, graphs)),
                                (repeats, 430, (scores, data))):
        path = folder / chart.__name__
        pdf = path.with_suffix(".pdf")
        c = Canvas(str(pdf), pagesize=(WIDTH, height), initialFontName="Regular", invariant=1)
        c.setAuthor("")
        c.setTitle(chart.__name__.replace("_", " ").title())
        chart(c, *args)
        c.save()
        subprocess.run(["pdftoppm", "-singlefile", "-png", "-r", "300", str(pdf), str(path)],
                       check=True)


if __name__ == "__main__":
    main()
