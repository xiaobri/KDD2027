"""Plot the exported round 18 tables with ReportLab, fontconfig and pdftoppm."""

from __future__ import annotations

import csv
import math
from pathlib import Path
import subprocess
from typing import NamedTuple

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from round18 import BANDS, METHODS, OUT

INK, GRAY, RULE, SHADE = "#132d40", "#42596c", "#d1dce3", "#eff4f7"
GAIN, LOSS = "#00745d", "#bc491b"
PANELS = {"uniform": ("Uniform 100 negatives", "#006a82"),
          "original": ("Original candidates", "#643f94")}
BAND_NAMES = dict(low="Low", mid="Middle", high="High", zero="Zero mass")
CONTROLS = ("PPR", "Sum8", "Fixed mixture", "Base", "Base + margin",
            "No counts", "No last-hop terms", "No flow terms", "No margin", "Matched")
WIDTH, STEP = 580, 17
SCALE = 1000


class Row(NamedTuple):
    label: str
    graph: str
    group: str
    control: str


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def label(c: Canvas, x: float, y: float, text: str, size: float = 9, color: str = INK,
          bold: bool = False, align: str = "left") -> None:
    c.setFillColor(HexColor(color))
    c.setFont("Bold" if bold else "Regular", size)
    draw = {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}
    draw[align](x, y, text)


def line(c: Canvas, x: float, y: float, end: float, top: float,
         color: str = RULE, width: float = 0.65) -> None:
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(x, y, end, top)


def number(value: float, signed: bool = False) -> str:
    """Keep the direction of nonzero differences below the display precision."""
    fmt = ".1e" if 0 < abs(value) < 0.0005 else ".3f"
    return format(value, ("+" if signed and value else "") + fmt).replace("-", "−")


def estimate(row: dict[str, str]) -> tuple[float, float, float] | None:
    if not int(row["events"]):
        return None
    mean, low, high = (SCALE * float(row[k]) for k in ("delta", "low", "high"))
    if not all(map(math.isfinite, (mean, low, high))) or low > high:
        raise ValueError(f"Invalid interval for {row['graph']} {row['comparison']}")
    return mean, low, high


def forest(c: Canvas, rows: list[Row], data: dict, top: float, emphasize: set[int]) -> None:
    """Use one symmetric axis for both panels, including the entire Taobao interval."""
    points = {(panel, i): data[panel, r.graph, r.group, r.control]
              for panel in PANELS for i, r in enumerate(rows)}
    largest = max((abs(v) for p in points.values() if p for v in p), default=0)
    # A scale of 0.1 on this axis is 1e-4 MRR. Small effects remain distinguishable.
    span = max(1, math.asinh(largest / 0.1))
    last = top - 30 - (len(rows) - 1) * STEP
    for i, r in enumerate(rows):
        y = top - 30 - i * STEP
        if i in emphasize:
            c.setFillColor(HexColor(SHADE))
            c.rect(8, y - STEP / 2, WIDTH - 16, STEP, stroke=0, fill=1)
        label(c, 12, y - 3, r.label, bold=i in emphasize)
    line(c, 8, top - 19, WIDTH - 8, top - 19)
    line(c, 8, last - STEP / 2, WIDTH - 8, last - STEP / 2)
    for column, (panel, (title, color)) in enumerate(PANELS.items()):
        center = 164 + column * 233

        def pos(value: float) -> float:
            return center + 48 * math.asinh(value / 0.1) / span

        label(c, center, top - 11, title, 9.3, color, True, "center")
        label(c, center + 92, top - 11, "Mean", 8.5, GRAY, True, "right")
        label(c, center + 172, top - 11, "Paired 95% CI", 8.5, GRAY, True, "right")
        ticks = [0]
        for v in (0.1, 1, 10, 100, 1000):
            if pos(v) <= center + 48 and pos(v) - pos(ticks[-1]) > 16:
                ticks.append(v)
        for tick in [-v for v in ticks[:0:-1]] + ticks:
            x = pos(tick)
            line(c, x, last - STEP / 2, x, top - 19, RULE if tick else GRAY)
            label(c, x, last - 19, f"{tick:g}".replace("-", "−"), 8, GRAY, align="center")
        for i in range(len(rows)):
            y = top - 30 - i * STEP
            point = points[panel, i]
            if point is None:
                label(c, center + 172, y - 3, "No events", 8.5, GRAY, align="right")
                continue
            value, low, high = point
            line(c, pos(low), y, pos(high), y, color, 1.4)
            for end in (low, high):
                line(c, pos(end), y - 2.4, pos(end), y + 2.4, color, 1)
            c.setFillColor(HexColor(color))
            c.circle(pos(value), y, 2.5, stroke=0, fill=1)
            label(c, center + 92, y - 3, number(value, True), 8.5, color, True, "right")
            label(c, center + 172, y - 3, f"[{number(low)}, {number(high)}]",
                  8.3, INK, i in emphasize, "right")
    label(c, 12, last - 34, "MRR differences × 1,000. Positive values favor A10. "
          "The asinh axis expands the region near zero. Intervals use paired resampling.", 8.5, GRAY)


def transitions(c: Canvas, rows: list[dict[str, str]]) -> None:
    """Use all events in each band as a common denominator for both types of change."""
    totals = {(r["panel"], r["group"]): r for r in rows if r["graph"] == "all14"
              and r["method"] == "full" and r["group"] in BANDS and r["seed"] == "mean"}
    peak = max((float(r[k]) / int(r["events"]) for r in totals.values() if int(r["events"])
                for k in ("corrected", "broken")), default=0)
    label(c, 12, 136, "Top-1 changes from PPR to A10", 11, bold=True)
    label(c, 12, 101, "PPR gap", 8.5, GRAY, True)
    for i, band in enumerate(BANDS):
        label(c, 12, 83 - STEP * i, BAND_NAMES[band])
    for j, (panel, (title, color)) in enumerate(PANELS.items()):
        center = 175 + 260 * j
        label(c, center, 118, title, 9.3, color, True, "center")
        for dx, head, ink in ((-84, "Graphs", GRAY), (-36, "Events", GRAY),
                              (61, "Broken", LOSS), (104, "Corrected", GAIN), (136, "Net", INK)):
            label(c, center + dx, 101, head, 8.2, ink, True, "right")
        line(c, center - 114, 96, center + 136, 96)
        for i, band in enumerate(BANDS):
            r = totals[panel, band]
            n = int(r["events"])
            y = 86 - STEP * i
            label(c, center - 84, y - 3, r["graphs"], 8.5, align="right")
            label(c, center - 36, y - 3, f"{n:,}", 8.5, align="right")
            if not n:
                label(c, center + 136, y - 3, "No events", 8.5, GRAY, align="right")
                continue
            lost, gained, net = (float(r[k]) / n for k in ("broken", "corrected", "net"))
            if not math.isclose(gained - lost, net, abs_tol=1e-10):
                raise ValueError("Inconsistent top-1 counts")
            if peak:
                line(c, center - 29 * lost / peak, y, center, y, LOSS, 6)
                line(c, center, y, center + 29 * gained / peak, y, GAIN, 6)
            line(c, center, y - 5, center, y + 5, GRAY)
            label(c, center + 61, y - 3, f"{100*lost:.2f}", 8.5, LOSS, align="right")
            label(c, center + 104, y - 3, f"{100*gained:.2f}", 8.5, GAIN, align="right")
            label(c, center + 136, y - 3, f"{100*net:+.2f}", 8.5, INK, True, "right")
    label(c, 12, 12, "Event-weighted shares (%) use all events in each band. "
          "Net equals corrected minus broken, the change in Hits@1 in percentage points.", 8.5, GRAY)


def draw(folder: Path, name: str, title: str, subtitle: str, rows: list[Row], data: dict,
         emphasize: set[int], changes: list[dict[str, str]] | None = None) -> None:
    height = 114 + STEP * len(rows) + (147 if changes is not None else 0)
    pdf = folder / f"{name}.pdf"
    c = Canvas(str(pdf), pagesize=(WIDTH, height), initialFontName="Regular", invariant=1)
    c.setAuthor("")
    c.setTitle(title)
    label(c, 12, height - 21, title, 14, bold=True)
    label(c, 12, height - 37, subtitle, 9, GRAY)
    forest(c, rows, data, height - 55, emphasize)
    if changes is not None:
        transitions(c, changes)
    c.save()
    subprocess.run(["pdftoppm", "-singlefile", "-png", "-r", "300", str(pdf),
                    str(folder / name)], check=True)


def main() -> None:
    for style in ("Regular", "Bold"):
        font = subprocess.check_output(["fc-match", "-f", "%{file}", f"Liberation Sans:style={style}"],
                                       text=True)
        pdfmetrics.registerFont(TTFont(style, font))
    data = {}
    for r in read(OUT / "contrasts.csv"):
        if r["metric"] == "mrr" and r["comparison"].startswith("full-"):
            key = r["panel"], r["graph"], r["group"], r["comparison"].split("-", 1)[1]
            if key in data:
                raise ValueError(f"Duplicate contrast {key}")
            data[key] = estimate(r)
    summary = {"all14": "All 14 graphs", "without_taobao": "Without Taobao"}
    graphs = [g for p, g, group, method in data if p == "uniform" and group == "all"
              and method == "matched" and g not in summary]
    if len(graphs) != 14:
        raise ValueError("Expected 14 graph-level comparisons")
    folder = OUT / "figures"
    folder.mkdir(exist_ok=True)
    draw(folder, "matched", "Last-hop evidence versus matched score statistics",
         "A10 minus A9. Both fit 25 coefficients. The final two rows weight graphs equally.",
         [Row(summary.get(g, g), g, "all", "matched") for g in [*graphs, *summary]], data, {14, 15})
    draw(folder, "ablations", "Full calibration versus each comparison model",
         "A10 minus each row. Graphs have equal weight. A6 omits the protected margin and flow terms.",
         [Row(f"A{i}   {CONTROLS[i]}", "all14", "all", m) for i, m in enumerate(METHODS[:-1])],
         data, {9})
    draw(folder, "confidence", "MRR by PPR confidence, with equal weight per contributing graph",
         "A10 minus each reference. Low and high use the bottom and top quartile thresholds "
         "of the relative gap on each training tail.",
         [Row(f"{BAND_NAMES[b]}  /  {ref}", "all14", b, m) for b in BANDS
          for ref, m in (("PPR", "ppr"), ("Fixed", "fixed"), ("Matched", "matched"))],
         data, {2, 5, 8, 11}, read(OUT / "corrections.csv"))


if __name__ == "__main__":
    main()
