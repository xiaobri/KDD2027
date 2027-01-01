"""Vector figures for the Round 20 comparisons based on full, checked exports."""
import subprocess
from pathlib import Path

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from round18.figures import GRAY, INK, PANELS, RULE, estimate, label, line, read
from round19.figures import (BASELINES, FULL, SUMMARY, WIDTH, Column, marker, overall,
                             per_graph, repeats, signed, shade)
from round20 import OUT


def changes(c: Canvas, delta: dict, graphs: list) -> None:
    label(c, 9, 438, "How much did each external baseline change?", 14, bold=True)
    label(c, 9, 421, "Round 20 minus Round 19, in units of 0.001 MRR. Numbers show five-seed means.", 9, GRAY)
    for i, (panel, (title, color)) in enumerate(PANELS.items()):
        x = 12 + i*150
        marker(c, x, 407, panel)
        label(c, x+8, 404, title, 9, color, True)
    label(c, WIDTH-9, 404, "Bars to the right favor Round 20.", 8.7, GRAY, align="right")
    label(c, 9, 384, "Graph", 9, GRAY, True)
    for i, g in enumerate([*graphs, *SUMMARY]):
        y = 368 - i*21
        if g in SUMMARY:
            shade(c, y, 21)
        label(c, 9, y-3, SUMMARY.get(g, g), 8.7, INK, g in SUMMARY)
        line(c, 6, y-10.5, WIDTH-6, y-10.5, width=.4)
    extent = max(abs(v[0]) for v in delta.values())
    bound = max(10, 10*int(extent/10+1))
    for j, (m, title) in enumerate(BASELINES.items()):
        x = 86+j*141
        zero = x+44
        label(c, zero, 384, title, 9, INK, True, "center")
        label(c, x+136, 384, "Mean", 8.5, GRAY, True, "right")
        for k in (-1, 0, 1):
            line(c, zero+42*k, 42, zero+42*k, 378, RULE if k else GRAY, .65)
            label(c, zero+42*k, 30, str(k*bound), 7.6, GRAY, align="center")
        for i, g in enumerate([*graphs, *SUMMARY]):
            for k, (p, (_, color)) in enumerate(PANELS.items()):
                y = 373-i*21-k*10
                v = delta[p, g, m][0]
                line(c, zero, y, zero+42*v/bound, y, color, 3.5)
                label(c, x+136, y-3, signed(v), 8.5, color, g in SUMMARY, "right")
    label(c, 9, 9, "Both rounds use the same test lists. Training, validation and the stopping criteria differ.", 9, GRAY)


def write(root: Path = OUT) -> None:
    for style in ("Regular", "Bold"):
        font = subprocess.check_output(["fc-match", "-f", "%{file}", f"Liberation Sans:style={style}"],
                                       text=True)
        pdfmetrics.registerFont(TTFont(style, font))
    scores, contrasts, delta = {}, {}, {}
    for r in read(root / "seeds.csv"):
        if r["graph"] == "all14":
            col = Column(r["panel"], r["group"], r["metric"])
            scores[col, r["method"]] = float(r["mean"]), int(r["graphs"])
    for r in read(root / "contrasts.csv"):
        if r["metric"] != "mrr":
            continue
        a, b = r["comparison"].split("-")
        panel, g, group = r["panel"], r["graph"], r["group"]
        if a == FULL and b in BASELINES and (group == "all" or g == "all14"):
            contrasts[panel, g, group, b] = estimate(r)
        if a in BASELINES and b == "r19_"+a and group == "all":
            delta[panel, g, a] = estimate(r)
    graphs = list(dict.fromkeys(g for _, g, _ in delta if g not in SUMMARY))
    if len(graphs) != 14 or len(delta) != 96:
        raise ValueError("Full panels required")
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    for fn, height, args in ((overall, 398, (scores,)), (per_graph, 470, (contrasts, graphs)),
                             (repeats, 430, (scores, contrasts)), (changes, 456, (delta, graphs))):
        path = folder / fn.__name__
        pdf = path.with_suffix(".pdf")
        c = Canvas(str(pdf), pagesize=(WIDTH, height), initialFontName="Regular", invariant=1)
        c.setAuthor("")
        c.setTitle(fn.__name__.replace("_", " ").title())
        fn(c, *args)
        c.save()
        subprocess.run(["pdftoppm", "-singlefile", "-png", "-r", "300", str(pdf), str(path)],
                       check=True)


if __name__ == "__main__":
    write()
