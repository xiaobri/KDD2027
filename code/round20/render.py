"""Render the Round 20 Chinese Markdown report with embedded fonts on A4.

Usage: /usr/bin/python3 -m round20.render [--source report.md] [--output report.pdf]
Images are resolved relative to the output directory first, then the source.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from pathlib import Path
import re
from typing import Callable, NamedTuple

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


from round20 import OUT
SOURCE = OUT / "ROUND20.md"
W, H = A4
LEFT = 40
WIDTH = W - LEFT * 2
TOP, BOTTOM = H - 57, 51
SPACE = TOP - BOTTOM
INK, TEXT, MUTED = map(HexColor, ("#132d40", "#20394b", "#496174"))
ACCENT, EMPH = map(HexColor, ("#006a82", "#006958"))
RULE, LIGHT, WHITE = map(HexColor, ("#cedce3", "#f1f6f8", "#ffffff"))
ROOT = Path("/usr/share/fonts/truetype")
FONTS = {
    "Latin": "liberation2/LiberationSans-Regular.ttf",
    "Strong": "liberation2/LiberationSans-Bold.ttf",
    "Han": "droid/DroidSansFallbackFull.ttf",
    "Symbols": "dejavu/DejaVuSans.ttf",
}
for name, path in FONTS.items():
    pdfmetrics.registerFont(TTFont(name, str(ROOT / path)))


class Glyph(NamedTuple):
    char: str
    font: str
    bold: bool
    width: float


@lru_cache(None)
def glyph(char: str, bold: bool) -> Glyph:
    for font in ("Strong" if bold else "Latin", "Han", "Symbols"):
        face = pdfmetrics.getFont(font).face
        if face.charToGlyph.get(ord(char)):
            return Glyph(char, font, bold, face.charWidths[ord(char)] / 1000)
    raise ValueError(f"No embedded font covers {char!r} (U+{ord(char):04X})")


def plain(text: str) -> str:
    return re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text).replace("`", "").replace("**", "")


@lru_cache(6000)
def rich(text: str, bold: bool = False) -> tuple[Glyph, ...]:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text).replace("`", "").expandtabs(2)
    return tuple(glyph(ch, bool(bold or i % 2)) for i, part in enumerate(text.split("**"))
                 for ch in part if ch not in "\u200b\ufeff\ufe0f")


def measure(chars, size: float) -> float:
    return sum(g.width for g in chars) * size


TOKEN = re.compile(r"[+−\-±≈<>≤≥]?[a-zA-Z0-9]+(?:[.,/@:_\-][a-zA-Z0-9]+)*[%‰]?|.")
CLOSERS = "，。！？：；、）】》」’”〕〉…％,.!?;:)]}%"
OPENERS = "（【《「‘“〔〈([{"


def wrap(chars, size: float, width: float) -> list:
    """Keep decimal numbers and words intact and respect Chinese punctuation."""
    if not chars:
        return [()]
    text = "".join(g.char for g in chars)
    tokens = []
    for m in TOKEN.finditer(text):
        token = chars[m.start():m.end()]
        if tokens and (token[0].char in CLOSERS or tokens[-1][-1].char in OPENERS):
            tokens[-1] += token
        else:
            tokens.append(token)
    lines, line, used = [], [], 0.0
    for token in tokens:
        pieces = [token] if measure(token, size) <= width + 1e-6 else [(g,) for g in token]
        for piece in pieces:
            w = measure(piece, size)
            if used + w > width + 1e-6 and line:
                while line and line[-1].char.isspace():
                    line.pop()
                if line:
                    lines.append(line)
                line, used = [], 0.0
            if not line and piece[0].char.isspace():
                continue
            if w > width + 1e-6:
                raise ValueError("A column cannot accommodate a single character")
            line.extend(piece)
            used += w
    if line:
        lines.append(line)
    return lines or [()]


def put(c: Canvas, x: float, y: float, chars, size: float, color=TEXT,
        align: str = "left", emphasize: bool = False) -> None:
    if align != "left":
        x -= measure(chars, size) * (1 if align == "right" else .5)
    for (font, bold), group in groupby(chars, lambda g: (g.font, g.bold)):
        run = list(group)
        ink = EMPH if emphasize and bold else color
        c.setFillColor(ink)
        txt = c.beginText(x, y)
        txt.setFont(font, size)
        if bold and font in ("Han", "Symbols"):
            c.setStrokeColor(ink)
            c.setLineWidth(.029 * size)
            c.setLineJoin(1)
            txt.setTextRenderMode(2)
        txt.textOut("".join(g.char for g in run))
        txt.setTextRenderMode(0)
        c.drawText(txt)
        x += measure(run, size)


def rule(c: Canvas, y: float, color=RULE, width: float = .6) -> None:
    c.setStrokeColor(color)
    c.setLineWidth(width)
    c.line(LEFT, y, W - LEFT, y)


@dataclass
class Item:
    height: float
    draw: Callable
    before: float = 0
    keep: bool = False
    repeat: Item | None = None


def text_items(text: str, kind: str, scale: float) -> list[Item]:
    # Font size, line-height factor, space before, foreground.
    fs, factor, gap, color = {
        "title": (22, 1.39, 0, INK),
        "chapter": (16.4, 1.40, 14, INK),
        "heading": (12.4, 1.43, 12, ACCENT),
        "body": (10.5, 1.61, 6.7, TEXT),
        "note": (9.0, 1.53, 5.0, MUTED),
    }[kind]
    size = fs * scale
    leading = size * factor
    is_head = kind not in ("body", "note")
    inset = 11 if kind == "chapter" else 0
    lines = wrap(rich(text, is_head), size, WIDTH - inset)
    items = []
    for i, row in enumerate(lines):
        def draw(c, top, row=row):
            if kind == "chapter":
                c.setFillColor(ACCENT)
                c.rect(LEFT, top - leading + 2, 3.3, leading - 4, stroke=0, fill=1)
            put(c, LEFT + inset, top - leading / 2 - .326 * size,
                row, size, color, emphasize=not is_head)
        items.append(Item(leading, draw, gap * scale if i == 0 else 0, is_head))
    return items


def column_sizes(data, size: float, padding: float, numeric: list[bool]) -> list[float]:
    """Reserve single-line numeric cells. Give prose the remaining width."""
    preferred, minimum = [], []
    for i, column in enumerate(zip(*data)):
        lengths = [measure(cell, size) for cell in column]
        target = max(size * 2.5, *lengths)
        if numeric[i]:
            low = max(size * 2, *lengths[1:])
        else:
            low = min(target, size * (6 if i == 0 else 4.5))
        minimum.append(low + 2 * padding)
        preferred.append(target + 2 * padding)
    extra = WIDTH - sum(minimum)
    if extra < 0:
        # Narrow, dense tables may require wrapping intervals and long words.
        return [WIDTH * m / sum(minimum) for m in minimum]
    need = sum(preferred) - sum(minimum)
    if need > extra:
        return [m + (p - m) * extra / need for m, p in zip(minimum, preferred)]
    return [p + (extra - need) / len(data[0]) for p in preferred]


def table_items(rows: list[list[str]], scale: float) -> list[Item]:
    n = len(rows[0])
    numeric = [i > 0 and all(re.fullmatch(r"[\d.,%‰~+±=/−–—\-eE×<>≤≥≈()[\] ]*", plain(v))
                             for v in column[1:]) for i, column in enumerate(zip(*rows))]
    data = [[rich(v, j == 0) for v in row] for j, row in enumerate(rows)]
    size = max(7.4, (8.6 if n >= 8 else 9.2) * scale)
    pad = (4.2 if n >= 8 else 6) * scale
    for _ in range(8):
        widths = column_sizes(data, size, pad, numeric)
        if all(not numeric[i] or all(measure(row[i], size) <= w - 2 * pad + 1e-6
                                     for row in data[1:]) for i, w in enumerate(widths)):
            break
        size, pad = max(7.1, size - .22), max(2, pad - .4)
    widths = column_sizes(data, size, pad, numeric)
    leading = size * 1.34
    items = []
    for j, row in enumerate(data):
        cells = [wrap(v, size, w - 2 * pad) for v, w in zip(row, widths)]
        h = max(map(len, cells)) * leading + (8 if j == 0 else 6.7) * scale

        def draw(c, top, h=h, cells=cells, j=j):
            c.setFillColor(INK if j == 0 else (LIGHT if j % 2 == 0 else WHITE))
            c.rect(LEFT, top - h, WIDTH, h, stroke=0, fill=1)
            x = LEFT
            for i, (lines, w) in enumerate(zip(cells, widths)):
                xx = x + w - pad if numeric[i] else x + pad
                y = top - h / 2 + leading * (len(lines) - 1) / 2 - size * .326
                for line in lines:
                    put(c, xx, y, line, size, WHITE if j == 0 else INK,
                        "right" if numeric[i] else "left", j > 0)
                    y -= leading
                x += w
            if j == len(data) - 1:
                rule(c, top - h)
        items.append(Item(h, draw, 8 * scale if j == 0 else 0, j == 0,
                          items[0] if j > 0 else None))
    return items


@lru_cache(None)
def dimensions(path: Path) -> tuple[int, int]:
    return ImageReader(str(path)).getSize()


def figure_items(path: Path, caption: str, scale: float) -> list[Item]:
    iw, ih = dimensions(path)
    width = min(WIDTH * min(1, 1.07 * scale), (SPACE - 90) * iw / ih)
    h = width * ih / iw

    def draw(c, top):
        c.drawImage(str(path), (W - width) / 2, top - h, width, h, mask="auto")
    notes = text_items(caption, "note", scale) if caption else []
    for item in notes[:-1]:
        item.keep = True
    return [Item(h, draw, 9 * scale, bool(notes)), *notes]


def table_cells(line: str) -> list[str]:
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [cell.strip().replace(r"\|", "|") for cell in re.split(r"(?<!\\)\|", line)]


def parse(source: Path, out: Path) -> list[list[tuple]]:
    lines = [line.strip() for line in source.read_text(encoding="utf-8-sig").splitlines()]
    sections = [[]]
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line or line == "---":
            continue
        if line.startswith("## "):
            if any(k == "chapter" for k, _ in sections[-1]):
                sections.append([])
            sections[-1].append(("chapter", line[3:]))
        elif line.startswith("# "):
            sections[-1].append(("title", line[2:]))
        elif line.startswith("### "):
            sections[-1].append(("heading", line[4:]))
        elif re.fullmatch(r"!\[.*?\]\(.+?\)", line):
            caption, filename = re.fullmatch(r"!\[(.*?)\]\((.+?)\)", line).groups()
            path = out / filename
            if not path.exists():
                path = source.parent / filename
            sections[-1].append(("figure", (path, caption)))
        elif "|" in line and i < len(lines) and "|" in lines[i] and all(
                re.fullmatch(r":?-+:?", x) for x in table_cells(lines[i])):
            rows = [table_cells(line)]
            i += 1
            while i < len(lines) and "|" in lines[i]:
                row = table_cells(lines[i])
                if len(row) != len(rows[0]):
                    raise ValueError(f"Inconsistent number of cells on line {i+1}")
                rows.append(row)
                i += 1
            sections[-1].append(("table", rows))
        elif line.startswith("> "):
            sections[-1].append(("note", line[2:]))
        else:
            text = re.sub(r"^[-*] ", "•  ", line)
            while i < len(lines) and lines[i] and not lines[i].startswith(
                    ("#", "|", "![", "> ", "- ", "* ", "---")):
                if i + 1 < len(lines) and "|" in lines[i] and "|" in lines[i + 1]:
                    break
                text += " " + lines[i]
                i += 1
            sections[-1].append(("body", text))
    return [s for s in sections if s]


def layout(section, scale: float) -> list[Item]:
    items = []
    for kind, data in section:
        if kind == "table":
            items.extend(table_items(data, scale))
        elif kind == "figure":
            items.extend(figure_items(*data, scale))
        else:
            items.extend(text_items(data, kind, scale))
    return items


def paginate(section):
    for scale in (1., .98, .96, .94, .92, .90, .88, .86, .84):
        items = layout(section, scale)
        if sum(it.before + it.height for it in items) - items[0].before <= SPACE:
            return [(scale, items)]
    # If a chapter genuinely needs several pages, restore normal typography.
    items = layout(section, 1.)
    pages, page, used = [], [], 0
    for i, item in enumerate(items):
        required = item.height
        k = i
        while k + 1 < len(items) and items[k].keep:
            k += 1
            required += items[k].height + items[k].before
        if page and used + item.before + required > SPACE:
            pages.append((1., page))
            page, used = [], 0
            if item.repeat is not None:
                page.append(item.repeat)
                used = item.repeat.height
        used += item.height + (item.before if page else 0)
        if used > SPACE + .001:
            raise ValueError("A single row exceeds one page. Divide the row into smaller cells.")
        page.append(item)
    return pages + [(1., page)]


def furniture(c: Canvas, number: int, pages: int) -> None:
    y = H - 32
    put(c, LEFT, y, rich("时序链路预测", True), 9.1, INK)
    put(c, LEFT + 67, y, rich("实验报告"), 8.6, MUTED)
    put(c, W - LEFT, y, rich("ROUND  20", True), 9.5, ACCENT, "right")
    rule(c, y - 10)
    c.setLineWidth(1.7)
    c.setStrokeColor(ACCENT)
    c.line(LEFT, y - 10, LEFT + 55, y - 10)
    rule(c, 39)
    put(c, LEFT, 23, rich("Temporal Link Prediction"), 8.4, MUTED)
    put(c, W - LEFT, 23, rich(f"{number:02d}   /   {pages:02d}", True), 8.7, INK, "right")


def render(source: Path, dest: Path) -> None:
    sections = parse(source, dest.parent)
    pages = []
    for chapter, section in enumerate(sections):
        title = next((plain(v) for k, v in section if k == "chapter"), "")
        for idx, (scale, items) in enumerate(paginate(section)):
            pages.append((chapter, title if idx == 0 else "", scale, items))
    if not pages:
        raise ValueError("No content")
    tmp = dest.with_suffix(".tmp.pdf")
    c = Canvas(str(tmp), pagesize=A4, pageCompression=1, invariant=1,
               initialFontName="Latin", lang="zh-CN")
    c.setTitle(next((plain(v) for k, v in sections[0] if k == "title"), "时序链路预测"))
    c.setAuthor("")
    for number, (chapter, title, scale, items) in enumerate(pages, 1):
        if title:
            key = f"chapter-{chapter}"
            c.bookmarkPage(key)
            c.addOutlineEntry(title, key)
        furniture(c, number, len(pages))
        y = TOP
        for i, item in enumerate(items):
            if i:
                y -= item.before
            item.draw(c, y)
            y -= item.height
        if y < BOTTOM - .01:
            raise ValueError(f"Layout overflow on page {number}")
        print(f"Page {number:2d}  scale {scale:.0%}  free {y-BOTTOM:5.1f} pt  {title}")
        c.showPage()
    c.save()
    tmp.replace(dest)
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUT / "ROUND20.pdf")
    args = parser.parse_args()
    render(args.source, args.output)
