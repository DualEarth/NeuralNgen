"""Render the Markdown report with fixed page headings, tables and figures.

Run with /usr/bin/python3 on the GB10 workstation. Requires ReportLab and
DejaVu fonts. The review document remains readable in plain Markdown.
"""

import html
import os
import re
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "regional_training_report.md"
W, H = letter
X, RIGHT, TOP = 48, W - 48, H - 73
WIDTH = RIGHT - X
INK, BODY, TEAL = "#143146", "#213d4e", "#006e64"
GREY, LINE, FAINT = "#496575", "#c8dadc", "#f1f6f6"
FONT = Path("/usr/share/fonts/truetype/dejavu")
for name, filename in [
    ("DS", "DejaVuSans.ttf"),
    ("DB", "DejaVuSans-Bold.ttf"),
    ("DM", "DejaVuSansMono.ttf"),
]:
    pdfmetrics.registerFont(TTFont(name, str(FONT / filename)))
pdfmetrics.registerFontFamily(
    "DS", normal="DS", bold="DB", italic="DS", boldItalic="DB"
)


def rich(text):
    s = html.escape(text, quote=False)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<font color="#006e64">\1</font>', s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    return re.sub(r"`([^`]+)`", r'<font name="DM" size="9.2">\1</font>', s)


def elements(lines):
    stream = iter(lines)
    for line in stream:
        if not line:
            continue
        if line.startswith("### "):
            yield "heading", line[4:]
        elif line.startswith("```"):
            yield "code", list(iter(lambda: next(stream), "```"))
        elif line.startswith("|"):
            table = [line]
            for row in stream:
                if not row:
                    break
                assert row.startswith("|"), row
                table.append(row)
            yield (
                "table",
                [
                    [t.strip() for t in r.strip("|").split("|")]
                    for i, r in enumerate(table)
                    if i != 1
                ],
            )
        elif line.startswith("!["):
            yield "image", re.fullmatch(r"!\[.*?\]\((.+)\)", line).group(1)
        elif line.startswith("> "):
            yield "callout", line[2:]
        elif line.startswith("- "):
            yield "bullet", line[2:]
        elif line.startswith("*") and line.endswith("*") and not line.startswith("**"):
            yield "caption", line[1:-1]
        else:
            yield "text", line


class Page:
    def __init__(self, c, title, num, count):
        self.c = c
        self.y = TOP
        self.num = num
        self.text(X, H - 42, "NEURALNGEN", "DB", 9, TEAL)
        self.text(X + 83, H - 42, "/    DISTRIBUTED HYDROLOGY", "DS", 8.3, GREY)
        self.text(RIGHT, H - 42, "28 DEC 2026    /    APPENDIX A", "DB", 8, GREY, True)
        self.line(H - 53)
        self.line(42)
        self.text(
            X,
            26,
            "NextGen   /   OWP LSTM     ·     Source data and development pilots",
            "DS",
            8,
            GREY,
        )
        self.text(RIGHT, 26, f"A{num}   /   A{count}", "DB", 8, TEAL, True)
        c.bookmarkPage(f"section{num}")
        c.addOutlineEntry(title, f"section{num}", level=0)
        self.para(
            title,
            size=22 if num > 1 else 25,
            leading=28 if num > 1 else 32,
            font="DB",
            color=INK,
            gap=10,
        )

    def text(self, x, y, s, font, size, color, right=False):
        self.c.setFont(font, size)
        self.c.setFillColor(HexColor(color))
        (self.c.drawRightString if right else self.c.drawString)(x, y, s)

    def line(self, y):
        self.c.setStrokeColor(HexColor(LINE))
        self.c.setLineWidth(0.6)
        self.c.line(X, y, RIGHT, y)

    def para(
        self,
        s,
        size=10.35,
        leading=15.3,
        gap=8,
        font="DS",
        color=BODY,
        indent=0,
        callout=False,
    ):
        style = ParagraphStyle(
            "p",
            fontName=font,
            fontSize=size,
            leading=leading,
            textColor=HexColor(color),
        )
        p = Paragraph(rich(s), style)
        _, h = p.wrap(WIDTH - 2 * indent, 800)
        if callout:
            self.c.setFillColor(HexColor(FAINT))
            self.c.rect(X, self.y - h - 20, WIDTH, h + 20, fill=1, stroke=0)
            self.c.setFillColor(HexColor(TEAL))
            self.c.rect(X, self.y - h - 20, 2, h + 20, fill=1, stroke=0)
            self.y -= 10
        self.y -= h
        p.drawOn(self.c, X + indent, self.y)
        self.y -= gap + 10 * callout

    def table(self, rows):
        n = len(rows[0])
        assert all(len(row) == n for row in rows)
        size = 9.25
        while True:
            widths = [
                max(
                    pdfmetrics.stringWidth(row[j], "DB" if i == 0 else "DS", size)
                    for i, row in enumerate(rows)
                )
                for j in range(n)
            ]
            if sum(widths) + 15 * n <= WIDTH:
                break
            size -= 0.15
            if size < 7.5:
                raise ValueError(f"Table too wide on page {self.num}: {rows[0]}")
        gap = (WIDTH - sum(widths)) / n
        self.y -= 2
        for i, row in enumerate(rows):
            height = size + 11 if len(rows) < 11 else size + 8
            self.y -= height
            if i % 2 == 0:
                self.c.setFillColor(HexColor(FAINT if i else INK))
                self.c.rect(X, self.y, WIDTH, height, stroke=0, fill=1)
            if i and rows[0][0] == "PDF pages":
                page = int(row[0].split("–")[0])
                self.c.linkRect(
                    row[1],
                    f"section{page}",
                    Rect=(X, self.y, RIGHT, self.y + height),
                    relative=0,
                    thickness=0,
                )
            x = X
            for j, txt in enumerate(row):
                align_right = j != 0 and rows[0][0] not in ("PDF pages", "Check")
                x0 = x + gap / 2 + (widths[j] if align_right else 0)
                self.text(
                    x0,
                    self.y + (height - size) * 0.5 + 1.7,
                    txt,
                    "DB" if not i else "DS",
                    size,
                    "#ffffff" if not i else BODY,
                    align_right,
                )
                x += widths[j] + gap
        self.line(self.y)
        self.y -= 10

    def block(self, key, obj):
        if key == "text":
            self.para(obj)
        elif key == "heading":
            self.y -= 5
            self.para(obj, size=13, leading=17, font="DB", color=TEAL, gap=5)
        elif key == "bullet":
            self.text(X + 1, self.y - 11, "•", "DB", 10, TEAL)
            self.para(obj, indent=13, gap=5)
        elif key == "callout":
            self.para(
                obj, size=10.9, leading=16.3, indent=12, callout=True, color=INK, gap=12
            )
        elif key == "caption":
            self.para(obj, size=9.0, leading=12.8, color=GREY)
        elif key == "code":
            self.c.setFillColor(HexColor(INK))
            self.c.rect(
                X,
                self.y - 18 - 13 * len(obj),
                WIDTH,
                18 + 13 * len(obj),
                fill=1,
                stroke=0,
            )
            for row in obj:
                assert pdfmetrics.stringWidth(row, "DM", 8.8) < WIDTH - 16, row
                self.text(X + 9, self.y - 17, row, "DM", 8.8, "#ffffff")
                self.y -= 13
            self.y -= 28
        elif key == "table":
            self.table(obj)
        elif key == "image":
            im = ImageReader(str(ROOT / obj))
            w, h = im.getSize()
            ratio = min(330 / h, WIDTH / w)
            self.y -= h * ratio + 6
            self.c.drawImage(
                im, (W - w * ratio) / 2, self.y, w * ratio, h * ratio, mask="auto"
            )
            self.y -= 6


def main():
    # Match the dated TeX build when rendering the appendix on its own.
    os.environ.setdefault("SOURCE_DATE_EPOCH", "1798416000")
    data = INPUT.read_text(encoding="utf8").strip()
    assert data.startswith("# ") and "—" not in data
    sections = [s.splitlines() for s in data[2:].split("\n## ")]
    dest = ROOT.parent / "manuscript/build/diagnostics.pdf"
    dest.parent.mkdir(exist_ok=True, parents=True)
    c = Canvas(str(dest), pagesize=letter, pageCompression=1, invariant=1)
    c.setTitle(sections[0][0])
    c.setAuthor("NeuralNgen development review")
    overflow = []
    for num, (title, *lines) in enumerate(sections, start=1):
        p = Page(c, title, num, len(sections))
        for kind, item in elements(lines):
            p.block(kind, item)
        left = p.y - 48
        print(f"{num:02d}  {left:6.1f} pt  {title}")
        if left < 0:
            overflow.append(num)
        c.showPage()
    if overflow:
        raise ValueError(f"Overflow on pages {overflow}")
    c.save()
    # The printed pages retain their original numbering in the combined report.
    with dest.with_suffix(".tex").open("w", encoding="utf8") as index:
        for n, (title, *_) in enumerate(sections, start=1):
            if re.search(r"[\\{}$&%#_^~]", title):
                raise ValueError(f"Escape TeX characters in heading {title!r}")
            print(rf"\appendixpage{{{n}}}{{{title}}}", file=index)


if __name__ == "__main__":
    main()
