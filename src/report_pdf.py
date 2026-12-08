"""Render the Markdown reports in reports/ to PDF with matplotlib.

Supports the small Markdown subset the reports use: #/##/### headings,
paragraphs with **bold**, "- " bullets, pipe tables, images written as
![width](path) with width a fraction of the text width, and
<!-- pagebreak -->. matplotlib is already a dependency, so this avoids
adding a PDF library.

Usage (from project root):
    python -m src.report_pdf
"""

import re

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties

from src.config import ROOT

matplotlib.use("Agg")

DOCUMENTS = ["report", "loom_prep"]

PAGE_W, PAGE_H = 595, 842  # A4 in points
MARGIN = 56
TEXT_W = PAGE_W - 2 * MARGIN
BODY_SIZE = 9.5
LEADING = 1.38  # line height as a multiple of font size
HEADING_SIZES = {1: 17, 2: 12.5, 3: 10.5}
TABLE_SIZE = 8.0
MIN_TABLE_SIZE = 6.0
KEEP_WITH_NEXT = 90  # points of room a heading needs below it, so it never ends a page
TEXT, MUTED, RULE, ACCENT = "#191919", "#666666", "#d0d0d0", "#1f5fa8"

# Measured at 720 dpi and divided by 10: Agg rounds extents to whole pixels,
# which at 72 dpi would add up to a point of false width per word.
MEASURE_DPI = 720
MEASURE = RendererAgg(10, 10, MEASURE_DPI)


def text_width(text: str, size: float, bold: bool = False) -> float:
    """Rendered width of text in points."""
    prop = FontProperties(size=size, weight="bold" if bold else "normal")
    return MEASURE.get_text_width_height_descent(text, prop, ismath=False)[0] * 72 / MEASURE_DPI


def plain(text: str) -> str:
    """Escape characters matplotlib treats as maths markup."""
    return text.replace("$", r"\$")


def styled_words(text: str) -> list[list[tuple[str, bool]]]:
    """Split text into words, each a list of (segment, is_bold) pieces.

    A word can mix styles, e.g. "**data**:" keeps the colon attached.
    Single * (italics) and backticks are dropped; the PDF has no italics.
    """
    words, bold = [], False
    for token in text.replace("`", "").split():
        segments = []
        for i, piece in enumerate(token.split("**")):
            if i > 0:
                bold = not bold
            piece = piece.replace("*", "")
            if piece:
                segments.append((piece, bold))
        if segments:
            words.append(segments)
    return words


class Page:
    """Tracks the current figure and the vertical cursor while laying out."""

    def __init__(self, pdf: PdfPages):
        self.pdf = pdf
        self.number = 0
        self.fig = None
        self.new()

    def new(self) -> None:
        if self.fig is not None:
            self.finish()
        self.number += 1
        self.fig = plt.figure(figsize=(PAGE_W / 72, PAGE_H / 72))
        self.y = PAGE_H - MARGIN

    def finish(self) -> None:
        self.fig.text(0.5, 24 / PAGE_H, str(self.number), ha="center", fontsize=8, color=MUTED)
        self.pdf.savefig(self.fig)
        plt.close(self.fig)

    def need(self, height: float) -> None:
        if self.y - height < MARGIN:
            self.new()

    def text(self, x: float, y: float, s: str, color: str = TEXT, **kwargs) -> None:
        self.fig.text(x / PAGE_W, y / PAGE_H, plain(s), va="baseline", color=color, **kwargs)


def draw_words(page: Page, words, x0: float, width: float, size: float) -> None:
    """Greedy word wrap with mixed bold, one line at a time."""
    # a lone space measures as almost nothing, so take it from between two letters
    space = text_width("a a", size) - text_width("aa", size)
    lines, line, line_w = [], [], 0.0
    for word in words:
        w = sum(text_width(text, size, bold) for text, bold in word)
        if line and line_w + space + w > width:
            lines.append(line)
            line, line_w = [], 0.0
        line_w += w + (space if line else 0)
        line.append(word)
    if line:
        lines.append(line)
    for line in lines:
        page.need(size * LEADING)
        page.y -= size * LEADING
        x = x0
        for word in line:
            for text, bold in word:
                page.text(x, page.y, text, fontsize=size, fontweight="bold" if bold else "normal")
                x += text_width(text, size, bold)
            x += space


def draw_heading(page: Page, level: int, text: str) -> None:
    size = HEADING_SIZES[level]
    page.need(size * 3.2 + KEEP_WITH_NEXT)
    page.y -= size * (1.0 if page.y > PAGE_H - MARGIN - 1 else 1.6)
    colour = ACCENT if level < 3 else TEXT
    page.text(MARGIN, page.y, text, fontsize=size, fontweight="bold", color=colour)
    page.y -= size * 0.5


def draw_table(page: Page, rows: list[list[str]]) -> None:
    """Simple grid: bold header, thin rules; font shrinks until the table fits."""
    cells = [[re.sub(r"[*`]", "", c).strip() for c in row] for row in rows]
    size = TABLE_SIZE
    while True:
        widths = [
            max(text_width(row[i], size, bold=(r == 0)) for r, row in enumerate(cells)) + 10
            for i in range(len(cells[0]))
        ]
        if sum(widths) <= TEXT_W or size <= MIN_TABLE_SIZE:
            break
        size -= 0.25
    row_h = size * 1.75
    page.need(row_h * min(len(cells), 4) + 6)
    page.y -= 4
    for r, row in enumerate(cells):
        page.need(row_h)
        page.y -= row_h
        x = MARGIN
        for cell, w in zip(row, widths, strict=True):
            page.text(
                x + 4,
                page.y + size * 0.55,
                cell,
                fontsize=size,
                fontweight="bold" if r == 0 else "normal",
            )
            x += w
        line_colour, line_w = (TEXT, 0.8) if r == 0 else (RULE, 0.4)
        page.fig.add_artist(
            plt.Line2D(
                [MARGIN / PAGE_W, (MARGIN + sum(widths)) / PAGE_W],
                [page.y / PAGE_H] * 2,
                color=line_colour,
                linewidth=line_w,
            )
        )
    page.y -= 8


def draw_image(page: Page, width_fraction: float, path: str) -> None:
    image = plt.imread(ROOT / path)
    w = TEXT_W * width_fraction
    h = w * image.shape[0] / image.shape[1]
    page.need(h + 8)
    page.y -= h + 4
    ax = page.fig.add_axes(
        [(MARGIN + (TEXT_W - w) / 2) / PAGE_W, page.y / PAGE_H, w / PAGE_W, h / PAGE_H]
    )
    ax.imshow(image)
    ax.axis("off")
    page.y -= 6


def render(markdown: str, out_path) -> int:
    """Lay out one Markdown document; returns the page count."""
    lines = markdown.splitlines()
    with PdfPages(out_path) as pdf:
        page = Page(pdf)
        i = 0
        while i < len(lines):
            line = lines[i].rstrip()
            if line.startswith("|"):
                block = []
                while i < len(lines) and lines[i].startswith("|"):
                    if not re.match(r"^\|[\s:|-]+\|$", lines[i].strip()):
                        block.append(lines[i].strip().strip("|").split("|"))
                    i += 1
                draw_table(page, block)
                continue
            heading = re.match(r"^(#{1,3}) (.*)", line)
            image = re.match(r"^!\[([\d.]*)\]\((.*)\)", line)
            if heading:
                draw_heading(page, len(heading.group(1)), heading.group(2))
            elif image:
                draw_image(page, float(image.group(1) or 1), image.group(2))
            elif line == "<!-- pagebreak -->":
                page.new()
            elif line.startswith("- "):
                page.y -= 1.5
                page.need(BODY_SIZE * LEADING)
                page.text(MARGIN + 4, page.y - BODY_SIZE * LEADING, "•", fontsize=BODY_SIZE)
                draw_words(page, styled_words(line[2:]), MARGIN + 16, TEXT_W - 16, BODY_SIZE)
            elif line:
                if lines[i - 1].startswith("- "):
                    page.y -= BODY_SIZE * 0.6
                paragraph = [line]
                while (
                    i + 1 < len(lines)
                    and lines[i + 1].strip()
                    and not re.match(r"^(#|- |\||!\[|<!--)", lines[i + 1])
                ):
                    i += 1
                    paragraph.append(lines[i].strip())
                draw_words(page, styled_words(" ".join(paragraph)), MARGIN, TEXT_W, BODY_SIZE)
                page.y -= BODY_SIZE * 0.6
            i += 1
        page.finish()
        return page.number


def main() -> None:
    for name in DOCUMENTS:
        source = ROOT / "reports" / f"{name}.md"
        pages = render(source.read_text(encoding="utf-8"), ROOT / "reports" / f"{name}.pdf")
        print(f"Wrote reports/{name}.pdf ({pages} pages)")


if __name__ == "__main__":
    main()
