import base64
import io
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
from pypdf import PdfReader, PdfWriter
from renderer import IDS, TIMES, ramp_values, render
from reportlab import rl_config
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

OUT = Path(__file__).resolve().parent / "figures"
WIDTH, HEIGHT = 252 * 72 / 72.27, 259.9


def fonts():
    paths = [
        Path(os.getenv("FONT_DIR", ".")),
        Path(os.getenv("WINDIR", ".")) / "Fonts",
        Path("/System/Library/Fonts/Supplemental"),
        Path("/usr/share/fonts/truetype/liberation2"),
    ]
    for folder in paths:
        for face, regular, bold in [
            ("Arial", "arial.ttf", "arialbd.ttf"),
            ("Arial", "Arial.ttf", "Arial Bold.ttf"),
            ("Liberation Sans", "LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"),
        ]:
            if (folder / regular).is_file() and (folder / bold).is_file():
                fm.registerFont(TTFont("R", str(folder / regular)))
                fm.registerFont(TTFont("B", str(folder / bold)))
                return face, "R", "B"
    return "Helvetica", "Helvetica", "Helvetica-Bold"


def draw():
    face, regular, bold = fonts()
    rl_config.useA85 = 0
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf, pagesize=(WIDTH, HEIGHT), invariant=1, initialFontName=regular)
    pdf.setLineJoin(1)
    svg = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{WIDTH * 25.4 / 72:.7f}mm" height="{HEIGHT * 25.4 / 72:.7f}mm" viewBox="0 0 {WIDTH} {HEIGHT}">'
        ),
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    def label(x, y, text, size=6, heavy=True, left=False):
        font = bold if heavy else regular
        if not left:
            x -= fm.stringWidth(text, font, size) / 2
        y += 0.337 * size
        pdf.setFont(font, size)
        pdf.drawString(x, HEIGHT - y, text)
        svg.append(
            f'<text x="{x}" y="{y}" font-family="{face}" font-weight="{700 if heavy else 400}" font-size="{size}">{text}</text>'
        )

    def line(x, y, x2, y2, width):
        pdf.setLineWidth(width)
        pdf.line(x, HEIGHT - y, x2, HEIGHT - y2)
        svg.append(
            f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="black" stroke-width="{width}"/>'
        )

    left, right = 48.8, WIDTH - 0.65
    centers = left + (right - left) * (np.arange(len(TIMES)) + 0.5) / len(TIMES)
    label(16.6, 10, "Method")
    label(41, 10, "ID")
    label((left + right) / 2, 4.9, "Time from passage center (s)", 7)
    line(left, 10, right, 10, 0.5)
    for x, t in zip(centers, TIMES):
        label(x, 15.25, f"{t:g}".replace("-", "−"), heavy=False)
    line(0.55, 20, right, 20, 0.72)
    for i, words in enumerate([("RSSI", "match"), ("w/o", "MASS"), ("Full", "model")]):
        y = 22.2 + 74.6 * i
        if i:
            line(0.55, y - 2.5, right, y - 2.5, 0.56)
        line(33, y + 0.5, 33, y + 69.1, 0.42)
        label(16.6, y + 30.8, words[0], 7)
        label(16.6, y + 38.8, words[1], 7)
        for j, name in enumerate(IDS):
            label(41, y + 17 + j * 35.6, name)
    line(0.55, 242.9, right, 242.9, 0.72)

    h = 34
    w = h * 0.644
    for (method, person, window), image in render():
        x = centers[window] - w / 2
        y = 22.2 + 74.6 * method + 35.6 * person
        pdf.drawImage(ImageReader(image), x, HEIGHT - y - h, w, h)
        stream = io.BytesIO()
        image.save(stream, format="PNG", compress_level=5)
        encoded = base64.b64encode(stream.getvalue()).decode()
        svg.append(
            f'<image x="{x}" y="{y}" width="{w}" height="{h}" xlink:href="data:image/png;base64,{encoded}"/>'
        )

    for group, (text, x) in enumerate(zip((*IDS, "Other IDs"), (9, 85, 158))):
        label(x, 250.9, text, left=True)
        x += fm.stringWidth(text, bold, 6) + 4
        pdf.saveState()
        step = 48 / 121
        for j, color in enumerate(ramp_values(np.linspace(0, 1, 121), group)):
            ink = "#{:02X}{:02X}{:02X}".format(*np.rint(color * 255).astype(int))
            pdf.setFillColor(ink)
            pdf.rect(x + j * step, 6, step + 0.035, 6, stroke=0, fill=1)
            svg.append(
                f'<rect x="{x + j * step}" y="247.9" width="{step + 0.035}" height="6" fill="{ink}"/>'
            )
        pdf.setLineWidth(0.48)
        pdf.rect(x, 6, 48, 6)
        pdf.restoreState()
        svg.append(
            f'<rect x="{x}" y="247.9" width="48" height="6" fill="none" stroke="black" stroke-width=".48"/>'
        )

    OUT.mkdir(exist_ok=True)
    pdf.save()
    writer = PdfWriter()
    writer.add_page(PdfReader(buf).pages[0])
    writer.metadata = None
    writer.write(str(OUT / "RF-gait.pdf"))
    writer.close()
    (OUT / "RF-gait.svg").write_text("\n".join(svg + ["</svg>"]), encoding="utf-8")


if __name__ == "__main__":
    draw()