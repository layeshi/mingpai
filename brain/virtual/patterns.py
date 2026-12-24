"""Create the missing sparrow and a second physical tile set from drawing primitives."""

from pathlib import Path
import sys, random

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mats import tile, Image, ImageDraw, center, font, red, blue, jade, cream


def sparrow(alt):
    im = Image.new("RGB", (480, 660), cream)
    d = ImageDraw.Draw(im)
    body, wing = (blue, jade) if alt else (jade, blue)
    for i in range(3):
        d.polygon([(270, 320), (416, 535 + i * 36), (320 - i * 46, 473)], body)
    d.ellipse((91, 179, 345, 444), body)
    d.ellipse((91, 110, 247, 267), body)
    d.polygon([(100, 154), (37, 193), (109, 194)], red)
    d.ellipse((125, 146, 169, 190), cream)
    d.ellipse((130, 152, 157, 180), blue)
    d.ellipse((131, 226, 329, 416), cream)
    d.polygon([(153, 256), (221, 245), (378, 454), (195, 355)], wing)
    for j in range(3):
        d.line([(186 + j * 21, 275), (230 + j * 34, 340)], cream, width=5)
    for x in (155, 218):
        d.line([(x, 419), (x - 11, 486), (x - 52, 495)], red, width=10)
    d.line([(48, 505), (301, 480)], body, width=11)
    if alt:
        for x in (150, 180, 210):
            d.polygon([(170, 122), (x, 63), (x + 16, 80)], red)
    return im


def draw():
    for style in ("jade", "ocean"):
        dest = Path("build/virtual") / ("faces" if style == "jade" else "ocean")
        dest.mkdir(exist_ok=True, parents=True)
        for s, key in zip("WBT", "wpb"):
            for n in range(1, 10):
                if s == "T" and n == 1:
                    im = sparrow(style == "ocean")
                elif style == "ocean" and s == "W":
                    im = Image.new("RGB", (480, 660), cream)
                    d = ImageDraw.Draw(im)
                    center(
                        d,
                        240,
                        165,
                        "一二三四五六七八九"[n - 1],
                        font(265, "song"),
                        blue,
                        4,
                    )
                    center(d, 240, 463, "萬", font(288, "song"), red, 4)
                else:
                    im = tile(key + str(n))
                if style == "ocean":
                    rng = random.Random(s + str(n))
                    d = ImageDraw.Draw(im)
                    for _ in range(320):
                        x = rng.randrange(480)
                        y = rng.randrange(660)
                        d.line((x, y, x + 4, y - 3), fill="#dfd6be", width=1)
                im.save(dest / f"{s}{n}.png")


if __name__ == "__main__":
    draw()
