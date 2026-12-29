"""Optional studio textures. Keeps jade and ocean intact for paired comparisons."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

STYLES = {
    "ink": ("#faf3da", "#19304f", "#a22920"),
    "ivory": ("#f7f7eb", "#063e32", "#c13e20"),
}


def create(dest, style, font_path, index=0):
    paper, ink, red = STYLES[style]
    regular = ImageFont.truetype(str(font_path), 248, index=index)
    dest = dest / style
    dest.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).resolve().parents[2] / "build/virtual/faces"
    for suit in "WBT":
        for i in range(1, 10):
            im = Image.new("RGB", (480, 660), paper)
            if suit == "W":
                draw = ImageDraw.Draw(im)
                for text, y, color in [
                    ("一二三四五六七八九"[i - 1], 178, ink),
                    ("萬" if style == "ink" else "万", 465, red),
                ]:
                    l, t, r, b = draw.textbbox((0, 0), text, font=regular)
                    draw.text(
                        (240 - (l + r) / 2, y - (t + b) / 2),
                        text,
                        font=regular,
                        fill=color,
                        stroke_width=3,
                    )
            else:
                with Image.open(src / f"{suit}{i}.png") as ref:
                    base = ref.convert("RGB")
                size = (423, 608) if style == "ink" else (448, 570)
                img = base.resize(size, Image.Resampling.LANCZOS).filter(
                    ImageFilter.MinFilter(5 if style == "ink" else 3)
                )
                im.paste(img, ((480 - size[0]) // 2, (660 - size[1]) // 2))
            im.save(dest / f"{suit}{i}.png")


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest", type=Path)
    cli.add_argument("style", choices=STYLES)
    cli.add_argument("font_path", type=Path)
    cli.add_argument("--index", type=int, default=0)
    create(**vars(cli.parse_args()))
