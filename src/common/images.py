from __future__ import annotations

import pathlib

from PIL import Image, ImageDraw


def load_rgb(path) -> Image.Image:
    return Image.open(path).convert("RGB")


def resize_long_side(img: Image.Image, n: int | None, allow_upscale: bool = False) -> Image.Image:
    if not n:
        return img
    w, h = img.size
    s = n / max(w, h)
    if s >= 1 and not allow_upscale:
        return img
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)


def save_jpeg(img, path, q: int = 90) -> None:
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img)
    img.convert("RGB").save(path, "JPEG", quality=q)


def contact_sheet(paths, cols: int = 5, thumb: int = 192, captions=None) -> Image.Image:
    """Grid of thumbnails (optionally captioned) as one PIL image."""
    paths = list(paths)
    rows = max(1, -(-len(paths) // cols))
    cap_h = 14 if captions else 0
    sheet = Image.new("RGB", (cols * thumb, rows * (thumb + cap_h)), (20, 20, 20))
    d = ImageDraw.Draw(sheet)
    for i, p in enumerate(paths):
        im = p if isinstance(p, Image.Image) else load_rgb(p)
        im = im.copy()
        im.thumbnail((thumb, thumb))
        x, y = (i % cols) * thumb, (i // cols) * (thumb + cap_h)
        sheet.paste(im, (x, y))
        if captions:
            d.text((x + 2, y + thumb + 1), str(captions[i])[: thumb // 6], fill=(255, 255, 255))
    return sheet
