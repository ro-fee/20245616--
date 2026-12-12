"""Crop a region, enlarge it and draw a coordinate grid labelled in full-image normalised units.

The screening prompt in the annotation log asks sub-agents to "在裁剪图上画坐标刻度，以便给出
准确的新框". With the grid labelled in the same normalised [0,1] units as the
submission, a corrected box is read straight off the ticks; no crop-to-image
arithmetic is left to the model. The metadata is restore-compatible with
core/geometry.py for pixel boxes as well.
"""
import argparse
import math
from pathlib import Path
from _shared import clip_box, emit, require, sha256, write_json
from PIL import Image, ImageDraw
from render_overlay import font


def nice_step(span):
    """Grid step in normalised units giving ~6-12 lines across `span`."""
    raw = span / 8
    mag = 10 ** math.floor(math.log10(raw))
    return min((s * mag for s in (1, 2, 5, 10)), key=lambda s: abs(raw - s))


def grid_crop(image, region, output, target=1200, boxes=()):
    """region: normalised [x1,y1,x2,y2]; boxes: [(label, normalised box, rgb)] drawn on the crop."""
    src = Path(image).resolve(strict=True)
    with Image.open(src) as opened:
        img = opened.convert("RGB")
    w, h = img.size
    px = clip_box([region[0] * w, region[1] * h, region[2] * w, region[3] * h], w, h)
    crop = img.crop(px)
    scale = max(1.0, target / max(crop.size))
    crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS)
    draw, f = ImageDraw.Draw(crop), font(16)
    to_x = lambda nx: (nx * w - px[0]) * scale
    to_y = lambda ny: (ny * h - px[1]) * scale
    nx1, ny1, nx2, ny2 = px[0] / w, px[1] / h, px[2] / w, px[3] / h
    step = nice_step(max(nx2 - nx1, ny2 - ny1))
    digits = max(2, -math.floor(math.log10(step)))
    v = math.ceil(nx1 / step) * step
    while v <= nx2:
        x = to_x(v)
        draw.line([(x, 0), (x, crop.height)], fill=(255, 255, 0), width=1)
        draw.text((x + 2, 2), f"{v:.{digits}f}", fill=(255, 255, 0), font=f)
        v += step
    v = math.ceil(ny1 / step) * step
    while v <= ny2:
        y = to_y(v)
        draw.line([(0, y), (crop.width, y)], fill=(0, 255, 255), width=1)
        draw.text((2, y + 2), f"{v:.{digits}f}", fill=(0, 255, 255), font=f)
        v += step
    for label, b, color in boxes:
        draw.rectangle([to_x(b[0]), to_y(b[1]), to_x(b[2]), to_y(b[3])], outline=tuple(color), width=3)
        draw.text((to_x(b[0]) + 3, to_y(b[1]) + 3), str(label), fill=tuple(color), font=f)
    target_path = Path(output).resolve()
    require(target_path.suffix.lower() in (".png", ".jpg") and not target_path.exists(), "New .png/.jpg path required")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(target_path, quality=92)
    meta = {"source": str(src), "source_size": [w, h], "crop_xyxy": px, "output_size": list(crop.size),
            "region_norm": [nx1, ny1, nx2, ny2], "grid_step_norm": step, "grid_units": "full-image normalised",
            "output_sha256": sha256(target_path)}
    write_json(target_path.with_suffix(".json"), meta)
    return {"image": str(target_path), **meta}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--region", type=float, nargs=4, required=True, help="normalised x1 y1 x2 y2")
    parser.add_argument("--pad", type=float, default=0.0, help="extra normalised margin around region")
    parser.add_argument("--box", type=float, nargs=4, action="append", default=[], help="normalised box to draw")
    parser.add_argument("--target", type=int, default=1200)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    r = [args.region[0] - args.pad, args.region[1] - args.pad, args.region[2] + args.pad, args.region[3] + args.pad]
    r = [min(1.0, max(0.0, v)) for v in r]
    colors = [(255, 0, 0), (0, 255, 0), (0, 128, 255), (255, 0, 255)]
    emit(grid_crop(args.image, r, args.output, args.target,
                   [(i + 1, b, colors[i % 4]) for i, b in enumerate(args.box)]))
