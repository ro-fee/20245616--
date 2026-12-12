"""Draw every answer of one image as numbered coloured boxes, plus the query list (screening input).

Outputs, as used by the Visual check / Screen sub-agents in the annotation log:
    <out>/<image_id>.jpg   visible frame with numbered boxes (1920x1080 kept)
    <out>/<image_id>.txt   one line per box: "编号. 条目id bbox=[x1,y1,x2,y2]归一化: 查询文本"
The submission is a JSON object keyed by entry id with {visible, ..., query, bbox}.
"""
import argparse
import json
from pathlib import Path
from _shared import emit, load_queries, read_json, require, source_path
from PIL import Image, ImageDraw, ImageFont

PALETTE = [(255, 0, 0), (0, 200, 0), (0, 120, 255), (255, 200, 0), (0, 230, 230), (255, 0, 255),
           (255, 128, 0), (160, 80, 255), (255, 255, 255), (128, 255, 0), (255, 105, 180), (0, 0, 0)]


def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def image_entries(queries, submission, image_id):
    ids = sorted(k for k, v in queries.items() if Path(v["visible"]).stem == image_id)
    return [(k, submission[k]["bbox"], queries[k]["query"]) for k in ids if k in submission]


def render(dataset, submission, image_id, out_dir, quality=88):
    root, _, queries = load_queries(dataset)
    entries = image_entries(queries, submission, image_id)
    require(entries, f"No entries for image {image_id}")
    with Image.open(source_path(root, queries[entries[0][0]])) as opened:
        img = opened.convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    line, f = max(2, round(w / 480)), font(max(14, round(w / 60)))
    lines = []
    for n, (eid, b, q) in enumerate(entries, 1):
        color = PALETTE[(n - 1) % len(PALETTE)]
        x1, y1, x2, y2 = b[0] * w, b[1] * h, b[2] * w, b[3] * h
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line)
        ty = y1 - f.size - 4 if y1 > f.size + 4 else y2 + 2
        draw.rectangle([x1, ty, x1 + f.size * (len(str(n)) * 0.7 + 0.6), ty + f.size + 2], fill=(0, 0, 0))
        draw.text((x1 + 3, ty), str(n), fill=color, font=f)
        lines.append(f"{n}. {eid} bbox=[{', '.join(f'{v:.4f}' for v in b)}]: {q}")
    out = Path(out_dir).resolve()
    require(not out.is_relative_to(root), "Output must be outside the dataset")
    out.mkdir(parents=True, exist_ok=True)
    img.save(out / f"{image_id}.jpg", quality=quality)
    (out / f"{image_id}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"image": str(out / f"{image_id}.jpg"), "list": str(out / f"{image_id}.txt"), "boxes": len(lines)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--submission", required=True, help="queries.json with bbox (object keyed by id)")
    parser.add_argument("--image-id", nargs="+", required=True, help="image stems, e.g. 001270")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    sub = read_json(args.submission)
    emit([render(args.dataset, sub, i, args.output) for i in args.image_id])
