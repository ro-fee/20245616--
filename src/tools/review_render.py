"""Old-vs-new review render for one proposed fix (the coordinator's review.py in the log).

Left: full frame, old box red, proposed box green, the image's other answers grey.
Right: zoom around old+new with a coordinate grid in full-image normalised units.
A fix is applied only after this render has been viewed (KRT gate, status reviewed).

    python tools/review_render.py --dataset D --submission sub.json --sample-id sample_id \
        --new 0.1 0.2 0.4 0.6 --output RUN/rv/sample_id
    python tools/review_render.py ... --req rv_req.json --output RUN/rv   # [{id, new:[..]|null}]
"""
import argparse
import json
from pathlib import Path
from _shared import emit, load_queries, read_json, require, source_path
from grid_crop import grid_crop
from PIL import Image, ImageDraw


def render_one(dataset, sub, sid, new, out_dir, height=540):
    root, _, queries = load_queries(dataset)
    require(sid in sub and sid in queries, f"Unknown entry {sid}")
    old = sub[sid]["bbox"]
    src = source_path(root, queries[sid])
    with Image.open(src) as opened:
        full = opened.convert("RGB")
    w, h = full.size
    d = ImageDraw.Draw(full)
    stem = Path(queries[sid]["visible"]).stem
    for k, v in sub.items():
        if k != sid and Path(v["visible"]).stem == stem:
            b = v["bbox"]
            d.rectangle([b[0] * w, b[1] * h, b[2] * w, b[3] * h], outline=(150, 150, 150), width=2)
    for b, color in ((old, (255, 0, 0)), (new, (0, 255, 0))):
        if b:
            d.rectangle([b[0] * w, b[1] * h, b[2] * w, b[3] * h], outline=color, width=4)
    full = full.resize((round(w * height / h), height))
    boxes = [b for b in (old, new) if b]
    reg = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
    pad = max(0.03, 0.5 * max(reg[2] - reg[0], reg[3] - reg[1]))
    reg = [max(0.0, reg[0] - pad), max(0.0, reg[1] - pad), min(1.0, reg[2] + pad), min(1.0, reg[3] + pad)]
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    zoom_path = out / f"{sid}_zoom.png"
    if zoom_path.exists():
        zoom_path.unlink()
        zoom_path.with_suffix(".json").unlink(missing_ok=True)
    zoom = grid_crop(src, reg, zoom_path, target=height * 2,
                     boxes=[("old", old, (255, 0, 0))] + ([("new", new, (0, 255, 0))] if new else []))
    with Image.open(zoom["image"]) as z:
        z = z.convert("RGB")
        z = z.resize((round(z.width * height / z.height), height))
    sheet = Image.new("RGB", (full.width + z.width + 6, height), (40, 40, 40))
    sheet.paste(full, (0, 0))
    sheet.paste(z, (full.width + 6, 0))
    sheet.save(out / "review.jpg" if out.name == sid else out / f"{sid}.jpg", quality=90)
    path = out / "review.jpg" if out.name == sid else out / f"{sid}.jpg"
    line = f"{sid} old {[round(v, 3) for v in old]} new {[round(v, 3) for v in new] if new else None} | {queries[sid]['query']}"
    return {"sample_id": sid, "review": str(path), "output": str(out), "summary": line}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--submission", required=True)
    parser.add_argument("--sample-id")
    parser.add_argument("--new", type=float, nargs=4)
    parser.add_argument("--box", type=int, nargs=4, help="same proposal in pixels (lets the gate match it)")
    parser.add_argument("--req", help="JSON list [{id, new:[..]|null}]")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    sub = read_json(args.submission)
    if args.req:
        emit([render_one(args.dataset, sub, r["id"], r.get("new"), args.output) for r in json.load(open(args.req))])
    else:
        require(args.sample_id, "--sample-id or --req required")
        new = args.new
        if args.box and not new:
            root, _, q = load_queries(args.dataset)
            with Image.open(source_path(root, q[args.sample_id])) as im:
                W, H = im.size
            new = [args.box[0] / W, args.box[1] / H, args.box[2] / W, args.box[3] / H]
        emit(render_one(args.dataset, sub, args.sample_id, new, args.output))
