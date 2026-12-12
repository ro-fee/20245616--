"""Draw numbered candidate boxes on the RGB frame (Set-of-Mark prompting, skills s-rank / s-group).

The agent answers with a mark number instead of describing a position; the number
is resolved back to pixel coordinates from marks.json, so no coordinates are
re-typed by the model.
"""
import argparse
from _shared import (boxes_arg, emit, iou, load_boxes, load_queries, new_directory, pixel_box,
                     require, sha256, source_path, write_json)
from PIL import Image, ImageDraw

PALETTE = [(255, 59, 48), (0, 122, 255), (52, 199, 89), (255, 149, 0), (175, 82, 222),
           (255, 204, 0), (90, 200, 250), (255, 45, 85)]


def mark(dataset, sample_id, boxes, output, max_side=1600):
    require(boxes, "At least one candidate box required")
    root, _, queries = load_queries(dataset)
    require(sample_id in queries, "Unknown sample ID")
    path = source_path(root, queries[sample_id])
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    width, height = image.size
    ids = list(boxes)
    for cid in ids:
        pixel_box(boxes[cid], width, height)
    dupes = [[a, b] for i, a in enumerate(ids) for b in ids[i + 1:]
             if iou(boxes[a], boxes[b]) >= 0.7]
    draw = ImageDraw.Draw(image)
    line = max(2, round(max(width, height) / 640))
    for n, cid in enumerate(ids):
        x1, y1, x2, y2 = boxes[cid]
        color = PALETTE[n % len(PALETTE)]
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=line)
        tag = str(cid)
        tw, th = 9 * len(tag) + 6, 16
        ty = y1 - th if y1 >= th else y2
        draw.rectangle((x1, ty, x1 + tw, ty + th), fill=color)
        draw.text((x1 + 3, ty + 2), tag, fill="white")
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side))
    out = new_directory(output, root)
    image.save(out / "marks.jpg", quality=93)
    report = {"sample_id": sample_id, "marks": {cid: boxes[cid] for cid in ids},
              "count": len(ids), "near_duplicates": dupes,
              "source_size": [width, height], "display_size": list(image.size),
              "preview_sha256": sha256(out / "marks.jpg"), "generated_is_not_viewed": True}
    write_json(out / "marks.json", report)
    return {**report, "preview": str(out / "marks.jpg"), "metadata": str(out / "marks.json")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--boxes", help="JSON file {id: [x1,y1,x2,y2]} or a list")
    parser.add_argument("--box", type=int, nargs=4, action="append")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cands = load_boxes(args.boxes) if args.boxes else {}
    start = len(cands)
    cands.update({str(start + i + 1): b for i, b in enumerate(boxes_arg(args.box))})
    emit(mark(args.dataset, args.sample_id, cands, args.output))
