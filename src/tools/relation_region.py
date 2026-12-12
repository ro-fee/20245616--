"""Turn an anchor box and a spatial relation into a search region and candidate scores (skill s-anchor).

Direction score of candidate j around anchor a (image y axis points down):
    s_dir = max(0, cos(theta_j - theta_rel)),  theta_j = atan2(-(cy_j - cy_a), cx_j - cx_a)
A distance decay keeps far-away objects from outranking adjacent ones:
    s = s_dir * exp(-d_j / (lambda * diag_a))
`behind` / `in_front` cannot be decided in 2D; they are scored as `near` and flagged
for depth_order.py.
"""
import argparse
import math
from _shared import (area, boxes_arg, center, clip_box, containment, emit, iou, load_boxes,
                     load_queries, new_directory, pixel_box, require, sha256, source_path,
                     write_json)
from PIL import Image, ImageDraw

ANGLE = {"left": math.pi, "right": 0.0, "above": math.pi / 2, "below": -math.pi / 2}
DIRECTIONAL = set(ANGLE)
SUPPORTED = DIRECTIONAL | {"between", "near", "behind", "in_front", "holding"}


def region(anchor, relation, width, height, anchor2=None, reach=3.0):
    x1, y1, x2, y2 = anchor
    w, h = x2 - x1, y2 - y1
    if relation == "left":
        box = [x1 - reach * max(w, h), y1 - h, x1 + 0.25 * w, y2 + h]
    elif relation == "right":
        box = [x2 - 0.25 * w, y1 - h, x2 + reach * max(w, h), y2 + h]
    elif relation == "above":
        box = [x1 - w, y1 - reach * max(w, h), x2 + w, y1 + 0.25 * h]
    elif relation == "below":
        box = [x1 - w, y2 - 0.25 * h, x2 + w, y2 + reach * max(w, h)]
    elif relation == "between":
        require(anchor2 is not None, "`between` needs --anchor2")
        box = [min(x1, anchor2[0]), min(y1, anchor2[1]), max(x2, anchor2[2]), max(y2, anchor2[3])]
    else:
        box = [x1 - w, y1 - h, x2 + w, y2 + h]
    return clip_box(box, width, height)


def score(cand, anchor, relation, anchor2=None, decay=2.5):
    (cx, cy), (ax, ay) = center(cand), center(anchor)
    diag = math.hypot(anchor[2] - anchor[0], anchor[3] - anchor[1])
    if relation == "between":
        (bx, by) = center(anchor2)
        vx, vy = bx - ax, by - ay
        t = ((cx - ax) * vx + (cy - ay) * vy) / max(1e-9, vx * vx + vy * vy)
        off = abs((cx - ax) * vy - (cy - ay) * vx) / max(1e-9, math.hypot(vx, vy))
        return max(0.0, 1 - abs(t - 0.5) * 2) * math.exp(-off / max(1.0, diag))
    dist = math.hypot(cx - ax, cy - ay)
    near = math.exp(-dist / max(1.0, decay * diag))
    if relation in DIRECTIONAL:
        theta = math.atan2(-(cy - ay), cx - ax)
        return max(0.0, math.cos(theta - ANGLE[relation])) * near
    return near


def run(dataset, sample_id, anchor, relation, output, anchor2=None, candidates=None):
    require(relation in SUPPORTED, f"Unsupported relation: {relation}")
    root, _, queries = load_queries(dataset)
    require(sample_id in queries, "Unknown sample ID")
    path = source_path(root, queries[sample_id])
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    width, height = image.size
    pixel_box(anchor, width, height)
    if anchor2:
        pixel_box(anchor2, width, height)
    search = region(anchor, relation, width, height, anchor2)
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle(search, fill=(255, 220, 0, 60), outline=(255, 200, 0, 255), width=3)
    for a in filter(None, [anchor, anchor2]):
        draw.rectangle((a[0], a[1], a[2] - 1, a[3] - 1), outline=(0, 200, 0, 255), width=3)
    scored = []
    for cid, box in (candidates or {}).items():
        pixel_box(box, width, height)
        s = 0.0 if iou(box, anchor) >= 0.3 or containment(box, anchor) > 0.9 else \
            score(box, anchor, relation, anchor2)
        scored.append({"id": cid, "bbox_px": box, "score": round(s, 4),
                       "in_region": containment(box, search) >= 0.5,
                       "overlaps_anchor": iou(box, anchor) >= 0.3})
        draw.rectangle((box[0], box[1], box[2] - 1, box[3] - 1), outline=(0, 120, 255, 255), width=2)
        draw.text((box[0] + 3, box[1] + 2), cid, fill=(0, 120, 255, 255))
    scored.sort(key=lambda r: -r["score"])
    out = new_directory(output, root)
    Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB").save(out / "region.jpg", quality=92)
    report = {"sample_id": sample_id, "relation": relation, "anchor_px": anchor, "anchor2_px": anchor2,
              "search_region_px": search, "search_area_frac": area(search) / (width * height),
              "candidates": scored, "needs_depth_check": relation in ("behind", "in_front"),
              "preview_sha256": sha256(out / "region.jpg"), "generated_is_not_viewed": True}
    write_json(out / "relation.json", report)
    return {**report, "preview": str(out / "region.jpg")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--anchor", type=int, nargs=4, required=True)
    parser.add_argument("--anchor2", type=int, nargs=4)
    parser.add_argument("--relation", required=True, choices=sorted(SUPPORTED))
    parser.add_argument("--candidates", help="JSON file {id: [x1,y1,x2,y2]}")
    parser.add_argument("--box", type=int, nargs=4, action="append", help="inline candidates")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cands = load_boxes(args.candidates) if args.candidates else {}
    cands.update({f"c{i + 1}": b for i, b in enumerate(boxes_arg(args.box))})
    emit(run(args.dataset, args.sample_id, args.anchor, args.relation, args.output,
             args.anchor2, cands))
