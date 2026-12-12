"""Same-image disambiguation (skill s-sibling).

Different queries on one image almost always refer to different objects, so two
coinciding boxes mean at least one is wrong. `collect` gathers the latest committed boxes of the other queries on the same
image from answers.jsonl. `render` draws the sibling boxes in red
on a single copy of the frame (never a side-by-side layout, which was shown to hurt
coordinate accuracy). `check` tests whether a new box is separated from all
siblings; a part query may sit inside its parent's box, so containment in a sibling
listed with --parent-of is allowed.
"""
import argparse
import json
from _shared import (boxed, boxes_arg, containment, emit, iou, load_boxes, load_queries, new_directory,
                     pixel_box, require, sha256, source_path, write_json)
from PIL import Image, ImageDraw


def render(dataset, sample_id, siblings, output):
    root, _, queries = load_queries(dataset)
    require(sample_id in queries, "Unknown sample ID")
    with Image.open(source_path(root, queries[sample_id])) as opened:
        image = opened.convert("RGB")
    draw = ImageDraw.Draw(image)
    for sid, box in siblings.items():
        pixel_box(box, *image.size)
        draw.rectangle((box[0], box[1], box[2] - 1, box[3] - 1), outline=(255, 0, 0), width=3)
        draw.text((box[0] + 3, box[1] + 2), "NOT TARGET", fill=(255, 0, 0))
    out = new_directory(output, root)
    image.save(out / "siblings.jpg", quality=93)
    write_json(out / "siblings.json", {"sample_id": sample_id, "siblings": siblings,
                                       "preview_sha256": sha256(out / "siblings.jpg")})
    return {"preview": str(out / "siblings.jpg"), "count": len(siblings)}


def collect(dataset, answers, sample_id, output):
    """Latest committed boxes of the other queries on the same image -> siblings JSON."""
    root, _, queries = load_queries(dataset)
    require(sample_id in queries, "Unknown sample ID")
    image = queries[sample_id]["visible"]
    latest = {}
    with open(answers, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rec = json.loads(line)
                latest[rec["sample_id"]] = rec
    sibs = {sid: boxed(rec) for sid, rec in latest.items()
            if sid != sample_id and boxed(rec) and queries.get(sid, {}).get("visible") == image}
    write_json(output, sibs)
    return {"siblings": sibs, "output": str(output)}


def check(box, siblings, parents=(), thr=0.5):
    rows, blocked = [], []
    for sid, sib in siblings.items():
        overlap, inside = iou(box, sib), containment(box, sib)
        allowed = sid in parents and inside >= 0.9
        rows.append({"sibling": sid, "iou": round(overlap, 4), "inside": round(inside, 4),
                     "allowed_as_part": allowed})
        if overlap >= thr and not allowed:
            blocked.append(sid)
    return {"bbox_px": box, "separated": not blocked, "conflicts": blocked, "detail": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("render", "check"):
        child = sub.add_parser(name)
        child.add_argument("--siblings", required=True, help="JSON file {sample_id: [x1,y1,x2,y2]}")
    k = sub.add_parser("collect")
    k.add_argument("--dataset", required=True)
    k.add_argument("--answers", required=True)
    k.add_argument("--sample-id", required=True)
    k.add_argument("--output", required=True, help="new JSON path")
    r = sub.choices["render"]
    r.add_argument("--dataset", required=True)
    r.add_argument("--sample-id", required=True)
    r.add_argument("--output", required=True)
    c = sub.choices["check"]
    c.add_argument("--box", type=int, nargs=4, required=True)
    c.add_argument("--parent-of", nargs="*", default=[], help="sibling IDs that are this part's parent")
    c.add_argument("--thr", type=float, default=0.5)
    args = parser.parse_args()
    if args.action == "collect":
        emit(collect(args.dataset, args.answers, args.sample_id, args.output))
        raise SystemExit(0)
    sibs = load_boxes(args.siblings)
    if args.action == "render":
        emit(render(args.dataset, args.sample_id, sibs, args.output))
    else:
        emit(check(list(args.box), sibs, set(args.parent_of), args.thr))
