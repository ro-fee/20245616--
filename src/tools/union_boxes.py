"""Merge per-instance boxes into one enclosing box for multi-instance queries (skill s-group).

Also checks that the instance count matches the query (`--expect`) and reports how
much of the union is empty background; a union with fill ratio < 0.25 usually means
an unrelated instance was included.
"""
import argparse
from _shared import area, boxes_arg, emit, iou, load_boxes, require


def union(boxes, expect=None):
    require(len(boxes) >= 1, "At least one instance box required")
    ids = list(boxes)
    dupes = [[a, b] for i, a in enumerate(ids) for b in ids[i + 1:]
             if iou(boxes[a], boxes[b]) >= 0.5]
    merged = [min(b[0] for b in boxes.values()), min(b[1] for b in boxes.values()),
              max(b[2] for b in boxes.values()), max(b[3] for b in boxes.values())]
    fill = sum(area(b) for b in boxes.values()) / max(1, area(merged))
    count_ok = expect is None or (len(boxes) - len(dupes)) == expect
    return {"bbox_px": merged, "instances": len(boxes), "duplicates": dupes,
            "count_matches": count_ok, "fill_ratio": round(min(1.0, fill), 4),
            "suspicious_union": fill < 0.25}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boxes")
    parser.add_argument("--box", type=int, nargs=4, action="append")
    parser.add_argument("--expect", type=int)
    args = parser.parse_args()
    cands = load_boxes(args.boxes) if args.boxes else {}
    cands.update({f"c{i + 1}": b for i, b in enumerate(boxes_arg(args.box))})
    emit(union(cands, args.expect))
