"""Sort enumerated candidates by a key and pick the k-th one (skill s-rank).

    j* = argsort_j kappa(b_j) [k],   kappa in {x, y, area, height, depth}
Ties make ordinal answers unreliable, so neighbours whose keys differ by less than
`tie_ratio` of the key spread are reported; the skill then asks for a recount on
tile views before committing.
"""
import argparse
from _shared import area, boxes_arg, center, emit, load_boxes, read_json, require
import depth_order

KEYS = {"x": lambda b: center(b)[0], "y": lambda b: center(b)[1], "area": area,
        "height": lambda b: b[3] - b[1]}


def rank(boxes, key, order, k, depth=None, rgb_size=None, tie_ratio=0.03):
    require(boxes, "No candidates")
    require(k >= 1, "k starts at 1")
    if key == "depth":
        require(depth and rgb_size, "key=depth needs --depth and --rgb-size")
        report = depth_order.order(depth, boxes, rgb_size)
        values = {r["id"]: r["near_key"] for r in report["candidates"] if r["near_key"] is not None}
        extra = {"direction_confident": report["direction_confident"]}
    else:
        require(key in KEYS, f"Unknown key {key}")
        values = {cid: KEYS[key](b) for cid, b in boxes.items()}
        extra = {}
    ranked = sorted(values, key=lambda c: values[c], reverse=(order == "desc"))
    require(k <= len(ranked), f"k={k} but only {len(ranked)} candidates")
    spread = (max(values.values()) - min(values.values())) or 1.0
    ties = [[a, b] for a, b in zip(ranked, ranked[1:])
            if abs(values[a] - values[b]) / spread < tie_ratio]
    pick = ranked[k - 1]
    risky = any(pick in t for t in ties)
    return {"key": key, "order": order, "k": k, "ranking": ranked,
            "values": {c: round(values[c], 3) for c in ranked}, "pick": pick,
            "bbox_px": boxes[pick], "ties": ties, "pick_in_tie": risky,
            "recount_required": risky or len(ranked) >= 6, **extra}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boxes", help="JSON file {id: [x1,y1,x2,y2]}, e.g. marks.json from mark_candidates")
    parser.add_argument("--box", type=int, nargs=4, action="append")
    parser.add_argument("--key", required=True, choices=["x", "y", "area", "height", "depth"])
    parser.add_argument("--order", required=True, choices=["asc", "desc"])
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--depth")
    parser.add_argument("--rgb-size", type=int, nargs=2)
    args = parser.parse_args()
    cands = {}
    if args.boxes:
        raw = read_json(args.boxes)
        if isinstance(raw, dict) and isinstance(raw.get("marks"), dict):
            cands = {str(k): list(v) for k, v in raw["marks"].items()}
        else:
            cands = load_boxes(args.boxes)
    cands.update({f"c{i + 1}": b for i, b in enumerate(boxes_arg(args.box))})
    emit(rank(cands, args.key, args.order, args.k, args.depth,
              tuple(args.rgb_size) if args.rgb_size else None))
