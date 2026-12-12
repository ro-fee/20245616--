"""Mirror-consistency probe support (MRQC risk probe, label-free).

`make` writes a horizontally flipped RGB frame and a mirrored query: lateral words
are swapped (left <-> right, leftmost <-> rightmost), otherwise a flipped "the car on
the left" would point at a different object. The earlier probe in the 复赛 code
re-asked the unchanged query; swapping the words removes that bias for Q3/Q4 queries.
`unmirror` maps a pixel box found on the flipped frame back:
    x1' = W - x2,  x2' = W - x1,  y unchanged
"""
import argparse
import re
from pathlib import Path
from _shared import emit, iou, load_queries, pixel_box, require, sha256, source_path, write_json
from PIL import Image

SWAP = {"left": "right", "right": "left", "leftmost": "rightmost", "rightmost": "leftmost",
        "lefthand": "righthand", "righthand": "lefthand"}


def mirror_query(query):
    def repl(m):
        word = m.group(0)
        new = SWAP[word.lower()]
        return new.capitalize() if word[0].isupper() else new
    return re.sub(r"\b(" + "|".join(SWAP) + r")\b", repl, query, flags=re.IGNORECASE)


def make(dataset, sample_id, output):
    root, _, queries = load_queries(dataset)
    require(sample_id in queries, "Unknown sample ID")
    target = Path(output).resolve()
    require(target.suffix.lower() == ".png" and not target.exists(), "New PNG path required")
    require(not target.is_relative_to(root), "Output must be outside the dataset")
    path = source_path(root, queries[sample_id])
    with Image.open(path) as image:
        flipped = image.convert("RGB").transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        size = image.size
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        flipped.save(stream, format="PNG")
    query = queries[sample_id]["query"]
    meta = {"sample_id": sample_id, "source_size": list(size), "flip": "horizontal",
            "query": query, "mirrored_query": mirror_query(query),
            "words_swapped": mirror_query(query) != query, "output_sha256": sha256(target)}
    write_json(target.with_suffix(".json"), meta)
    return {"image": str(target), **meta}


def unmirror(box, width):
    return [width - box[2], box[1], width - box[0], box[3]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    m = sub.add_parser("make")
    m.add_argument("--dataset", required=True)
    m.add_argument("--sample-id", required=True)
    m.add_argument("--output", required=True)
    u = sub.add_parser("unmirror")
    u.add_argument("--box", type=int, nargs=4, required=True)
    u.add_argument("--size", type=int, nargs=2, required=True)
    u.add_argument("--original", type=int, nargs=4, help="first-pass box to compare with")
    args = parser.parse_args()
    if args.action == "make":
        emit(make(args.dataset, args.sample_id, args.output))
    else:
        w, h = args.size
        pixel_box(args.box, w, h)
        back = unmirror(args.box, w)
        res = {"bbox_px": back}
        if args.original:
            res["flip_iou"] = iou(back, args.original)
        emit(res)
