"""Commit one authored referring expression with its box (agent kagent-author).

Checks the query against the house style seen in the training set: one sentence,
starts with "The " or "Locate the ", ends with ".", 6-24 words, no coordinates or
digits standing for positions. The box must not duplicate another box authored on the
same image (IoU >= 0.9 means the same object), and at most --max-per-image queries
are accepted per image. `--finish` closes the image; only then does the orchestrator
consider it done. `--rewrite-of` records a rewrite of an ambiguous earlier query;
in a rewrite round, `--prior` points at the earlier round's authored.jsonl.
"""
import argparse
import json
import os
import re
import time
from pathlib import Path
from _shared import emit, iou, load_queries, normalize, pixel_box, require, source_path
from PIL import Image

KINDS = ("entity", "part", "group", "partial")
STYLE = re.compile(r"^(The|Locate the) [A-Za-z]")


def read(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def append(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def check_text(query):
    words = query.split()
    require(STYLE.match(query), 'Query must start with "The " or "Locate the "')
    require(query.endswith(".") and query.count(".") == 1, "Exactly one sentence ending with '.'")
    require(6 <= len(words) <= 24, f"6-24 words required, got {len(words)}")
    require(query.isascii(), "English ASCII text only")
    require(not re.search(r"\d", query), "No digits; write ordinals as words (third, second)")


def submit(dataset, authored, sample_id, box=None, query=None, kind="entity", parent=None,
           rewrite_of=None, finish=False, max_per_image=8, prior=None):
    root, _, queries = load_queries(dataset)
    require(sample_id in queries, "Unknown image task ID")
    path = Path(authored).resolve()
    require(not path.is_relative_to(root), "Output must be outside the dataset")
    history = read(Path(prior).resolve()) if prior else []
    rows = [r for r in history + read(path) if r.get("image_id") == sample_id]
    live = {r["query_id"]: r for r in rows}
    for r in rows:
        if r.get("rewrite_of"):
            live.pop(r["rewrite_of"], None)
    if finish:
        append(path, {"sample_id": sample_id, "status": "finished", "count": len(live), "time": time.time()})
        return {"ok": True, "finished": sample_id, "count": len(live)}
    require(box and query, "--box and --query are required")
    require(kind in KINDS, f"kind must be one of {KINDS}")
    check_text(query)
    require(rewrite_of is None or rewrite_of in live, "rewrite_of must name a live query of this image")
    require(parent is None or parent in live, "parent must name a live query of this image")
    with Image.open(source_path(root, queries[sample_id])) as image:
        width, height = image.size
    pixel_box(box, width, height)
    require((box[2] - box[0]) * (box[3] - box[1]) >= 2e-4 * width * height,
            "Box too small to annotate reliably (< 0.02% of the frame)")
    for qid, r in live.items():
        if qid != rewrite_of:
            require(iou(box, r["bbox_px"]) < 0.9, f"Same object as {qid}: write a different target")
    require(rewrite_of or len(live) < max_per_image, f"At most {max_per_image} queries per image")
    record = {"image_id": sample_id, "query_id": f"{sample_id}_q{len(rows) + 1:02d}", "query": query,
              "bbox_px": box, "bbox": normalize(box, width, height), "image_size": [width, height],
              "kind": kind, "parent": parent, "rewrite_of": rewrite_of,
              "style": "locate" if query.startswith("Locate") else "the", "time": time.time()}
    append(path, record)
    return {"ok": True, "query_id": record["query_id"], "live_queries": len(live) + (0 if rewrite_of else 1)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--authored", required=True, help="RUN/authored.jsonl")
    parser.add_argument("--sample-id", required=True, help="image task ID")
    parser.add_argument("--box", type=int, nargs=4)
    parser.add_argument("--query")
    parser.add_argument("--kind", default="entity", choices=KINDS)
    parser.add_argument("--parent", help="query_id of the whole object (kind=part)")
    parser.add_argument("--rewrite-of")
    parser.add_argument("--finish", action="store_true")
    parser.add_argument("--prior", help="authored.jsonl of the earlier round (rewrite rounds)")
    args = parser.parse_args()
    emit(submit(args.dataset, args.authored, args.sample_id, args.box, args.query, args.kind,
                args.parent, args.rewrite_of, args.finish, prior=args.prior))
