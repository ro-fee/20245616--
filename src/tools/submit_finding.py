"""Report one screening finding, or close one screened image (agent kagent-screener).

Matches the screening report table in the annotation log:
    条目id | 查询 | 现在框住了什么 | 正确目标是什么 | 建议新bbox（归一化）| 置信度(高/中)
plus the Visual-check verdicts OK / SUSPECT / BAD_SIZE. Only problems are written;
`--done` closes an image so the orchestrator knows it was screened. The screener
never edits the submission.
"""
import argparse
import json
import os
import time
from pathlib import Path
from _shared import emit, require

VERDICTS = ("SUSPECT", "BAD_SIZE")
CONF = ("高", "中")


def append(path, rec):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--findings", required=True, help="RUN/findings.jsonl")
    ap.add_argument("--image-id", required=True)
    ap.add_argument("--done", action="store_true", help="close this image (screened, problems reported)")
    ap.add_argument("--entry-id")
    ap.add_argument("--verdict", choices=VERDICTS, default="SUSPECT")
    ap.add_argument("--current", default="", help="现在框住了什么")
    ap.add_argument("--correct", default="", help="正确目标是什么")
    ap.add_argument("--new", type=float, nargs=4, help="建议新bbox，归一化；估不出就省略")
    ap.add_argument("--confidence", choices=CONF, default="高")
    ap.add_argument("--worker", default=os.environ.get("KAGENT_WORKER", "screen"))
    args = ap.parse_args()
    path = Path(args.findings).resolve()
    if args.done:
        append(path, {"sample_id": args.image_id, "status": "screened", "worker": args.worker, "time": time.time()})
        emit({"ok": True, "closed": args.image_id})
        return
    require(args.entry_id and args.entry_id.startswith(args.image_id), "--entry-id must belong to --image-id")
    require(args.current and args.correct, "--current and --correct are required")
    if args.new:
        x1, y1, x2, y2 = args.new
        require(0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1, "new bbox must be normalised x1<x2, y1<y2 in [0,1]")
    rec = {"image_id": args.image_id, "entry_id": args.entry_id, "verdict": args.verdict, "current": args.current,
           "correct": args.correct, "new": args.new, "confidence": args.confidence, "worker": args.worker,
           "time": time.time()}
    append(path, rec)
    emit({"ok": True, **rec})


if __name__ == "__main__":
    main()
