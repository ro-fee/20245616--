"""在同图重复框簇内标记相邻候选，并检查新框能否与其区分。"""
import argparse
import json
import os
import time

from PIL import Image, ImageDraw

from utils import engine as eng
from utils import prompts as mp
from utils import geometry as mz

from utils.diagnose import dup_clusters

EXCLUDE_SYSTEM = (
    "You are a precise visual grounding model. Given an image and a text "
    "description of exactly one object, you return that object's bounding box."
)

EXCLUDE_USER = (
    "Locate the queried object in this image. Return its tight bounding box "
    'normalized to 0-1000, as {{"bbox_2d": [x1,y1,x2,y2]}}. If the queried '
    "object is absent, return []. Do not substitute a similar object.\n"
    "The {n} red box(es) already drawn on the image mark objects that are NOT "
    "the target. Find the distinct object that matches the query.\n"
    "Query: {query}"
)


def draw_exclusions(img, boxes, width=4):
    """Draw sibling boxes in red on a copy of the frame. Single image, always."""
    out = img.copy()
    dr = ImageDraw.Draw(out)
    W, H = out.size
    for box in boxes:
        x1, y1, x2, y2 = box
        dr.rectangle([x1 * W, y1 * H, x2 * W, y2 * H], outline=(255, 0, 0),
                     width=width)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default="")
    ap.add_argument("--only-labelled", action="store_true",
                    help="dev run: restrict to labelled qids for a clean readout")
    ap.add_argument("--iou-thr", type=float, default=0.85)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-num-seqs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    queries = json.load(open(os.path.join(args.data_root, "queries", "queries.json")))
    seeds = eng.JsonlCache(args.seeds)
    pred = {q: r["bbox"] for q, r in seeds.done.items() if r.get("bbox")}

    clusters = dup_clusters(pred, queries, thr=args.iou_thr)
    sib = {}
    for group in clusters:
        for qid in group:
            others = sorted(q for q in group if q != qid)
            if others:
                sib[qid] = others
    print(f"[dedup] clusters={len(clusters)} members={len(sib)}", flush=True)

    todo = sorted(sib)
    if args.only_labelled and args.labels:
        labels = json.load(open(args.labels))
        todo = [q for q in todo if q in labels]
        print(f"[dedup] restricted to {len(todo)} labelled members", flush=True)
    cache = eng.JsonlCache(args.out)
    todo = [q for q in todo if q not in cache]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[dedup] todo={len(todo)}", flush=True)
    if not todo:
        return

    from vllm import SamplingParams
    llm = eng.build_engine(args.model, max_model_len=8192,
                           max_num_seqs=args.max_num_seqs,
                           max_num_batched_tokens=8192, limit_images=1)
    sp = SamplingParams(temperature=0.0, max_tokens=64)
    tok = llm.get_tokenizer()

    t0 = time.time()
    for start in range(0, len(todo), args.batch_size):
        chunk = todo[start: start + args.batch_size]
        prompts, metas = [], []
        for qid in chunk:
            rec = queries[qid]
            sibs = sib[qid]
            path = os.path.join(args.data_root, rec["visible"])
            try:
                img = Image.open(path).convert("RGB")
                marked = draw_exclusions(img, [pred[s] for s in sibs if s in pred])
            except Exception as exc:  # noqa: BLE001
                metas.append((qid, None, f"err:{exc}"))
                continue
            msgs = [
                {"role": "system", "content": EXCLUDE_SYSTEM},
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": EXCLUDE_USER.format(
                        n=len(sibs), query=rec["query"])},
                ]},
            ]
            prompts.append({
                "prompt": tok.apply_chat_template(msgs, tokenize=False,
                                                  add_generation_prompt=True),
                "multi_modal_data": {"image": marked},
            })
            metas.append((qid, sibs, None))

        outs = llm.generate(prompts, sp) if prompts else []
        records, oi = [], 0
        for qid, sibs, err in metas:
            if err:
                records.append({"qid": qid, "bbox": None, "err": err})
                continue
            out = outs[oi]; oi += 1
            text = out.outputs[0].text
            boxes = mp.parse_boxes(text)
            new = mp.grid_to_norm(boxes[0]) if boxes else None
            accept = False
            if new and mz.sanity_ok(new):
                # guard: the new box must actually escape the siblings
                escapes = all(mz.iou(new, pred[s]) < args.iou_thr
                              for s in sibs if s in pred)
                accept = escapes
            records.append({
                "qid": qid,
                "bbox": new if accept else None,   # None -> keep seed
                "proposed": new,
                "accepted": accept,
                "n_sib": len(sibs),
                "raw": text.strip()[:200],
                "finish": out.outputs[0].finish_reason,
            })
        cache.write(records)
        done = start + len(chunk)
        rate = done / max(1e-9, time.time() - t0)
        print(f"[dedup] {done}/{len(todo)} {rate:.2f} q/s "
              f"ETA {(len(todo)-done)/max(1e-9,rate)/60:.1f}min", flush=True)
    cache.close()
    print("[dedup] done", flush=True)


if __name__ == "__main__":
    main()
