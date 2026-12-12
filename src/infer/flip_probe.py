"""水平翻转图像后重新定位，将镜像框映回原图并计算与原框的 IoU，供一致性诊断。"""
import argparse
import json
import os
import time

from PIL import Image

from utils import engine as eng
from utils import prompts as mp
from utils import geometry as mz


def mirror_box(box):
    """Un-mirror a normalised xyxy box from a horizontally flipped frame."""
    x1, y1, x2, y2 = box
    return [1.0 - x2, y1, 1.0 - x1, y2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--qids", default="")
    ap.add_argument("--labels", default="")
    ap.add_argument("--only-labelled", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    args = ap.parse_args()

    queries = json.load(open(os.path.join(args.data_root, "queries", "queries.json")))
    seeds = eng.JsonlCache(args.seeds)

    if args.qids:
        todo_all = json.load(open(args.qids))
    else:
        todo_all = [k for k in queries if seeds.get(k, {}).get("bbox")]
    if args.only_labelled and args.labels:
        lab = json.load(open(args.labels))
        todo_all = [k for k in todo_all if k in lab]

    cache = eng.JsonlCache(args.out)
    todo = [k for k in todo_all if k not in cache]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[flip] candidates={len(todo_all)} cached={len(cache)} todo={len(todo)}",
          flush=True)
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
            try:
                img = Image.open(os.path.join(args.data_root, rec["visible"]))
                img = img.convert("RGB").transpose(Image.FLIP_LEFT_RIGHT)
            except Exception as exc:  # noqa: BLE001
                metas.append((qid, f"err:{exc}"))
                continue
            msgs = [
                {"role": "system", "content": mp.SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": mp.build_user_prompt(rec["query"])},
                ]},
            ]
            prompts.append({
                "prompt": tok.apply_chat_template(msgs, tokenize=False,
                                                  add_generation_prompt=True),
                "multi_modal_data": {"image": img},
            })
            metas.append((qid, None))

        outs = llm.generate(prompts, sp) if prompts else []
        records, oi = [], 0
        for qid, err in metas:
            if err:
                records.append({"qid": qid, "agree": None, "err": err})
                continue
            out = outs[oi]; oi += 1
            text = out.outputs[0].text
            boxes = mp.parse_boxes(text)
            flipped = mp.grid_to_norm(boxes[0]) if boxes else None
            unflipped = mirror_box(flipped) if flipped else None
            seed = seeds.get(qid, {}).get("bbox")
            agree = (mz.iou(unflipped, seed)
                     if (unflipped and seed and mz.sanity_ok(unflipped)) else 0.0)
            records.append({
                "qid": qid,
                "flip_bbox": unflipped,
                "agree": round(agree, 4),
                "raw": text.strip()[:120],
                "finish": out.outputs[0].finish_reason,
            })
        cache.write(records)
        done = start + len(chunk)
        rate = done / max(1e-9, time.time() - t0)
        print(f"[flip] {done}/{len(todo)} {rate:.2f} q/s "
              f"ETA {(len(todo)-done)/max(1e-9,rate)/60:.1f}min", flush=True)
    cache.close()
    print("[flip] done", flush=True)


if __name__ == "__main__":
    main()
