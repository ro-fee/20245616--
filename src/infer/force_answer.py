"""对返回空列表的整帧查询改用要求给出最佳估计的提示词。"""
import argparse
import json
import os
import time

from PIL import Image

from utils import engine as eng
from utils import prompts as mp
from utils import geometry as mz

from .recover_abstain import upscaled

FORCE_SYSTEM = (
    "You are a precise visual grounding model. Given an image and a text "
    "description of exactly one object, you return that object's bounding box."
)

# Same skeleton as the validated prompt, minus the [] escape hatch.
FORCE_USER = (
    "Locate the queried object in this image. Return its tight bounding box "
    'normalized to 0-1000, as {{"bbox_2d": [x1,y1,x2,y2]}}. The object is '
    "small and may be hard to see. Give your single best estimate of its "
    "location; you must return a box.\n"
    "Query: {query}"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--retry", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default="")
    ap.add_argument("--only-labelled", action="store_true")
    ap.add_argument("--factor", type=float, default=2.0)
    ap.add_argument("--max-tokens-px", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-num-seqs", type=int, default=4)
    args = ap.parse_args()

    queries = json.load(open(os.path.join(args.data_root, "queries", "queries.json")))
    seeds = eng.JsonlCache(args.seeds)
    retry = eng.JsonlCache(args.retry)

    todo_all = [k for k in queries
                if not seeds.get(k, {}).get("bbox")
                and not retry.get(k, {}).get("bbox")]
    if args.only_labelled and args.labels:
        lab = json.load(open(args.labels))
        todo_all = [k for k in todo_all if k in lab]

    cache = eng.JsonlCache(args.out)
    todo = [k for k in todo_all if k not in cache]
    print(f"[force] candidates={len(todo_all)} cached={len(cache)} todo={len(todo)}",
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
                big, f = upscaled(img.convert("RGB"), args.factor,
                                  args.max_tokens_px)
            except Exception as exc:  # noqa: BLE001
                metas.append((qid, None, f"err:{exc}"))
                continue
            msgs = [
                {"role": "system", "content": FORCE_SYSTEM},
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": FORCE_USER.format(query=rec["query"])},
                ]},
            ]
            prompts.append({
                "prompt": tok.apply_chat_template(msgs, tokenize=False,
                                                  add_generation_prompt=True),
                "multi_modal_data": {"image": big},
            })
            metas.append((qid, f, None))

        outs = llm.generate(prompts, sp) if prompts else []
        records, oi = [], 0
        for qid, f, err in metas:
            if err:
                records.append({"qid": qid, "bbox": None, "err": err})
                continue
            out = outs[oi]; oi += 1
            text = out.outputs[0].text
            boxes = mp.parse_boxes(text)
            box = mp.grid_to_norm(boxes[0]) if boxes else None
            if box and not mz.sanity_ok(box):
                box = None
            records.append({"qid": qid, "bbox": box, "factor": round(f or 0, 3),
                            "raw": text.strip()[:200],
                            "finish": out.outputs[0].finish_reason})
        cache.write(records)
        done = start + len(chunk)
        rate = done / max(1e-9, time.time() - t0)
        print(f"[force] {done}/{len(todo)} {rate:.2f} q/s "
              f"ETA {(len(todo)-done)/max(1e-9,rate)/60:.1f}min", flush=True)
    cache.close()
    print("[force] done", flush=True)


if __name__ == "__main__":
    main()
