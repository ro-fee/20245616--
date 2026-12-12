"""以当前预测框为中心裁剪并放大，在局部视图中重新定位后映射回全图。"""
import argparse
import json
import os
import time

from PIL import Image

from utils import engine as eng
from utils import prompts as mp
from utils import geometry as mz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", required=True, help="baseline JSONL")
    ap.add_argument("--out", required=True)
    ap.add_argument("--qids", default="", help="optional explicit qid list JSON")
    ap.add_argument("--scale", type=float, default=mz.DEFAULT_SCALE)
    ap.add_argument("--target-width", type=int, default=1344)  # 6.1: nd1344
    ap.add_argument("--area-max", type=float, default=mz.DEFAULT_AREA_MAX)
    ap.add_argument("--min-side-frac", type=float, default=mz.DEFAULT_MIN_SIDE_FRAC,
                    help="window floor as a fraction of frame width/height; "
                         "0.20 pins 60%% of crops to a fixed 3.5x upscale")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-num-seqs", type=int, default=4)
    ap.add_argument("--gpu-fraction", type=float, default=0.0)
    ap.add_argument("--wait-gib", type=float, default=0.0)
    args = ap.parse_args()

    with open(os.path.join(args.data_root, "queries", "queries.json")) as fh:
        queries = json.load(fh)
    seeds = eng.JsonlCache(args.seeds)

    if args.qids:
        with open(args.qids) as fh:
            shortlist = json.load(fh)
    else:
        shortlist = []
        for qid, rec in queries.items():
            s = seeds.get(qid)
            if not s or not s.get("bbox"):
                continue
            w, h = s.get("w"), s.get("h")
            if not w or not h:
                continue
            if mz.should_zoom(s["bbox"], rec["query"], w, h, area_max=args.area_max):
                shortlist.append(qid)

    cache = eng.JsonlCache(args.out)
    todo = [q for q in shortlist if q not in cache]
    print(f"[crop] shortlist={len(shortlist)} cached={len(cache)} todo={len(todo)}",
          flush=True)
    if not todo:
        return

    from vllm import SamplingParams
    llm = eng.build_engine(
        args.model,
        max_model_len=8192,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=4096,
        limit_images=1,
        gpu_fraction=args.gpu_fraction or None,
        wait_gib=args.wait_gib or None,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=64)
    tok = llm.get_tokenizer()

    t0 = time.time()
    for start in range(0, len(todo), args.batch_size):
        chunk = todo[start: start + args.batch_size]
        prompts, metas = [], []
        for qid in chunk:
            rec = queries[qid]
            seed = seeds.get(qid)
            path = os.path.join(args.data_root, rec["visible"])
            try:
                img = Image.open(path).convert("RGB")
                win = mz.expand_box(seed["bbox"], img.width, img.height,
                                    scale=args.scale,
                                    min_side_frac=args.min_side_frac)
                crop, win, factor = mz.make_crop(
                    img, win, target_width=args.target_width,
                    never_downscale=True)
            except Exception as exc:  # noqa: BLE001
                metas.append((qid, None, None, f"croperr:{exc}"))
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
                "multi_modal_data": {"image": crop},
            })
            metas.append((qid, win, (img.width, img.height), None))

        outs = llm.generate(prompts, sp) if prompts else []
        records, oi = [], 0
        for qid, win, src, err in metas:
            if err:
                records.append({"qid": qid, "bbox": None, "err": err})
                continue
            out = outs[oi]; oi += 1
            text = out.outputs[0].text
            boxes = mp.parse_boxes(text)
            if boxes:
                mapped = mz.map_back(boxes[0], win, src)
                bbox = mapped if mz.sanity_ok(mapped) else None
            else:
                bbox = None  # explicit [] -> caller keeps the seed box
            records.append({
                "qid": qid, "bbox": bbox, "raw": text.strip()[:200],
                "finish": out.outputs[0].finish_reason,
                "win": [round(c, 2) for c in win],
            })
        cache.write(records)
        done = start + len(chunk)
        rate = done / max(1e-9, time.time() - t0)
        print(f"[crop] {done}/{len(todo)} {rate:.2f} q/s "
              f"ETA {(len(todo)-done)/max(1e-9,rate)/60:.1f}min", flush=True)
    cache.close()
    print("[crop] done", flush=True)


if __name__ == "__main__":
    main()
