"""通过 Transformers 加载学生模型，支持 4 位量化与 JSONL 断点续跑。"""
import argparse
import json
import os
import time

import torch
from PIL import Image

from utils import prompts as mp
from utils import metrics as ms
from utils import geometry as mz


MAX_W = 1280  # must match training (finetune_lora.TRAIN_MAX_W)


def load_model(base, adapter=None, four_bit=True):
    from transformers import (AutoProcessor, BitsAndBytesConfig,
                              Qwen3VLForConditionalGeneration)
    proc = AutoProcessor.from_pretrained(base)
    kw = dict(dtype=torch.bfloat16, device_map={"": 0},
              attn_implementation="sdpa")
    if four_bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(base, **kw)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload() if not four_bit else model
    model.eval()
    return model, proc


@torch.no_grad()
def predict(model, proc, data_root, queries, qids, batch_size=4, max_w=MAX_W,
            log=print, cache_path=None):
    """Predict with optional append-only resume cache.

    Writing only at the end was fine for a 336-row holdout but loses hours of
    work on a 5690-row run if the GPU is pre-empted, which the engine notes warn
    about explicitly. With cache_path set, every batch is flushed and fsynced.
    """
    out = {}
    fh_cache = None
    if cache_path:
        if os.path.exists(cache_path):
            with open(cache_path) as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue  # torn final line after a hard kill
                    out[rec["qid"]] = {k: v for k, v in rec.items() if k != "qid"}
            log(f"  resumed {len(out)} cached rows")
        qids = [q for q in qids if q not in out]
        fh_cache = open(cache_path, "a")

    t0 = time.time()
    for i in range(0, len(qids), batch_size):
        chunk = qids[i: i + batch_size]
        texts, imgs = [], []
        for qid in chunk:
            rec = queries[qid]
            img = Image.open(os.path.join(data_root, rec["visible"])).convert("RGB")
            if img.width > max_w:
                h = int(round(img.height * max_w / img.width))
                img = img.resize((max_w, h), Image.BICUBIC)
            msgs = [
                {"role": "system", "content": mp.SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": mp.build_user_prompt(rec["query"])},
                ]},
            ]
            texts.append(proc.apply_chat_template(msgs, tokenize=False,
                                                  add_generation_prompt=True))
            imgs.append(img)
        proc.tokenizer.padding_side = "left"
        enc = proc(text=texts, images=imgs, return_tensors="pt", padding=True)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        gen = model.generate(**enc, max_new_tokens=48, do_sample=False,
                             temperature=None, top_p=None, top_k=None)
        for j, qid in enumerate(chunk):
            new = gen[j][enc["input_ids"].shape[1]:]
            txt = proc.tokenizer.decode(new, skip_special_tokens=True)
            boxes = mp.parse_boxes(txt)
            box = mp.grid_to_norm(boxes[0]) if boxes else None
            out[qid] = {"bbox": box if (box and mz.sanity_ok(box)) else None,
                        "raw": txt.strip()[:120]}
        if fh_cache is not None:
            for qid in chunk:
                fh_cache.write(json.dumps({"qid": qid, **out[qid]},
                                          ensure_ascii=False) + "\n")
            fh_cache.flush()
            os.fsync(fh_cache.fileno())
        done = i + len(chunk)
        if done % 40 == 0 or done == len(qids):
            r = done / max(1e-9, time.time() - t0)
            log(f"  {done}/{len(qids)} {r:.2f} q/s "
                f"ETA {(len(qids)-done)/max(1e-9,r)/60:.1f}min")
    if fh_cache is not None:
        fh_cache.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--qids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-w", type=int, default=MAX_W,
                    help="resize cap; must match training for adapter runs")
    args = ap.parse_args()

    queries = json.load(open(os.path.join(args.data_root, "queries", "queries.json")))
    labels = json.load(open(args.labels))
    qids = json.load(open(args.qids))
    if args.limit:
        qids = qids[: args.limit]
    print(f"[eval] {len(qids)} holdout queries, adapter={args.adapter or 'NONE'}",
          flush=True)

    model, proc = load_model(args.base, args.adapter or None)
    preds = predict(model, proc, args.data_root, queries, qids,
                    args.batch_size, args.max_w, cache_path=args.out)
    got = {k: v["bbox"] for k, v in preds.items() if v["bbox"]}
    acc, n, hits = ms.accuracy(got, {k: labels[k] for k in preds})
    print(f"[eval] answered {len(got)}/{len(preds)}  acc={acc:.4f} "
          f"({len(hits)}/{n})", flush=True)


if __name__ == "__main__":
    main()
