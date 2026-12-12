"""学生模型推理（vLLM 路径，速度优先）。

加载已合并适配器的学生模型做全量推理。推理分辨率必须与训练一致，
否则模型面对未见过的尺度。

注意 vLLM 0.11 的 LoRA kernel 对 Qwen3-VL 不可用
（lora_shrink_op.py 的 token 映射断言会失败，视觉 token 未计入），
因此必须先合并适配器再按普通模型加载。
"""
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
    ap.add_argument("--adapter", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--qids", default="")
    ap.add_argument("--max-w", type=int, default=1280,
                    help="must match training (finetune_lora.TRAIN_MAX_W)")
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--gpu-fraction", type=float, default=0.0)
    ap.add_argument("--max-model-len", type=int, default=8192)
    args = ap.parse_args()

    queries = json.load(open(os.path.join(args.data_root, "queries", "queries.json")))
    todo_all = json.load(open(args.qids)) if args.qids else list(queries)
    cache = eng.JsonlCache(args.out)
    todo = [k for k in todo_all if k not in cache]
    print(f"[lora] candidates={len(todo_all)} cached={len(cache)} todo={len(todo)} "
          f"adapter={args.adapter or 'NONE'}", flush=True)
    if not todo:
        return

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    frac = args.gpu_fraction or eng.resolve_gpu_fraction()
    print(f"[lora] gpu_memory_utilization={frac:.3f}", flush=True)
    llm = LLM(
        model=args.model,
        gpu_memory_utilization=frac,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=8192,
        limit_mm_per_prompt={"image": 1},
        mm_processor_cache_gb=0,
        enforce_eager=True,
        dtype="bfloat16",
        enable_lora=bool(args.adapter),
        max_lora_rank=args.lora_rank,
        max_loras=1,
    )
    lora_req = (LoRARequest("ft", 1, args.adapter) if args.adapter else None)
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
                img = img.convert("RGB")
                if img.width > args.max_w:
                    h = int(round(img.height * args.max_w / img.width))
                    img = img.resize((args.max_w, h), Image.BICUBIC)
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

        outs = (llm.generate(prompts, sp, lora_request=lora_req)
                if prompts else [])
        records, oi = [], 0
        for qid, err in metas:
            if err:
                records.append({"qid": qid, "bbox": None, "err": err})
                continue
            out = outs[oi]; oi += 1
            text = out.outputs[0].text
            boxes = mp.parse_boxes(text)
            box = mp.grid_to_norm(boxes[0]) if boxes else None
            if box and not mz.sanity_ok(box):
                box = None
            records.append({"qid": qid, "bbox": box, "raw": text.strip()[:120],
                            "finish": out.outputs[0].finish_reason})
        cache.write(records)
        done = start + len(chunk)
        rate = done / max(1e-9, time.time() - t0)
        print(f"[lora] {done}/{len(todo)} {rate:.2f} q/s "
              f"ETA {(len(todo)-done)/max(1e-9,rate)/60:.1f}min", flush=True)
    cache.close()
    print("[lora] done", flush=True)


if __name__ == "__main__":
    main()
