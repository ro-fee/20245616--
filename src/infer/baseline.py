"""使用可见光图像和查询文本推理，按行输出查询编号、候选框和生成信息。"""
import argparse
import json
import os
import time

from PIL import Image

from utils import engine as eng
from utils import prompts as mp


def load_queries(data_root):
    with open(os.path.join(data_root, "queries", "queries.json")) as fh:
        return json.load(fh)


def build_messages(query):
    return [
        {"role": "system", "content": mp.SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": mp.build_user_prompt(query)},
        ]},
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--gpu-fraction", type=float, default=0.0)
    ap.add_argument("--wait-gib", type=float, default=0.0)
    args = ap.parse_args()

    queries = load_queries(args.data_root)
    cache = eng.JsonlCache(args.out)
    todo = [q for q in queries if q not in cache]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[baseline] {len(queries)} total, {len(cache)} cached, {len(todo)} to run",
          flush=True)
    if not todo:
        return

    from vllm import SamplingParams
    llm = eng.build_engine(
        args.model,
        max_model_len=8192,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=8192,
        limit_images=1,
        gpu_fraction=args.gpu_fraction or None,
        wait_gib=args.wait_gib or None,
    )
    # 贪心解码
    sp = SamplingParams(temperature=0.0, max_tokens=64)
    try:
        proc = llm.llm_engine.processor.input_preprocessor.mm_registry
        del proc
    except Exception:
        pass

    t0 = time.time()
    for start in range(0, len(todo), args.batch_size):
        chunk = todo[start: start + args.batch_size]
        prompts, metas = [], []
        for qid in chunk:
            rec = queries[qid]
            path = os.path.join(args.data_root, rec["visible"])
            try:
                img = Image.open(path).convert("RGB")
            except Exception as exc:  # noqa: BLE001
                metas.append((qid, None, f"imgerr:{exc}"))
                continue
            prompts.append({
                "prompt": llm.get_tokenizer().apply_chat_template(
                    build_messages(rec["query"]), tokenize=False,
                    add_generation_prompt=True),
                "multi_modal_data": {"image": img},
            })
            metas.append((qid, img.size, None))

        live = [m for m in metas if m[2] is None]
        outs = llm.generate(prompts, sp) if prompts else []

        records = []
        oi = 0
        for qid, size, err in metas:
            if err:
                records.append({"qid": qid, "bbox": None, "raw": "", "err": err})
                continue
            out = outs[oi]; oi += 1
            text = out.outputs[0].text
            boxes = mp.parse_boxes(text)
            bbox = mp.grid_to_norm(boxes[0]) if boxes else None
            records.append({
                "qid": qid, "bbox": bbox, "raw": text.strip()[:200],
                "finish": out.outputs[0].finish_reason,
                "w": size[0], "h": size[1],
            })
        cache.write(records)
        done = start + len(chunk)
        rate = done / max(1e-9, time.time() - t0)
        eta = (len(todo) - done) / max(1e-9, rate)
        print(f"[baseline] {done}/{len(todo)} {rate:.2f} q/s ETA {eta/60:.1f}min",
              flush=True)
    cache.close()
    print("[baseline] done", flush=True)


if __name__ == "__main__":  # required: spawn re-imports the module
    main()
