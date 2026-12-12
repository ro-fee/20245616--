"""在 CPU 上将 LoRA 适配器合并到 bf16 基座，供推理服务加载。"""
import argparse
import os

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    print(f"[merge] loading base in bf16 on CPU: {args.base}", flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.base, dtype=torch.bfloat16, device_map="cpu",
        low_cpu_mem_usage=True)
    print(f"[merge] applying adapter: {args.adapter}", flush=True)
    model = PeftModel.from_pretrained(model, args.adapter,
                                      torch_dtype=torch.bfloat16)
    print("[merge] merge_and_unload()", flush=True)
    model = model.merge_and_unload()

    os.makedirs(args.out, exist_ok=True)
    print(f"[merge] saving to {args.out}", flush=True)
    model.save_pretrained(args.out, safe_serialization=True,
                          max_shard_size="4GB")
    proc = AutoProcessor.from_pretrained(args.base)
    proc.save_pretrained(args.out)
    print("[merge] done", flush=True)


if __name__ == "__main__":
    main()
