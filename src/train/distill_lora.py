"""用 QLoRA 微调语言侧投影层。图像与提示词标签置为 -100，监督覆盖回答 JSON 与结束符。使用 --max-w 控制最大输入宽度。"""
import argparse
import json
import os
import random

import torch
from PIL import Image
from torch.utils.data import Dataset

from utils import prompts as mp


# Cap vision tokens per sample: full 1920x1080 frames would blow out activation
# memory at 64 layers. 1280x720 keeps the aspect ratio and the coordinate grid
# unchanged (the grid is normalised, so resizing is label-safe).
TRAIN_MAX_W = 1280


class GroundingDataset(Dataset):
    def __init__(self, data_root, labels, qids, processor, max_w=TRAIN_MAX_W):
        self.root = data_root
        self.labels = labels
        self.qids = list(qids)
        self.proc = processor
        self.max_w = max_w
        with open(os.path.join(data_root, "queries", "queries.json")) as fh:
            self.queries = json.load(fh)

    def __len__(self):
        return len(self.qids)

    def __getitem__(self, i):
        qid = self.qids[i]
        lab = self.labels[qid]
        # Augmented rows carry ids like "sample_id__aug01": the box is the real
        # annotation while the query is a reworded variant, so the text must come
        # from the label file and the image from the ROOT qid.
        rec = self.queries.get(qid) or self.queries[qid.split("__")[0]]
        query = lab.get("query", rec["query"])
        img = Image.open(os.path.join(self.root, rec["visible"])).convert("RGB")
        if img.width > self.max_w:
            h = int(round(img.height * self.max_w / img.width))
            img = img.resize((self.max_w, h), Image.BICUBIC)

        box = [int(round(c * mp.COORD_SCALE)) for c in lab["bbox"]]
        target = json.dumps({"bbox_2d": box}, separators=(", ", ": "))

        msgs = [
            {"role": "system", "content": mp.SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": mp.build_user_prompt(query)},
            ]},
        ]
        prompt = self.proc.apply_chat_template(msgs, tokenize=False,
                                               add_generation_prompt=True)
        full = prompt + target + "<|im_end|>"

        enc = self.proc(text=[full], images=[img], return_tensors="pt",
                        padding=False)
        # Mask the prompt: loss covers the response JSON and its end marker.
        p_enc = self.proc(text=[prompt], images=[img], return_tensors="pt",
                          padding=False)
        n_prompt = p_enc["input_ids"].shape[1]
        labels_ids = enc["input_ids"].clone()
        labels_ids[:, :n_prompt] = -100
        # Only the text tensors carry a batch axis to strip. pixel_values is
        # (n_patches, dim) and image_grid_thw is (n_images, 3); slicing those
        # with [0] silently keeps a single patch and the model then trains
        # against a blank image.
        out = {}
        for k, v in enc.items():
            out[k] = v[0] if k in ("input_ids", "attention_mask") else v
        out["labels"] = labels_ids[0]
        return out


def collate(batch, pad_id):
    keys = batch[0].keys()
    maxlen = max(b["input_ids"].shape[0] for b in batch)
    out = {}
    for k in keys:
        if k in ("input_ids", "attention_mask", "labels"):
            pad = pad_id if k == "input_ids" else (0 if k == "attention_mask" else -100)
            stack = []
            for b in batch:
                t = b[k]
                if t.shape[0] < maxlen:
                    t = torch.cat([t, torch.full((maxlen - t.shape[0],), pad,
                                                 dtype=t.dtype)])
                stack.append(t)
            out[k] = torch.stack(stack)
        else:
            # pixel_values / grid_thw: concatenate along the patch axis
            out[k] = torch.cat([b[k] for b in batch], dim=0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--train-qids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--max-w", type=int, default=TRAIN_MAX_W)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0,
                    help="data order + LoRA init; vary this for ensemble "
                         "diversity while keeping quality settings fixed")
    args = ap.parse_args()

    from transformers import (AutoProcessor, BitsAndBytesConfig,
                              Qwen3VLForConditionalGeneration, Trainer,
                              TrainingArguments)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    proc = AutoProcessor.from_pretrained(args.model)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, quantization_config=bnb, dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="sdpa")
    model = prepare_model_for_kbit_training(model,
                                            use_gradient_checkpointing=True)
    model.config.use_cache = False

    # Language-side projections only. The vision tower stays frozen: the task is
    # coordinate formatting and instruction following, and doc 2.4/9 shows the
    # visual encoder is the part that already works.
    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    labels = json.load(open(args.labels))
    qids = json.load(open(args.train_qids))
    random.seed(args.seed); random.shuffle(qids)
    ds = GroundingDataset(args.data_root, labels, qids, proc, args.max_w)
    print(f"[ft] {len(ds)} training samples", flush=True)

    pad_id = proc.tokenizer.pad_token_id or proc.tokenizer.eos_token_id
    targs = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=5,
        seed=args.seed,
        save_steps=args.save_steps,
        save_total_limit=3,
        bf16=True,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=4,
        max_grad_norm=1.0,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ds,
                      data_collator=lambda b: collate(b, pad_id))
    trainer.train()
    model.save_pretrained(os.path.join(args.out, "final"))
    proc.save_pretrained(os.path.join(args.out, "final"))
    print(f"[ft] saved to {args.out}/final", flush=True)


if __name__ == "__main__":
    main()
