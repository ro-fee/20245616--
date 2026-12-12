"""Grade-weighted sequence distillation loss for src/train/distill_lora.py.

    L = sum_i w_i * mean_{t in T_box(i)} -log p(y_t | y_<t, I_i, q_i)  /  sum_i w_i
Per-sample token-mean keeps long and short coordinate strings on an equal footing;
w_i comes from the label grade (A 1.0, B 0.7, student-corroborated 0.5).

Wiring into distill_lora.py (three lines):
    ds = WeightedDataset(GroundingDataset(...), labels)
    trainer = WeightedTrainer(model=model, args=targs, train_dataset=ds,
                              data_collator=weighted_collate(lambda b: collate(b, pad_id)))
"""
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import Trainer


class WeightedDataset(Dataset):
    def __init__(self, base, labels):
        self.base, self.labels = base, labels

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        item = self.base[i]
        qid = self.base.qids[i]
        item["sample_weight"] = torch.tensor(float(self.labels[qid].get("weight", 1.0)))
        return item


def weighted_collate(base_collate):
    def collate(batch):
        weights = torch.stack([b.pop("sample_weight") for b in batch])
        out = base_collate(batch)
        out["sample_weight"] = weights
        return out
    return collate


def weighted_token_loss(logits, labels, weights):
    """logits (B, T, V), labels (B, T) with -100 masked, weights (B,)."""
    shift_logits, shift_labels = logits[:, :-1].float(), labels[:, 1:]
    token_loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)),
                                 shift_labels.reshape(-1), ignore_index=-100,
                                 reduction="none").view(shift_labels.shape)
    mask = (shift_labels != -100).float()
    per_sample = (token_loss * mask).sum(1) / mask.sum(1).clamp(min=1.0)
    w = weights.to(per_sample.dtype)
    return (w * per_sample).sum() / w.sum().clamp(min=1e-6)


class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        weights = inputs.pop("sample_weight")
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = weighted_token_loss(outputs.logits, labels, weights)
        return (loss, outputs) if return_outputs else loss
