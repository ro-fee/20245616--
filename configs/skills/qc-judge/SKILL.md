---
name: 成对裁决
description: MRQC 第 3 轮。kagent-judge 比较同一查询的两个候选框，选出更符合描述的一个。
---

## 判据（按顺序，前一条能分出胜负就不看后一条）

1. **对象正确**：框里的物体是否满足查询的类别、每一个属性、每一个关系。只有一个满足 → 选它。
2. **不是兄弟目标**：两个都像时，看哪一个更可能是同图另一条查询的目标（任务说明会列出同图其他查询）。是兄弟目标的那个判负。
3. **完整性**：是否框住了目标的全部可见部分。只框到一半判负（`partial_object`）。
4. **贴合度**：边缘是否贴合（`loose_edges`）。ACC@IoU0.5 下贴合度差别通常不影响得分，只有两框差距明显时才用这一条。
5. 两个都错 → `NEITHER`（`wrong_object`）；两个实际是同一物体且都对 → 任选其一，理由记 `equal`。

## 步骤

对每一对：
```
python tools/core/draw_boxes.py --dataset DATASET --sample-id <ID> --box <A> --output RUN/judge/<pair>_A
python tools/core/draw_boxes.py --dataset DATASET --sample-id <ID> --box <B> --output RUN/judge/<pair>_B
```
先分别看 A、B 的 `full.jpg` 和 `detail.png`，再按判据决定：
```
python tools/submit_verdict.py --verdicts RUN/verdicts.jsonl --pair-id <pair> \
  --verdict <A|B|NEITHER> --reason <wrong_object|loose_edges|partial_object|sibling_object|equal> \
  --note "<一句话理由>"
```

## 注意

- 不要偏向先出现的那个，也不要偏向框更大或更小的那个。编排器会交换顺序再问一次，两次结论不一致的裁决会作废。
- 不要因为某个框"看起来是模型画的"而怀疑它，两个候选的来源对你是隐藏的。
