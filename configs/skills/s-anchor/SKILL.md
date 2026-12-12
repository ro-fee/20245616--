---
name: 参照物关系定位
description: Q3 类查询（相对参照物的空间关系，如 "The black plastic bag to the left of the two metal bins"）。先框参照物，再在关系区域内找目标。
---

## 步骤

1. **框参照物 a**。`anchor_phrase` 本身可能也有属性或是多实例（"the two metal bins"），按 `s-direct` / `s-group` 处理；同图已有查询指向它时直接复用。
2. **列出目标类别的所有候选**（不只是你第一眼认为对的那个），写成 JSON：`{"c1": [...], "c2": [...]}`。
3. **生成关系区域并打分**：
   ```
   python tools/relation_region.py --dataset DATASET --sample-id <ID> \
     --anchor AX1 AY1 AX2 AY2 --relation <left|right|above|below|between|near|behind|in_front|holding> \
     --candidates RUN/rel/<ID>_cands.json --output RUN/rel/<ID>
   ```
   `between` 需要再加 `--anchor2`。看 `region.jpg`：黄色是搜索区域，绿色是参照物，蓝色是候选。
4. **选择**：在 `score` 最高的候选里，结合语义（类别、属性）选定目标。分数只是方向和距离的几何先验，与语义冲突时以语义为准，但要在 `--fact` 写明理由。
5. `needs_depth_check=true`（behind / in front of）时，加载 `s-modal`，用 `depth_order.py` 核验前后关系。
6. 进入 Verify。

## 关键约束

- **目标不是参照物**：候选与参照物 IoU ≥ 0.3 的分数会被置零。最常见的错误就是把参照物框成了答案。
- **"on the left of the image"** 是图像位置，不是参照物关系，不要走本 Skill，按 `s-rank`（axis=x）处理。
- **方向的参照系**：默认图像坐标系，见 `s-part` 的说明。
- **near / beside** 没有方向，只看距离，但目标与参照物之间不应隔着另一个同类物体。
