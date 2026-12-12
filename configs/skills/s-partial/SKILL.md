---
name: 遮挡与截断目标
description: Q6 类查询（"partly hidden behind the SUV"、"cropped by the bottom edge"）。只框可见部分，截断目标框到画幅边缘。
---

## 框的口径

- **只框可见部分**。不要按想象补全被遮挡的区域。被截断的物体，框贴到画幅边缘为止（`x2 = W` 或 `y2 = H`）。
- 遮挡物不在框内：框住"被 SUV 挡住的灰色车"时，SUV 挡住的部分不要算进去。
- 可见部分被遮挡物分成两块时，取覆盖两块的外接框。

## 步骤

1. 确定遮挡物或截断边。查询通常会直接给出（"behind the brown SUV"、"lower-left corner"）。遮挡物是参照物时，先按 `s-anchor` 框出它。
2. 在全图上框出目标的**可见轮廓**。目标较小时加载 `s-small` 放大确认边界。
3. 截断方向检查：查询说 "cropped by the bottom edge"，框的 `y2` 必须等于图像高度 `H`；说 "lower-left corner"，框应同时贴住左边和下边。不满足就说明框错了物体或边界。
4. 被遮挡的目标，用 `sibling_overlay.py check` 确认它和遮挡物的框 IoU < 0.5，遮挡物本身不能被当成答案。
5. 进入 Verify，`--fact` 写 `visible_only edge=<bottom|left|...>`。
