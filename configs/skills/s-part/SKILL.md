---
name: 部件分层定位
description: Q2 类查询（物体的一部分，如 "The side mirror attached to the brown SUV"）。先框整体，再在整体内部放大找部件。
---

## 步骤

1. **定整体 P**。如果同图已有查询指向这个整体（如 "The brown SUV ..."），且已提交，直接复用它的框；否则先按 `s-direct` 框出整体，不提交，只作中间结果。
2. **裁剪放大整体**：
   ```
   python tools/part_crop.py --dataset DATASET --sample-id <ID> --parent PX1 PY1 PX2 PY2 \
     --output RUN/part/<ID>.png
   ```
   整体会四周加 15% 边距，放大到长边至少 768 px。
3. **在裁剪图上框部件**，然后用输出里的 `restore_with` 命令映射回原图。
4. **包含约束**：部件必须基本落在整体内部，
   `python tools/core/geometry.py iou ...` 不够用时，用
   `python tools/sibling_overlay.py check --siblings <含 P 的 json> --box <部件框> --parent-of <P 的 ID>`
   检查 `inside ≥ 0.9`。不满足说明框到了别的物体上的同名部件。
5. 进入 Verify。

## 方位词的参照系

部件查询里的 left / right / front 有两种含义，按下面的顺序判断：
- 带 "of the image" / "in the image" / "on the left side of the frame" → 图像坐标系；
- 人、动物、车辆**自身的部件**（"his left foot"、"the elephant's left tusk"、"left headlight"）→ 物体自身的朝向。人或动物面朝镜头时，它的左边在画面右侧；车辆的"左"是驾驶员视角的左侧；
- 其余部件（"the left window of the building"）→ 图像坐标系，`--fact` 记下 `frame=image_default`。

这一约定来自质检阶段的反复核对：数据集中大多数部件查询按物体自身左右标注，筛查中"左右搞反"的上报大多是误报。

## 常见错误

- **框成整体**：部件框面积接近整体框的 50% 以上时，大概率框错了，部件通常不超过整体的 20%。
- **同名部件选错**：一辆车有两个后视镜、四个轮子。查询会给出区分条件（"visible"、"front"、"cropped by the bottom edge"），必须满足。
- **截断部件**：被画幅截断的轮子只框可见部分，同时加载 `s-partial`。
