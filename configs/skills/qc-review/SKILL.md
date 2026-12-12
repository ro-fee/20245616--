---
name: 盲复核与镜像复核
description: MRQC 第 1 轮。kagent-reviewer 在新会话中独立重标（盲复核），或在水平翻转的图像上重标（镜像复核）。
---

## 盲复核（默认）

- 按 `ground-core` 与 `route-query` 的完整流程独立作答，与第一遍的做法没有区别。
- 不要试图读取第一遍的答案；相关目录已被权限屏蔽。
- 第一遍怎么做的与你无关，复核的价值就在于独立。你和第一遍答案一致，说明这条样本可靠；不一致的样本会进入困难样本专项。

## 镜像复核（任务说明含 `FLIP=1`）

镜像复核用来检测"位置偏好"：模型若只是凭画面位置猜答案，翻转后就会框到另一侧。

1. 生成翻转图和镜像查询：
   ```
   python tools/flip_view.py make --dataset DATASET --sample-id <ID> --output RUN/flip/<ID>.png
   ```
   输出里的 `mirrored_query` 已把 left/right、leftmost/rightmost 对调。**必须用 mirrored_query 作答**，否则 "左边的车" 在翻转图上会指向另一辆车。
2. 在 `RUN/flip/<ID>.png` 上定位目标。这张图不在数据集里，观察用 `read` 直接查看；放大用 `core/crop_image.py --image RUN/flip/<ID>.png`。
3. 把翻转图上的框映射回原图：
   ```
   python tools/flip_view.py unmirror --box X1 Y1 X2 Y2 --size W H
   ```
4. 用映射回来的框提交，`--fact` 写 `flip`。

镜像得到的框**只用来计算一致性**，不会直接成为答案。
