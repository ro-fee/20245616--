---
name: 微小目标多级放大
description: 初始框面积 < 0.3%、目标看不清或找不到时使用。分两级放大，每级还原到原图后比对，一致才采纳。
---

## 已知目标位置：逐级放大

1. **第一级（约 2×）**：以 `b0` 为中心取 3 倍边长的窗口，
   ```
   python tools/core/crop_image.py --image <RGB 路径> --box <窗口> --scale 2 --output RUN/zoom/<ID>_l1.png
   ```
   在放大图上重新框出目标，用 `core/geometry.py restore --metadata RUN/zoom/<ID>_l1.json` 还原得 `b1`。
2. **第二级（约 3×–4×）**：以 `b1` 为中心再取窗口放大，同样还原得 `b2`。
3. **一致性**：`python tools/core/geometry.py iou --box <b1> --other <b2>`。
   - IoU ≥ 0.7：采纳 `b2`。
   - IoU < 0.7：两级看到的不是同一个东西，回到全图重新判断；仍不一致就挂起。
4. 光线很暗时，`crop_image.py` 加 `--brightness 1.6`。亮度只用于观察，不影响坐标。

## 目标位置未知：分块搜索

```
python tools/tile_views.py --dataset DATASET --sample-id <ID> --grid 3 --output RUN/zoom/<ID>_tiles
```
逐个分块寻找目标，找到后用对应 tile 的元数据还原。多个分块都出现时，按重叠规则合并。

## 限制

- **全局型查询**（序数、极值、between）禁止只在窗口内作答。窗口只能用来看清已经在全图上选定的那个目标。
- 放大使用最近邻插值，不会生成伪细节；但放大倍数超过 8× 只是插值，不会增加信息。
- 窗口内找不到目标时，不要在窗口里强行作答。窗口里没有，往往说明目标确实不在窗口里，应回到全图。
