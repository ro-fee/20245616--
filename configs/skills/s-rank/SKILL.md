---
name: 序数与极值定位
description: Q4 类查询（"The third car from the left"、"the nearest pedestrian"、"the largest sign"）。枚举全部同类实例并编号，按排序键选第 k 个，两遍计数一致才提交。
---

## 步骤

1. **枚举**：找出图中**所有**满足类别和属性的实例，宁多勿漏。被遮挡、被截断但能辨认的也算。写成 `RUN/rank/<ID>_cands.json`。
2. **编号标记**（Set-of-Mark）：
   ```
   python tools/mark_candidates.py --dataset DATASET --sample-id <ID> \
     --boxes RUN/rank/<ID>_cands.json --output RUN/rank/<ID>_marks
   ```
   看 `marks.jpg`，删掉不属于该类别的编号，补上漏掉的实例，必要时重新标记。`near_duplicates` 非空说明有重复框，合并掉。
3. **第二遍计数**：
   ```
   python tools/tile_views.py --dataset DATASET --sample-id <ID> --output RUN/rank/<ID>_tiles
   ```
   在每个放大的分块里重新数一遍，用 `core/geometry.py restore` 还原后与第一遍对照。分块重叠区里 IoU ≥ 0.5 的是同一个物体。**两遍的实例集合必须一致**，不一致就以分块结果补全后重新标记。
4. **排序选择**：
   ```
   python tools/rank_boxes.py --boxes RUN/rank/<ID>_marks/marks.json \
     --key <x|y|area|height|depth> --order <asc|desc> --k <k>
   ```
   `key` 和 `order` 直接取 `ordinal` 槽位。`axis=depth` 时加 `--depth <深度图路径> --rgb-size W H`，并加载 `s-modal`。
5. `pick_in_tie=true`：相邻两个实例的排序键几乎相同，序数不可靠。换一个视觉上更可靠的依据（例如 "from the left" 看左边缘而不是中心）重新判断；仍无法区分就挂起。
6. 进入 Verify，`--fact` 写明 `n=<实例数> key=<排序键> pick=<编号>`。

## 规则

- **全局型**：本 Skill 的查询禁止只在局部窗口内作答，计数必须覆盖全图。
- **"middle" / "center"**：实例数为奇数时取中间那个；为偶数时查询本身有歧义，取更靠近画面中心的那个并记 `ambiguous_middle`。
- **"from the left" 的起点**：按图像坐标系从左往右数，不按物体朝向。
- **极值词只有 k=1**：largest、nearest 等等价于排序后取第一个。
