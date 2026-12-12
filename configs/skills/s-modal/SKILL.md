---
name: 红外与深度核验
description: Q7 类查询（"the warm engine hood"、"the farthest pedestrian"）以及 behind/in front of 关系。用红外对比度和深度中位数给候选排序或核验，不直接产生坐标。
---

## 原则

红外、深度与 RGB 未经配准，像素不一定对齐。因此本 Skill **只在 RGB 上已有的候选之间做选择**，从不在红外或深度图上画框。工具按归一化位置把 RGB 框映射到对应模态。

## 热线索（thermal）

```
python tools/thermal_contrast.py --infrared <红外路径> --rgb-size W H --boxes <候选 json>
```
- 看 `z`：目标与周围环带的亮度对比。`z > 2` 是明确的热目标，`|z| < 1` 等于没有热证据。
- 只看对比度，不看绝对亮度：整面被晒热的墙绝对亮度很高，但和周围没有对比。
- 查询说 "warm"，而 RGB 上选中的候选 `z < 1`，另一个候选 `z > 2`：换成后者，并在 `--fact` 写明 `thermal_override`。

## 深度线索（depth）

深度只在**远近判断**（nearest / farthest / behind / in front of）时才用，而且要真的运行 `depth_order.py` 或打开深度图。没有运行就不要在 `--modality` 里写深度。
深度图不稳定：`modality_stats.py` 的 `zero_fraction` 常在 0.4–0.5 以上，大片是无效点，目标处经常缺失。结果只能用来给 RGB 已选出的候选排序，不能单独决定。

```
python tools/depth_order.py --depth <深度路径> --rgb-size W H --boxes <候选 json> [--direction near_small|near_large]
```
- 深度值方向（大=远还是大=近）未知。编排器为每个数据来源标定过方向时，会在任务说明里给出 `DEPTH_DIRECTION`，照着传 `--direction`。
- 没有标定时，工具用"画面底部比顶部近"估计方向；`direction_confident=false` 时**不要**单凭深度下结论，回到 RGB 的遮挡关系和大小透视判断。
- 深度图常有大片零值（无效点）。`valid_fraction < 0.2` 的候选，深度结论不可信。

## 冲突处理

模态证据与 RGB 判断冲突时，只有在模态证据明确（`z > 2`，或深度方向已标定且 `min_gap_ratio > 0.1`）时才推翻 RGB 判断；否则保留 RGB 判断，并记 `modal_conflict` 交给质检。
