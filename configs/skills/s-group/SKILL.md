---
name: 多实例外接框
description: Q5 类查询（"The two black display boards"、"a pair of shoes"）。逐个框出各实例，取外接框作为答案。
---

## 步骤

1. 用 `mark_candidates.py` 标出所有候选实例，确认哪几个属于查询描述的那一组。
2. 合并：
   ```
   python tools/union_boxes.py --boxes RUN/group/<ID>.json --expect <count>
   ```
3. 检查输出：
   - `count_matches=false`：实例数与查询不符，回到第 1 步。`group of`、`row of` 这类不定数量的查询，`count` 为 0，跳过该项检查。
   - `suspicious_union=true`（实例面积之和不足外接框的 25%）：多半混进了一个距离较远的无关实例，确认每个实例确实属于同一组。
4. 进入 Verify，Verify 的对象是外接框；`--fact` 写 `instances=<n> fill=<fill_ratio>`。

## 规则

- 答案是**一个**外接框，不是多个框。评测按单框计算 IoU。
- "two" 指恰好两个。图中有三个同类物体时，按查询里的其他属性（颜色、位置、"side by side"）选出那两个。
- 实例之间互相遮挡时，外接框按各自的可见部分计算。
