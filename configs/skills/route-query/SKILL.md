---
name: 查询分类与路由
description: 把指代描述解析为槽位，分到 Q1–Q7 类别，确定要加载的 Skill 及其顺序。每张图开始时加载一次。
---

## 输入

`python tools/classify_query.py --dataset DATASET --ids <本图全部 ID>` 的输出。每条包含 `slots`、`categories`、`route`、`global`、`zoom_allowed`。

## 你要做的

规则解析只覆盖高频句式，你需要只读查询文本（不看图），逐条补全或纠正：

| 槽位 | 含义 | 规则漏判的典型句式 |
|---|---|---|
| `parent_phrase` | 部件所属的整体 | "the SUV's mirror" 之外的所有格、"mounted on"、"part of" |
| `relation` / `anchor_phrase` | 空间关系与参照物 | "sitting at the table"、"leaning against the wall" |
| `ordinal` | `{k, axis, order}` | "second from the end"、"the one in the middle"（取中间的那个，k 由数量决定） |
| `count` | 实例数 | "a pair of"、"both"、复数名词 + "together" |
| `visibility` | full / occluded / truncated | "only the top half visible" |
| `modality_cue` | thermal / depth | "glowing"、"in the distance" |

**以规则结果为准的情况**：`ordinal` 与极值词（leftmost / nearest 等）字面无歧义，规则已判出的不要改。`global=true` 的查询保持 `zoom_allowed=false`。

## 类别 → Skill

| 类别 | 条件 | Skill |
|---|---|---|
| Q1 直接实体 | 无下列任何槽位 | `s-direct` |
| Q2 部件 | `parent_phrase` 非空 | `s-part` |
| Q3 空间关系 | `relation` 非空 | `s-anchor` |
| Q4 序数/极值 | `ordinal` 非空 | `s-rank` |
| Q5 多实例 | `count` ≠ 1 | `s-group` |
| Q6 遮挡/截断 | `visibility` ≠ full | `s-partial` |
| Q7 模态线索 | `modality_cue` 非空 | `s-modal` |

一条查询可以有多个类别。组合时按固定顺序执行：

`s-anchor` → `s-part` → `s-rank` → `s-group` → `s-partial` → `s-modal`

先确定参照物，再在参照物或整体内部找部件，再对候选排序，最后做模态核验。每个 Skill 的输出（框或候选集）就是下一个 Skill 的输入。

横切 Skill 不由文本触发：
- `s-small`：初始框面积 < 0.3%，或找不到目标；
- `s-sibling`：全图查询提交完之后执行一次。

## 输出

在思考中为每条查询记下最终的 `categories` 和 Skill 顺序，并写进提交时的 `--skills` 参数，供质检分层统计使用。
