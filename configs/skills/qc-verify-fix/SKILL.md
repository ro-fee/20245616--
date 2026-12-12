---
name: 修改核验
description: 采纳任何修改前的核验流程：新旧框对比渲染、放大读坐标、判定规则与理由代码。kagent-verifier 使用。
---

## 步骤

1. **渲染对比图**（建议框换算成像素，用 `--box` 传入，运行时据此确认你看的是这个框）：
   ```
   python tools/review_render.py --dataset DATASET --submission SUBMISSION --sample-id <条目id> \
     --box X1 Y1 X2 Y2 --output RUN/rv/<条目id>
   ```
   左边是全图：原框红色，建议框绿色，同图其他答案灰色。右边是放大图，带全图归一化坐标刻度。
   `PROPOSED` 为空时，先用 `core/geometry.py denormalize` 把原框换成像素传给 `--box`，看清原框，再决定是否要自己定一个新框。
2. **查看** `RUN/rv/<条目id>/review.jpg`。
3. **需要自己定框时**，用 `grid_crop.py` 放大目标区域，从刻度读出坐标，换算成像素后重新渲染对比图并查看，再提交 `modify`。
4. **记录决定**：
   ```
   python tools/decide_fix.py --dataset DATASET --decisions RUN/decisions.jsonl --sample-id <条目id> \
     --decision <accept|modify|reject|revert> [--box X1 Y1 X2 Y2] --reason <理由代码> --note "<一句话>"
   ```

## 判定规则

| 情况 | 决定 | 理由代码 |
|---|---|---|
| 原框确实套在别的物体上，建议框套中了查询所指的物体 | accept | `wrong_object` |
| 同一个框被标成相邻两个序号，数一遍确认少数了一个 | accept / modify | `missed_count` |
| 框在空处、污迹、空棚上 | accept / modify | `empty_region` |
| 原框是兜底框 `[0.25,0.25,0.75,0.75]`，同图有描述相同的条目可复制 | accept | `placeholder` |
| 物体对，但框只盖住一半或明显过大 | modify | `bad_size` |
| 人、动物、车面朝镜头，左右是按物体自身判断的 | reject | `object_centric_lr` |
| 序数带了限定条件，在限定范围内数是对的 | reject | `scoped_ordinal` |
| 查询本身有歧义（自相矛盾、两条文字相同却指不同目标、露出一半的算不算） | reject | `ambiguous_query` |
| 两条查询本就指向同一物体 | reject | `same_object` |
| 建议框和原框几乎一样 | reject | `suggested_equals_old` |
| 被遮挡的目标，原标注可能没计入 | reject | `occluded_not_counted` |
| 以前轮次改错了，原答案才是对的 | revert | `false_positive` |

## 左右的约定

- 身体部位、车灯这类**物体的部件**，左右按物体自身：人面朝镜头时，他的左手在画面右侧。
- "画面左侧""最左边的人"这类**画面位置**，按图像坐标。
- 两种理解都说得通时，保留原答案，并在 `--note` 写明。
