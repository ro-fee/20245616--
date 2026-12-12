---
name: 指代描述编写
description: 为无查询的图像选目标、画框、写唯一指向的英文描述。kagent-author 的主流程。
---

## 1. 观察与选目标

`core/make_views.py` 看三模态概览，列出画面里可辨认的物体。按下面的配比选 4–8 个目标，同一张图的目标两两不同：

| 类型 | 占比 | `--kind` | 例子 |
|---|---|---|---|
| 整体物体 | 约 40% | `entity` | 车、人、灯杆、招牌 |
| 部件 | 约 30% | `part` | 后视镜、车轮、大灯、手提包；`--parent` 填整体那条的 query_id |
| 被遮挡或被画幅截断的物体 | 约 15% | `partial` | "cropped by the bottom edge" |
| 多实例组合 | 约 15% | `group` | "The two metal bins" |

优先选**有同类干扰物**的目标（画面里有三辆车时写其中一辆）。没有干扰物的目标太简单，训练价值低。避免面积小于画幅 0.02% 的目标，工具会拒收。

## 2. 写描述

- 句式二选一：`The <目标> <区分信息>.` 或 `Locate the <目标> <区分信息>.`，一句话，以句号结尾，6–24 个词。
- **区分信息**按可靠程度从高到低选用：颜色、材质 > 与参照物的关系（behind / to the left of / attached to）> 画面位置（in the foreground on the right）> 序数（the third from the left）。
- 同类干扰物有几个，就至少要有一条信息能把目标与**每一个**干扰物区分开。
- 部件描述必须带上所属整体："The side mirror attached to the brown SUV."
- 截断或遮挡的写明原因："partly hidden behind ..."、"cropped by the bottom edge"。
- 不写数字坐标，不写主观判断（"beautiful"），不写看不见的信息（品牌、身份）。

## 3. 画框与自检

1. 在全图上画框；小目标用 `s-small` 放大确认边界，部件用 `part_crop.py`。
2. `core/draw_boxes.py` 渲染，查看 `detail.png`。
3. **唯一性自检**：假装你只看到描述、没看到框，图中能满足这句描述的物体是不是只有一个？不是，就补充区分信息。
4. 与本图已写的目标比较：不能是同一个物体（工具会拒收 IoU ≥ 0.9 的框）。

## 4. 提交

```
python tools/submit_query.py --dataset DATASET --authored RUN/authored.jsonl --sample-id <图像 ID> \
  --box X1 Y1 X2 Y2 --kind <entity|part|group|partial> [--parent <query_id>] \
  --query "The side mirror attached to the brown SUV."
```
全部写完后：`python tools/submit_query.py --dataset DATASET --authored RUN/authored.jsonl --sample-id <图像 ID> --finish`
