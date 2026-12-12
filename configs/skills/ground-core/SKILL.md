---
name: 定位骨架流程
description: 每条视觉定位查询都要遵循的骨架流程：观察、定位、放大、还原、自检、提交、挂起规则。处理任何查询前先加载。
---

## 骨架流程

各类别 Skill 只替换第 3 步 **Locate** 的做法，其余步骤所有查询共用。

1. **Observe**（每张图一次）
   默认只看可见光：`view_image` 打开该样本的 `visible` 图。记下画面里的主要物体，后续查询复用这次观察，不再重复打开整图。
   **只有可见光无法区分时才看红外或深度**（目标被遮挡、夜间或逆光、热目标、远近判断）。需要时：
   `python tools/core/make_views.py --dataset DATASET --sample-id <ID> --output RUN/views/<ID>`，再看 `modalities.jpg`：RGB 在上，红外、深度在下（深度已做 p1–p99 拉伸）。
   运行时会记下你**实际看过**哪些模态，写进记录的 `viewed` 字段。

2. **Parse**：用 `route-query` 给出的槽位和路由，加载对应 Skill。

3. **Locate**：按类别 Skill 的步骤，在**全图**上给出初始框 `b0`（像素坐标）。

4. **Zoom**（可选）：仅当 `zoom_allowed=true` 且 `b0` 面积占比 < 3% 时，加载 `s-small`。全局型查询（含序数、极值、between 等词）**禁止**只在裁剪窗口里作答。

5. **Restore**：裁剪图上得到的框，一律用
   `python tools/core/geometry.py restore --box X1 Y1 X2 Y2 --metadata <crop>.json`
   映射回原图。

6. **Verify**：
   `python tools/core/draw_boxes.py --dataset DATASET --sample-id <ID> --box X1 Y1 X2 Y2 --output RUN/check/<ID>_<n>`
   看 `full.jpg`、`detail.png`（带框）、`raw.png`（无框），逐项回答：
   - `is_described_object`：框里的物体满足查询的**每一个**属性和关系吗？
   - `tight_edges`：四条边都贴着物体可见轮廓吗？松散超过物体尺寸的 10% 即为 fail。
   - `no_better_sibling`：图中还有更符合描述的同类物体吗？没有才是 pass。
   任一项 fail 就回到第 3 步，并写明这一轮要改正什么。Locate–Verify 最多 3 轮。

7. **Commit**：每条样本一般提交两次记录，状态从 `candidate` 走到 `reviewed`。
   - 看过原图、给出初始框后，先提交 `candidate`；
   - 渲染该框并通过三项自检后，再提交 `reviewed`（框可以与 candidate 不同，以最后一条为准）。
   ```
   python tools/submit_answer.py --dataset DATASET --answers RUN/answers.jsonl --sample-id <ID> \
     --worker WORKER --status reviewed --box X1 Y1 X2 Y2 \
     --fact "右侧穿黑白格衬衫男子，位于深蓝衣男子右侧。" \
     --boundary "框住头、躯干、手臂与双脚可见轮廓，不含后方红车。" \
     --evidence-en "The checkered-shirt man stands right of the dark-blue-shirt man." \
     --modality "visible=用于目标身份和可见像素边界" "infrared=模糊且有视差，不能细化该目标边界" \
     --check is_described_object=pass tight_edges=pass no_better_sibling=pass --skills <用过的 skill>
   ```
   记录字段的写法：
   - `--fact`（可多条，中文）：看到的、能区分目标的事实；序数题写明数到了几个、怎么数的。
   - `--boundary`：四条边按什么定的、排除了什么。
   - `--evidence-en`：一句英文证据。
   - `--modality`：只写**你实际看过**的模态各起了什么作用。没看的模态不写，工具会自动记"本条未记录……素材"；看了但没用上的，写明为什么没用。
     运行时用它自己的记录核对：文字里写"已看"而该模态从未展示给你，这条记录会被标成 `claim_mismatch`，质检时会被挑出来。不要为了让记录"看起来完整"而写没做过的事。

## 无法确定时

以下情况不带 `--box` 提交，并用 `--fact` 写明原因（如"RGB 只能稳定区分四只鹈鹕，无法确认第五只"），交给下一轮质检：
- `unresolved`：3 轮后自检仍不通过，或两个候选同样符合描述、无法区分；工具连续报错无法恢复也记这一项；
- `deferred`：看了两次仍未解决，先处理同图其他查询，稍后再回来。

不要为了"完成"而提交一个自己不相信的框。这些样本会进入困难样本专项（difficult_*）重做，错框会污染结果。

## 弃权

目标在图里看不到时，不要直接放弃：
1. 先加载 `s-small` 做整帧分块放大搜索；
2. 仍找不到，就给出最可能的位置，以 `pending_review` 提交，`--fact` 写"强制作答"；
3. 只有确信图中不存在同类物体时，才提交 `unresolved`。
