---
name: 同图消歧
description: 一张图上的全部查询提交后执行一次。同图不同查询几乎总指向不同物体，框重合意味着至少一个错了。
---

## 步骤

1. 对本图每条查询，收集同图其他查询的最新已提交框（自动排除自己）：
   ```
   python tools/sibling_overlay.py collect --dataset DATASET --answers RUN/answers.jsonl \
     --sample-id <ID> --output RUN/sibling/<ID>_sibs.json
   ```
2. 检查分离：
   ```
   python tools/sibling_overlay.py check --siblings RUN/sibling/<ID>_sibs.json --box <该查询的框> \
     --parent-of <该查询的 parent 对应的 ID（部件查询才有）>
   ```
3. `separated=false` 的冲突对，判断谁错了：
   - 看两条查询的描述，哪一条与框里的物体更吻合；吻合度高的保留。
   - 对另一条，渲染排除图：
     ```
     python tools/sibling_overlay.py render --siblings <其余查询的框> --dataset DATASET \
       --sample-id <ID> --output RUN/sibling/<ID>
     ```
     红框标着 "NOT TARGET"，在红框之外重新定位。
4. 新框必须与所有兄弟框分离（`check` 通过）才用 `--revise` 提交；做不到就保持原框不变，不要为了消除重合把一个正确的框挪走。

## 例外

- **部件与整体**：部件框落在其整体框内（`inside ≥ 0.9`）是正常的，用 `--parent-of` 声明后不算冲突。
- **同一物体的两种描述**：极少数情况下两条查询确实指向同一物体。两条描述都与框里的物体完全吻合时保留两个框，`--fact` 记 `same_object_confirmed`。
