"""数据预处理：合并教师监督信号、划分训练/验证集。

教师信号来自 Kimi K3 API，分多批产出，本模块负责：

1. 合并去重 —— 多批次之间存在重叠，按时间顺序让新批次覆盖旧批次
2. 按图像分组划分 —— 同一张图的所有查询必须落在同一侧，否则验证集
   会因共享图像而泄露
3. 处理查询改写增强行 —— qid 形如 `sample_id__aug01`，bbox 沿用教师框，
   query 为同义改写。根 qid 用于定位图像，改写文本用于训练

用法：
    python -m pipeline.prepare_data \\
        --data-root /path/to/复赛数据集 \\
        --teacher-labels batch1.json batch2.json ... \\
        --out-dir work
"""
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import geometry as mz  # noqa: E402


def root_qid(key):
    """取增强行的根 qid：`sample_id__aug01` -> `sample_id`。"""
    return key.split("__")[0]


def load_queries(data_root):
    with open(os.path.join(data_root, "queries", "queries.json")) as fh:
        return json.load(fh)


def merge_teacher_labels(paths, queries, verbose=True):
    """按给定顺序合并教师信号，后面的文件覆盖前面的。

    返回 {真实 qid: {visible, infrared, depth, query, bbox}}。
    只保留能对应到 queries.json 的条目，增强行归并到其根 qid。
    """
    merged = {}
    for path in paths:
        raw = json.load(open(path))
        kept = 0
        for key, rec in raw.items():
            qid = root_qid(key)
            if qid not in queries:
                continue
            merged[qid] = {
                "visible": queries[qid]["visible"],
                "infrared": queries[qid]["infrared"],
                "depth": queries[qid]["depth"],
                "query": queries[qid]["query"],
                "bbox": rec["bbox"],
            }
            kept += 1
        if verbose:
            print(f"[merge] {os.path.basename(path)}: {len(raw)} 行 -> 采纳 {kept}")
    if verbose:
        print(f"[merge] 合并后共 {len(merged)} 条真实 qid")
    return merged


def audit_labels(labels, queries, verbose=True):
    """教师信号质量核查。返回问题清单（为空表示通过）。"""
    issues = []
    for qid, rec in labels.items():
        x1, y1, x2, y2 = rec["bbox"]
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            issues.append(f"{qid}: bbox 越界或反转 {rec['bbox']}")
        for field in ("visible", "infrared", "depth", "query"):
            if rec[field] != queries[qid][field]:
                issues.append(f"{qid}: 字段 {field} 与 queries.json 不一致")
    if verbose:
        areas = sorted(mz.box_area_frac(r["bbox"]) for r in labels.values())
        n = len(areas)
        print(f"[audit] 格式合法 {len(labels) - len(issues)}/{len(labels)}")
        print(f"[audit] 框面积 中位 {areas[n // 2]:.4f} "
              f"p10 {areas[n // 10]:.4f} p90 {areas[int(n * 0.9)]:.4f}")
    return issues


def report_batch_conflicts(paths, queries):
    """报告批次间的硬分歧（IoU<0.5），用于判断信号噪声水平。"""
    batches = []
    for path in paths:
        raw = json.load(open(path))
        batches.append((os.path.basename(path),
                        {root_qid(k): v["bbox"] for k, v in raw.items()
                         if root_qid(k) in queries}))
    for i in range(len(batches)):
        for j in range(i + 1, len(batches)):
            n1, b1 = batches[i]
            n2, b2 = batches[j]
            shared = [k for k in b1 if k in b2]
            if not shared:
                continue
            hard = sum(1 for k in shared if mz.iou(b1[k], b2[k]) < 0.5)
            print(f"[conflict] {n1} vs {n2}: 重叠 {len(shared)} 硬分歧 {hard} "
                  f"({hard / len(shared):.1%})")


def split_by_image(aug_rows, queries, val_ratio=0.2, n_shards=2, seed=7):
    """按【根 qid 所属图像】分组划分，返回 (val, [shard1, shard2, ...])。

    同一张图的所有行落在同一侧，确保验证集不与训练集共享图像。
    训练部分再均分为 n_shards 份，用于训练多个学生模型 —— 不同监督
    批次是集成多样性的有效来源（换随机种子或降分辨率均已验证无效）。
    """
    images = sorted({queries[root_qid(k)]["visible"] for k in aug_rows})
    rng = random.Random(seed)
    shuffled = list(images)
    rng.shuffle(shuffled)

    n_val = int(len(shuffled) * val_ratio)
    val_imgs = set(shuffled[:n_val])
    train_imgs = shuffled[n_val:]

    shard_imgs = []
    size = len(train_imgs) // n_shards
    for i in range(n_shards):
        lo = i * size
        hi = len(train_imgs) if i == n_shards - 1 else (i + 1) * size
        shard_imgs.append(set(train_imgs[lo:hi]))

    pick = lambda imgs: [k for k in aug_rows
                         if queries[root_qid(k)]["visible"] in imgs]
    val = pick(val_imgs)
    shards = [pick(s) for s in shard_imgs]

    # 划分互斥性校验
    assert not (val_imgs & set().union(*shard_imgs)), "验证集与训练集图像重叠"
    for i in range(n_shards):
        for j in range(i + 1, n_shards):
            assert not (shard_imgs[i] & shard_imgs[j]), f"分片 {i}/{j} 图像重叠"
    return val, shards, val_imgs, shard_imgs


def main():
    ap = argparse.ArgumentParser(description="合并教师信号并划分数据集")
    ap.add_argument("--data-root", required=True, help="官方复赛数据集根目录")
    ap.add_argument("--teacher-labels", nargs="+", required=True,
                    help="教师信号文件，按时间顺序给出（后面的覆盖前面的）")
    ap.add_argument("--aug-file", default="",
                    help="含查询改写增强的文件（用于训练）")
    ap.add_argument("--out-dir", default="work")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--n-shards", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    queries = load_queries(args.data_root)
    print(f"[data] queries.json 共 {len(queries)} 条查询")

    # --- 教师信号合并与核查 ---
    labels = merge_teacher_labels(args.teacher_labels, queries)
    issues = audit_labels(labels, queries)
    if issues:
        print("[audit] 发现问题：")
        for x in issues[:20]:
            print("   ", x)
        raise SystemExit(1)
    report_batch_conflicts(args.teacher_labels, queries)

    out = os.path.join(args.out_dir, "teacher_labels.json")
    json.dump(labels, open(out, "w"), ensure_ascii=False)
    print(f"[data] 教师信号 -> {out}（{len(labels)} 条，"
          f"覆盖测试集 {len(labels) / len(queries):.1%}）")

    # 全量 qid 清单，供推理脚本使用
    json.dump(list(queries), open(os.path.join(args.out_dir, "all_qids.json"), "w"))

    # --- 训练集划分（需要带改写增强的文件）---
    if not args.aug_file:
        print("[data] 未提供 --aug-file，跳过训练集划分")
        return
    aug = json.load(open(args.aug_file))
    aug_rows = [k for k in aug if root_qid(k) in queries]
    print(f"\n[split] 增强文件 {len(aug)} 行，有效 {len(aug_rows)} 行，"
          f"后缀分布 {dict(Counter(k.split('__')[1] if '__' in k else 'none' for k in aug_rows))}")

    val, shards, val_imgs, shard_imgs = split_by_image(
        aug_rows, queries, args.val_ratio, args.n_shards, args.seed)
    json.dump(val, open(os.path.join(args.out_dir, "split_val.json"), "w"))
    json.dump(sorted({root_qid(k) for k in val}),
              open(os.path.join(args.out_dir, "split_val_qids.json"), "w"))
    print(f"[split] 验证集 {len(val_imgs)} 图 / {len(val)} 行 / "
          f"{len({root_qid(k) for k in val})} 真实 qid")
    for i, (rows, imgs) in enumerate(zip(shards, shard_imgs)):
        name = chr(ord("A") + i)
        json.dump(rows, open(os.path.join(args.out_dir, f"split_{name}.json"), "w"))
        print(f"[split] 训练分片 {name}: {len(imgs)} 图 / {len(rows)} 行")
    print("[split] 图像级互斥性校验通过")

    # 验证集标注（真实 qid 口径），用于评测学生模型
    val_labels = {k: labels[k] for k in {root_qid(x) for x in val} if k in labels}
    json.dump(val_labels,
              open(os.path.join(args.out_dir, "val_labels.json"), "w"),
              ensure_ascii=False)
    print(f"[split] 验证集标注 {len(val_labels)} 条 -> val_labels.json")


if __name__ == "__main__":
    main()
