"""教师标注：调用 Kimi K3 API 为官方查询产生边界框监督信号。

本脚本是蒸馏流程的第一环。输入为官方 `queries.json` 中的图像与查询文本，
输出为每条查询的边界框，作为后续学生模型的监督信号。

设计要点：

断点续跑
    API 调用耗时且可能限流，结果按条 flush + fsync 落盘，
    重启后自动跳过已完成条目。

并发与限流
    用线程池并发请求，失败按指数退避重试，避免因瞬时限流丢数据。

坐标口径
    要求教师输出 0-1000 归一化网格（与学生模型的输出格式一致），
    解析后统一转为 [0,1]，便于直接用作训练标签。

环境变量：
    KIMI_API_KEY    API 密钥（必需）
    KIMI_BASE_URL   API 端点，默认 https://api.moonshot.cn/v1
    KIMI_MODEL      模型名，默认 kimi-k3

用法：
    export KIMI_API_KEY=<YOUR_API_KEY>
    python -m teacher.annotate \\
        --data-root /path/to/复赛数据集 \\
        --out work/teacher_batch.json \\
        --limit 500 --workers 4
"""
import argparse
import base64
import io
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils import geometry as mz   # noqa: E402
from utils import prompts as mp    # noqa: E402

# 教师提示词与学生训练/推理所用的提示词保持一致，
# 使监督信号的格式与学生的输出空间对齐。
TEACHER_SYSTEM = mp.SYSTEM_PROMPT
TEACHER_USER = mp.USER_TEMPLATE

MAX_SIDE = 1536      # 上传前的长边上限，控制请求体积
RETRY_MAX = 5


def encode_image(path, max_side=MAX_SIDE):
    """读图、按长边限制缩放、编码为 data URL。

    坐标是归一化的，缩放不影响标签口径。
    """
    img = Image.open(path).convert("RGB")
    if max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize((max(1, int(img.width * scale)),
                          max(1, int(img.height * scale))), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/jpeg;base64,{b64}"


def call_teacher(client, model, image_url, query):
    """单次请求，返回 (bbox 或 None, 原始回复)。"""
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": TEACHER_SYSTEM},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": TEACHER_USER.format(query=query)},
            ]},
        ],
        temperature=0.0,       # 监督信号需要可复现，不采样
        max_tokens=64,
    )
    text = resp.choices[0].message.content or ""
    boxes = mp.parse_boxes(text)
    if not boxes:
        return None, text
    box = mp.grid_to_norm(boxes[0])
    return (box if mz.sanity_ok(box) else None), text


def annotate_one(client, model, data_root, qid, rec, max_side):
    """带退避重试的单条标注。"""
    last = ""
    for attempt in range(1, RETRY_MAX + 1):
        try:
            url = encode_image(os.path.join(data_root, rec["visible"]), max_side)
            box, text = call_teacher(client, model, url, rec["query"])
            return {"qid": qid, "bbox": box, "raw": text.strip()[:200]}
        except Exception as exc:                      # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
            if attempt == RETRY_MAX:
                break
            # 指数退避 + 抖动，避免并发重试撞在一起
            time.sleep(min(60, 2 ** attempt) * (0.5 + random.random()))
    return {"qid": qid, "bbox": None, "err": last}


def main():
    ap = argparse.ArgumentParser(description="调用 Kimi K3 API 产生监督信号")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True, help="输出 JSON（可续跑）")
    ap.add_argument("--qids", default="", help="限定 qid 清单（JSON 列表）")
    ap.add_argument("--limit", type=int, default=0, help="仅标注前 N 条")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-side", type=int, default=MAX_SIDE)
    ap.add_argument("--model", default=os.environ.get("KIMI_MODEL", "kimi-k3"))
    args = ap.parse_args()

    api_key = os.environ.get("KIMI_API_KEY")
    if not api_key:
        raise SystemExit("请先设置环境变量 KIMI_API_KEY")
    base_url = os.environ.get("KIMI_BASE_URL", "https://api.moonshot.cn/v1")

    try:
        from openai import OpenAI          # Kimi 提供 OpenAI 兼容接口
    except ImportError:
        raise SystemExit("缺少依赖：pip install openai")
    client = OpenAI(api_key=api_key, base_url=base_url)

    queries = json.load(open(os.path.join(args.data_root, "queries",
                                          "queries.json")))
    todo = json.load(open(args.qids)) if args.qids else list(queries)

    # 续跑：已有结果直接跳过
    done = {}
    if os.path.exists(args.out):
        done = json.load(open(args.out))
        print(f"[teacher] 已有 {len(done)} 条，续跑")
    todo = [q for q in todo if q not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[teacher] 本次待标注 {len(todo)} 条，模型 {args.model}")
    if not todo:
        return

    lock = threading.Lock()
    t0 = time.time()
    n_ok = n_fail = 0

    def flush():
        tmp = args.out + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(done, fh, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, args.out)          # 原子替换，避免写坏已有结果

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(annotate_one, client, args.model,
                               args.data_root, q, queries[q], args.max_side): q
                   for q in todo}
        for i, fut in enumerate(futures, 1):
            res = fut.result()
            qid = res["qid"]
            with lock:
                if res.get("bbox"):
                    rec = queries[qid]
                    done[qid] = {
                        "visible": rec["visible"], "infrared": rec["infrared"],
                        "depth": rec["depth"], "query": rec["query"],
                        "bbox": [round(c, 6) for c in res["bbox"]],
                    }
                    n_ok += 1
                else:
                    n_fail += 1
                if i % 20 == 0 or i == len(futures):
                    flush()
                    rate = i / max(1e-9, time.time() - t0)
                    print(f"[teacher] {i}/{len(futures)} 成功 {n_ok} 失败 {n_fail} "
                          f"{rate:.2f} 条/秒 "
                          f"剩余 {(len(futures) - i) / max(1e-9, rate) / 60:.1f} 分钟",
                          flush=True)
    flush()
    print(f"[teacher] 完成：累计 {len(done)} 条 -> {args.out}")
    if n_fail:
        print(f"[teacher] 本次 {n_fail} 条未取得有效框（模型判定不存在或请求失败），"
              f"可重跑本脚本续补")


if __name__ == "__main__":
    main()
