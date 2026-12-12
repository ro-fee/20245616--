"""复核视觉定位项目的仲裁、门控与数据统计。默认只做不依赖私有文件的检查。"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics as st
import sys
import zipfile

src = Path(__file__).resolve().parent / "src"
sys.path[:0] = [str(src), str(src / "tools")]
from pipeline.arbitrate import legal, is_placeholder, PLACEHOLDER, arbitrate
from utils.geometry import iou
from classify_query import classify
from krt.gate import EvidenceGate


def check_archives(train_path, submission_path):
    with zipfile.ZipFile(train_path) as z:
        train, val = (json.loads(z.read(s + ".json")) for s in ("train", "val"))
        print(
            "三模态缺失路径数",
            sum(
                r[m] not in z.NameToInfo
                for r in train + val
                for m in ["visible", "infrared", "depth"]
            ),
        )
    with zipfile.ZipFile(submission_path) as z:
        submit = list(json.loads(z.read("queries.json")).values())

    def name(r):
        return Path(r["visible"]).name

    def photos(rs):
        return set(map(name, rs))

    def area(r):
        x, y, X, Y = r["bbox"]
        return (X - x) * (Y - y)

    def cats(r):
        return classify(r["query"])["categories"]

    def summary(rs):
        print(
            "样本、图像路径、文件名、非法框、占位框",
            len(rs),
            len(set(r["visible"] for r in rs)),
            len(photos(rs)),
            sum(not legal(r["bbox"]) for r in rs),
            sum(is_placeholder(r["bbox"]) for r in rs),
        )
        c = Counter(k for r in rs for k in cats(r))
        print(
            "类别",
            sorted(c.items()),
            "面积中位数",
            st.median(map(area, rs)),
            "小于 0.3%、3%",
            *[sum(area(r) < a for r in rs) for a in (0.003, 0.03)],
        )

    def check(rs):
        byname = defaultdict(list)
        for r in submit:
            byname[name(r)].append(r)
        matches = [r for r in rs if name(r) in byname]
        print(
            "同名文件、同名样本、同图同文本、同图同框（坐标四舍五入至六位）",
            len(photos(matches)),
            len(matches),
            sum(
                any(r["query"] == s["query"] for s in byname[name(r)]) for r in matches
            ),
            sum(
                any(
                    [round(v, 6) for v in r["bbox"]] == [round(v, 6) for v in s["bbox"]]
                    for s in byname[name(r)]
                )
                for r in matches
            ),
        )
        print(
            "同名且最大IoU≥0.999999",
            sum(
                max(iou(r["bbox"], s["bbox"]) for s in byname[name(r)]) >= 0.999999
                for r in matches
            ),
        )

    allrows = train + val
    for rs in [train, val, allrows, submit]:
        summary(rs)
    print(
        "训练及验证的路径交集和文件名交集",
        len(set(r["visible"] for r in train) & set(r["visible"] for r in val)),
        len(photos(train) & photos(val)),
    )
    for key in sorted(set(r["visible"].split("/")[1] for r in allrows)):
        rs = [r for r in allrows if r["visible"].split("/")[1] == key]
        print(
            key,
            len(rs),
            len(photos(rs)),
            sum(r["visible"].split("/")[1] == key for r in train),
        )
        check(rs)
    print("每张图对应查询数", Counter(Counter(r["visible"] for r in submit).values()))

    # 在连续坐标平面平移，不裁切。等宽等高框 IoU >= 0.5 当且仅当宽度 >= 3 倍水平偏移。
    def shift(rows):
        print(
            "组内总数及各偏移量下保留数",
            len(rows),
            [
                sum(r["bbox"][2] - r["bbox"][0] >= 3 * d - 1e-12 for r in rows)
                for d in (0.005, 0.01, 0.02)
            ],
        )

    for a, b in [(0, 0.003), (0.003, 0.03), (0.03, 1.01), (0, 1.01)]:
        shift([r for r in allrows if a <= area(r) < b])
    print("千分网格量化后 IoU 最小值及通过数")
    qs = [iou(r["bbox"], [round(x * 1000) / 1000 for x in r["bbox"]]) for r in allrows]
    print(min(qs), sum(x >= 0.5 for x in qs))


def check_rules():
    # 边界和回退测试。A 与 C 交并比恰为 0.6，A 与 B 不相交。
    A = [0, 0, 0.5, 0.5]
    B = [0.55, 0.55, 0.9, 0.9]
    C = [0.125, 0, 0.625, 0.5]
    assert iou(A, C) == 0.6
    for a, b, f, want in [
        (None, B, 0, B),
        (PLACEHOLDER, B, 0, B),
        ([0.6, 0, 0.5, 0.5], B, 0, B),
        (A, None, 0, A),
        (A, C, 1, A),
        (A, B, 1, B),
        (A, B, 0, A),
        (None, None, 0, PLACEHOLDER),
    ]:
        pred, why = arbitrate(
            ["q"], {"q": {"bbox": a}}, {"q": {"bbox": b}}, {"q"} if f else set(), 0.6
        )
        assert pred["q"] == want
        print("通过", why)

    # 向运行时发送模拟事件，测试检查条件，不调用模型、不读取真实图像。

    gate = EvidenceGate({"id": ["visible/example.png"]})
    args = ["--sample-id", "id", "--box", "10", "20", "30", "40"]

    def allowed(status, box=args):
        return gate.check_commit("submit_answer.py", box + ["--status", status]) is None

    assert not allowed("candidate")
    gate.after_view("visible/example.png")
    assert allowed("candidate")
    assert not allowed("reviewed")
    gate.after_tool(
        "core/draw_boxes.py", args, {"ok": True, "result": {"output": "example_render"}}
    )
    assert not allowed("reviewed")
    gate.after_view("example_render/detail.png")
    assert allowed("reviewed")
    assert not allowed("reviewed", args[:-1] + ["41"])
    print("证据门控测试通过 6 项")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, help="含 train.json 和 val.json 的训练包")
    parser.add_argument("--submission", type=Path, help="含 queries.json 的提交包")
    args = parser.parse_args()
    if not __debug__:
        parser.error("请关闭 Python 优化模式以启用断言")
    if bool(args.train) != bool(args.submission):
        parser.error("--train 和 --submission 需同时提供")
    if args.train:
        check_archives(args.train, args.submission)
    check_rules()


if __name__ == "__main__":
    main()
