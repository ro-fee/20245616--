"""提示词模板与坐标解析。

Qwen3-VL 原生输出 0-1000 归一化网格坐标，本模块负责构造提示词并把模型
回复解析成 [0,1] 区间的 xyxy 框。

注意：SYSTEM_PROMPT 与 USER_TEMPLATE 为经过验证的固定文本，修改措辞会
直接影响坐标精度与弃权行为，请勿改动。
"""
import json
import re

COORD_SCALE = 1000  # Qwen3-VL 的坐标网格上限（Qwen2.5-VL 为绝对像素，不可混用）

SYSTEM_PROMPT = (
    "You are a precise visual grounding model. Given an image and a text "
    "description of exactly one object, you return that object's bounding box."
)

USER_TEMPLATE = (
    "Locate the queried object in this image. Return its tight bounding box "
    'normalized to 0-1000, as {{"bbox_2d": [x1,y1,x2,y2]}}. If the queried '
    "object is absent, return []. Do not substitute a similar object.\n"
    "Query: {query}"
)


def build_user_prompt(query: str) -> str:
    return USER_TEMPLATE.format(query=query)


_NUM = r"-?\d+(?:\.\d+)?"
_BBOX_RE = re.compile(
    r"\[\s*(%s)\s*,\s*(%s)\s*,\s*(%s)\s*,\s*(%s)\s*\]" % (_NUM, _NUM, _NUM, _NUM)
)


def parse_boxes(text: str):
    """从模型回复中提取 0-1000 网格坐标框。

    模型显式返回 `[]`（判定目标不存在）或回复无法解析时返回空列表，
    调用方应据此回退到原有预测框。
    """
    if not text:
        return []
    # 首选：规范的 JSON 对象，含 bbox_2d 字段
    for blob in re.findall(r"\{[^{}]*\}", text):
        try:
            obj = json.loads(blob)
        except (ValueError, TypeError):
            continue
        val = obj.get("bbox_2d") if isinstance(obj, dict) else None
        if isinstance(val, list) and len(val) == 4:
            box = _clean(val)
            if box:
                return [box]
    # 兜底：裸的四元数字列表
    out = []
    for m in _BBOX_RE.finditer(text):
        box = _clean(m.groups())
        if box:
            out.append(box)
    return out[:1]


def _clean(vals):
    try:
        x1, y1, x2, y2 = (float(v) for v in vals)
    except (TypeError, ValueError):
        return None
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1 = max(0.0, min(float(COORD_SCALE), x1))
    y1 = max(0.0, min(float(COORD_SCALE), y1))
    x2 = max(0.0, min(float(COORD_SCALE), x2))
    y2 = max(0.0, min(float(COORD_SCALE), y2))
    if x2 - x1 < 1e-6 or y2 - y1 < 1e-6:
        return None
    return [x1, y1, x2, y2]


def grid_to_norm(box):
    """0-1000 网格 -> [0,1] 归一化（提交格式）。"""
    return [c / COORD_SCALE for c in box]


def norm_to_grid(box):
    return [c * COORD_SCALE for c in box]
