"""图像裁剪、放大、坐标还原与框的几何运算。"""

# 17 个上下文词。含这些词的查询依赖全局视野（序数、方位、比较关系），
# 裁剪会破坏判断依据，故一律跳过。
CONTEXT_WORDS = (
    "first", "second", "third", "fourth", "fifth",
    "leftmost", "rightmost", "topmost", "bottommost",
    "nearest", "farthest", "closest",
    "middle", "center", "centre", "between",
    "from the",
)

DEFAULT_SCALE = 3.0
DEFAULT_MIN_SIDE_FRAC = 0.20
DEFAULT_AREA_MAX = 0.03      # mid3: the validated 0.8130 operating point
DEFAULT_MIN_WIDTH = 1000     # excludes the 640x360 subset (6.0)


def has_context_word(query: str) -> bool:
    q = (query or "").lower()
    return any(w in q for w in CONTEXT_WORDS)


def box_area_frac(box):
    """box 为 [0,1] 归一化 xyxy。"""
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def should_zoom(box, query, img_w, img_h,
                area_max=DEFAULT_AREA_MAX, min_width=DEFAULT_MIN_WIDTH):
    """三重门控：面积 <= 3%、不含全局关系词、原图宽度 >= 1000。"""
    if img_w < min_width:
        return False
    if has_context_word(query):
        return False
    return 0.0 < box_area_frac(box) <= area_max


def expand_box(box, img_w, img_h, scale=DEFAULT_SCALE,
               min_side_frac=DEFAULT_MIN_SIDE_FRAC):
    """把归一化框扩展为像素裁剪窗口，并裁剪到画幅内。

    尽量保持中心对齐；窗口触边时向内平移以保留完整尺寸。
    """
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0 * img_w
    cy = (y1 + y2) / 2.0 * img_h
    bw = (x2 - x1) * img_w
    bh = (y2 - y1) * img_h

    win_w = max(bw * scale, min_side_frac * img_w)
    win_h = max(bh * scale, min_side_frac * img_h)
    win_w = min(win_w, float(img_w))
    win_h = min(win_h, float(img_h))

    left = cx - win_w / 2.0
    top = cy - win_h / 2.0
    left = min(max(0.0, left), img_w - win_w)
    top = min(max(0.0, top), img_h - win_h)
    return (left, top, left + win_w, top + win_h)


def make_crop(img, window, target_width=1344, never_downscale=True,
              max_tokens_px=6000):
    """裁剪后缩放。返回 (裁剪图, 窗口, 缩放系数)。

    never_downscale 是关键开关：若允许降采样，会有近半数裁剪被缩到低于原生
    分辨率，等于丢掉了裁剪本想取回的像素细节。
    """
    left, top, right, bottom = window
    box = (int(round(left)), int(round(top)), int(round(right)), int(round(bottom)))
    crop = img.crop(box)
    cw, ch = crop.size
    if cw <= 0 or ch <= 0:
        return crop, window, 1.0
    factor = target_width / float(cw)
    if never_downscale and factor < 1.0:
        factor = 1.0
    # 视觉 token 预算：高瘦窗口在高倍放大下会突破 max_model_len
    # （曾出现 9061 token 超过 8192 上限导致引擎崩溃）。
    # 按像素总量封顶，牺牲少量放大倍数换取不崩。
    if max_tokens_px is not None:
        max_px = max_tokens_px * 28 * 28
        if cw * ch * factor * factor > max_px:
            factor = (max_px / float(cw * ch)) ** 0.5
            if never_downscale and factor < 1.0:
                factor = 1.0
    if abs(factor - 1.0) > 1e-9:
        crop = crop.resize((max(1, int(round(cw * factor))),
                            max(1, int(round(ch * factor)))), 3)  # BICUBIC
    return crop, window, factor


def map_back(box_grid, window, src_size, coord_scale=1000):
    """裁剪窗口内的网格坐标 -> 全图归一化坐标。

    src_size 为 (宽, 高) 元组，不是解包后的两个参数。
    """
    img_w, img_h = src_size
    left, top, right, bottom = window
    win_w = right - left
    win_h = bottom - top
    x1, y1, x2, y2 = box_grid
    fx1 = (left + x1 / coord_scale * win_w) / img_w
    fy1 = (top + y1 / coord_scale * win_h) / img_h
    fx2 = (left + x2 / coord_scale * win_w) / img_w
    fy2 = (top + y2 / coord_scale * win_h) / img_h
    return [_clamp01(fx1), _clamp01(fy1), _clamp01(fx2), _clamp01(fy2)]


def _clamp01(v):
    return max(0.0, min(1.0, v))


def sanity_ok(box, min_side=1e-4):
    """拦截退化或反转的框，避免写入提交文件。"""
    if not box or len(box) != 4:
        return False
    x1, y1, x2, y2 = box
    if any((c < -1e-9 or c > 1 + 1e-9) for c in box):
        return False
    return (x2 - x1) > min_side and (y2 - y1) > min_side


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ub = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = ua + ub - inter
    return inter / denom if denom > 0 else 0.0
