"""Evidence gate: hard checks enforced by the runtime, not by the prompt.

Prompts can ask a model to look before it commits; only the runtime can verify that
it did. Two levels, matching the worker record lifecycle in the annotation log:
  candidate / pending_review  the sample's source image (visible, infrared or depth),
                              a make_views overview, or a crop/render of it was
                              actually shown to the model in this session
  reviewed                    additionally, the exact box being committed was
                              rendered (draw_boxes or review_render) and that render
                              was viewed after it was made
Authored queries (submit_query.py) and accepted fixes (decide_fix.py accept/modify)
follow the reviewed rule. The gate also counts
verify rounds per sample and advises `unresolved`/`deferred` past the limit.
"""
from pathlib import Path

BOXED = ("candidate", "reviewed", "pending_review", "committed")


def _flag(args, name, n=1):
    if name not in args:
        return None
    i = args.index(name)
    return args[i + 1:i + 1 + n]


class EvidenceGate:
    def __init__(self, sources=None, max_rounds=3):
        self.sources = {k: {str(Path(p).resolve()) for p in v} for k, v in (sources or {}).items()}
        self.viewed = set()                    # resolved paths shown to the model
        self.seen_samples = set()              # samples whose source/overview/crop was viewed
        self.modalities = {}                   # sample_id -> {"visible"|"infrared"|"depth"} actually shown
        self.pending = {}                      # produced image path -> sample_id
        self.renders = {}                      # (sample_id, box) -> [paths]
        self.rounds = {}
        self.max_rounds = max_rounds

    def _produced(self, sid, paths):
        for p in paths:
            self.pending[str(Path(p).resolve())] = sid

    def after_tool(self, tool, args, result):
        """Record evidence produced by a successful tool call; may return advice text."""
        if not result.get("ok"):
            return None
        res, sid = result["result"], (_flag(args, "--sample-id") or [None])[0]
        if tool == "core/make_views.py" and sid:
            self._produced(sid, [res["preview"]])
        elif tool in ("core/crop_image.py", "part_crop.py", "grid_crop.py", "flip_view.py") and sid:
            self._produced(sid, [res["image"]])
        if tool in ("core/draw_boxes.py", "review_render.py") and sid and _flag(args, "--box", 4):
            box = tuple(int(v) for v in _flag(args, "--box", 4))
            out = Path(res["output"]).resolve()
            paths = [str(out / n) for n in ("full.jpg", "detail.png", "review.jpg")]
            self.renders[(sid, box)] = paths
            self._produced(sid, paths)
            self.rounds[sid] = self.rounds.get(sid, 0) + 1
            if self.rounds[sid] > self.max_rounds:
                return (f"{sid} 已自检 {self.rounds[sid]} 轮，超过上限 {self.max_rounds}："
                        f"请提交 --status unresolved（或 deferred）并在 --fact 写明原因。")
        return None

    def after_view(self, path):
        p = str(Path(path).resolve())
        self.viewed.add(p)
        for sid, paths in self.sources.items():
            if p in paths:
                self.seen_samples.add(sid)
                self.modalities.setdefault(sid, set()).add(self._modality_of(p))
        if p in self.pending:
            sid = self.pending[p]
            self.seen_samples.add(sid)
            self.modalities.setdefault(sid, set()).update(self._modalities_of_produced(p))

    @staticmethod
    def _modality_of(p):
        low = p.replace("\\", "/").lower()
        return "infrared" if "/infrared/" in low else "depth" if "/depth/" in low else "visible"

    def _modalities_of_produced(self, p):
        """Which modalities a produced image shows. A make_views overview has one panel per
        modality; crops, renders and flips are RGB unless made from another modality's file."""
        low = p.replace("\\", "/").lower()
        if low.endswith("modalities.jpg"):
            return {"visible", "infrared", "depth"}
        return {"infrared"} if "/infrared/" in low else {"depth"} if "/depth/" in low else {"visible"}

    def attested(self, sid):
        """Modalities the runtime saw the model look at for this sample (not self-reported)."""
        return sorted(self.modalities.get(sid, set()))

    def check_commit(self, tool, args):
        """Return None if allowed, else the reason the commit is blocked."""
        if tool not in ("submit_answer.py", "submit_query.py", "decide_fix.py") or "--finish" in args:
            return None
        if tool == "decide_fix.py":
            status = {"accept": "reviewed", "modify": "reviewed"}.get((_flag(args, "--decision") or [""])[0])
        else:
            status = (_flag(args, "--status") or ["candidate"])[0]
        if status not in BOXED:
            return None
        sid, box = (_flag(args, "--sample-id") or [None])[0], _flag(args, "--box", 4)
        if not sid or not box:
            return None                        # the tool itself will reject it
        if sid not in self.seen_samples:
            return f"提交被拦截：本会话还没有查看过 {sid} 的原图、概览图或裁剪图。"
        if status in ("reviewed", "committed") or tool == "submit_query.py":
            paths = self.renders.get((sid, tuple(int(v) for v in box)))
            if not paths:
                return (f"提交被拦截：status={status} 需要先用 core/draw_boxes.py 渲染框 {box}，"
                        f"查看 detail.png 后再提交；只看过原图时请先提交 candidate。")
            if not any(p in self.viewed for p in paths):
                return f"提交被拦截：已渲染但还没查看 {paths[1]}，请先 view_image。"
        return None
