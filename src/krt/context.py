"""Context management: image pruning, notes, and text compaction.

Images dominate the cost of a multi-turn grounding session, and every past image is
re-sent with every request. The pruner keeps only the most recent `keep_images`
image parts; older ones are replaced by a one-line placeholder (path, sha, step),
so the model can view the file again if it really needs it. Observations the model
wants to keep go through the `note` tool and are re-injected into the system prompt.
Long tool outputs older than `keep_text_turns` turns are truncated.
"""
import json


class ContextManager:
    def __init__(self, keep_images=3, keep_text_turns=6, max_tool_chars=400):
        self.keep_images, self.keep_text_turns = keep_images, keep_text_turns
        self.max_tool_chars = max_tool_chars
        self.notes = []

    def add_note(self, text):
        self.notes.append(text.strip()[:400])
        return {"ok": True, "notes": len(self.notes)}

    def system_with_notes(self, system):
        if not self.notes:
            return system
        return system + "\n\n## 你记下的观察\n" + "\n".join(f"- {n}" for n in self.notes[-30:])

    def prune(self, messages):
        """Rewrite older parts of `messages` in place; returns number of pruned images."""
        image_slots = []
        for mi, msg in enumerate(messages):
            if isinstance(msg.get("content"), list):
                for pi, part in enumerate(msg["content"]):
                    if part.get("type") == "image_url":
                        image_slots.append((mi, pi))
        pruned = 0
        for mi, pi in image_slots[:-self.keep_images] if self.keep_images else image_slots:
            meta = messages[mi].get("_image_meta", {}).get(pi, {})
            messages[mi]["content"][pi] = {"type": "text", "text": (
                f"[图像已移出上下文：{meta.get('path', '?')} sha={meta.get('sha256', '?')[:12]}，"
                f"第 {meta.get('step', '?')} 步查看过；如需再看请重新 view_image]")}
            pruned += 1
        tool_turns = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
        for i in tool_turns[:-self.keep_text_turns]:
            text = messages[i]["content"]
            if len(text) > self.max_tool_chars:
                messages[i]["content"] = text[:self.max_tool_chars] + " …[已截断]"
        return pruned

    @staticmethod
    def wire(messages):
        """Strip runtime-only keys before sending to the API."""
        return [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]

    @staticmethod
    def estimate_tokens(messages):
        chars = sum(len(json.dumps(m.get("content"), ensure_ascii=False)) for m in messages)
        images = sum(1 for m in messages if isinstance(m.get("content"), list)
                     for p in m["content"] if p.get("type") == "image_url")
        return chars // 3 + images * 1500
