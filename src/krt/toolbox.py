"""Tool registry and executors exposed to the model.

Instead of a free shell, the model gets one `run_tool` function whose `tool` argument
is an enum of the CLIs declared in configs/tool_profile.json. Commands are executed
without a shell (argument list), checked against the `shell` permission rules as
the string "python tools/<tool> ...", and must print one JSON object.
"""
import base64
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

from .config import CONFIG_DIR, PROJECT, load_skill_body, skill_index

TOOL_ROOT = PROJECT / "tools"


def allowed_tools():
    profile = json.loads((CONFIG_DIR / "tool_profile.json").read_text(encoding="utf-8"))
    return sorted(profile["tools"]["core"] + list(profile["tools"]["specialized"]))


def schemas():
    names = allowed_tools()
    fn = lambda name, desc, props, req: {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": req,
                       "additionalProperties": False}}}
    return [
        fn("run_tool", "Run one project CLI tool. args are passed verbatim, e.g. "
           "[\"--dataset\", \"D\", \"--sample-id\", \"s1\", \"--box\", \"1\", \"2\", \"30\", \"40\"].",
           {"tool": {"type": "string", "enum": names},
            "args": {"type": "array", "items": {"type": "string"}}}, ["tool", "args"]),
        fn("view_image", "Look at an image file produced by a tool or in the dataset.",
           {"path": {"type": "string"}}, ["path"]),
        fn("load_skill", "Load a skill's instructions by id.",
           {"id": {"type": "string", "enum": sorted(skill_index())}}, ["id"]),
        fn("write_json", "Write a small JSON file (candidate boxes etc.) inside the run directory.",
           {"path": {"type": "string"}, "content": {"type": "string", "description": "JSON text"}},
           ["path", "content"]),
        fn("note", "Save an observation that stays visible after old images leave the context.",
           {"text": {"type": "string"}}, ["text"]),
        fn("finish", "End the session after every sample has a record (reviewed, unresolved, deferred ...).",
           {"summary": {"type": "string"}}, ["summary"]),
    ]


class ToolBox:
    def __init__(self, permissions, run_dir, timeout=180, view_max_side=1280):
        self.perm, self.run_dir = permissions, Path(run_dir).resolve()
        self.timeout, self.view_max_side = timeout, view_max_side
        self.tools = set(allowed_tools())

    def run_tool(self, tool, args):
        if tool not in self.tools:
            return {"ok": False, "error": f"tool not allowed: {tool}"}
        command = " ".join(["python", f"tools/{tool}", *args])
        if not self.perm.allowed("shell", command):
            return {"ok": False, "error": f"permission denied: {command}"}
        proc = subprocess.run([sys.executable, str(TOOL_ROOT / tool), *args], cwd=PROJECT,
                              capture_output=True, text=True, timeout=self.timeout,
                              encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
            return {"ok": False, "exit_code": proc.returncode, "error": " | ".join(tail)}
        try:
            return {"ok": True, "result": json.loads(proc.stdout.strip().splitlines()[-1])}
        except (ValueError, IndexError):
            return {"ok": False, "error": "tool did not print JSON", "stdout": proc.stdout[-300:]}

    def view_image(self, path, max_side=None):
        p = Path(path) if Path(path).is_absolute() else PROJECT / path
        p = p.resolve()
        if not self.perm.allowed("read", str(p)):
            return {"ok": False, "error": f"permission denied: {p}"}, None
        if not p.is_file():
            return {"ok": False, "error": f"no such file: {p}"}, None
        raw = p.read_bytes()
        with Image.open(io.BytesIO(raw)) as image:
            image = image.convert("RGB")
            size = image.size
            image.thumbnail((max_side or self.view_max_side,) * 2)
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=90)
        url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        info = {"ok": True, "path": str(p), "sha256": hashlib.sha256(raw).hexdigest(),
                "source_size": list(size), "shown_size": list(image.size)}
        return info, url

    def load_skill(self, skill_id):
        if not self.perm.allowed("skill", skill_id):
            return {"ok": False, "error": f"skill not permitted: {skill_id}"}
        return {"ok": True, "skill": skill_id, "instructions": load_skill_body(skill_id)}

    def write_json(self, path, content):
        p = (Path(path) if Path(path).is_absolute() else self.run_dir / path).resolve()
        if not p.is_relative_to(self.run_dir) or not self.perm.allowed("edit", str(p)):
            return {"ok": False, "error": f"write denied: {p} (only inside RUN, never result files)"}
        try:
            value = json.loads(content)
        except ValueError as exc:
            return {"ok": False, "error": f"invalid JSON: {exc}"}
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        return {"ok": True, "path": str(p)}
