"""Load the shared configuration: opencode.jsonc rules, agent markdown, skill index.

KRT (KAgent Runtime) reuses the OpenCode file layout so the same agents, skills and
permission rules drive both runtimes: `agents/<id>.md` (YAML frontmatter + system prompt
body), `skills/<id>/SKILL.md`, and the ordered `permissions` list in opencode.jsonc where the
last matching rule wins. All of them live in the configs directory next to src/ (override
with the KAGENT_CONFIG_DIR environment variable). For the OpenCode runtime, setup_opencode.py
copies them into the `.opencode/` layout OpenCode expects.
"""
import os
import json
import re
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parent.parent
CONFIG_DIR = Path(os.environ.get("KAGENT_CONFIG_DIR") or PROJECT.parent / "configs").resolve()


def strip_jsonc(text):
    """Remove // and /* */ comments and trailing commas outside string literals."""
    out, i, n, in_str = [], 0, len(text), False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 1
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
            out.append(c)
        elif text.startswith("//", i):
            while i < n and text[i] != "\n":
                i += 1
            continue
        elif text.startswith("/*", i):
            i = text.index("*/", i) + 2
            continue
        else:
            out.append(c)
        i += 1
    return re.sub(r",(\s*[}\]])", r"\1", "".join(out))


def load_project_config(path=None):
    path = Path(path or CONFIG_DIR / "opencode.jsonc")
    return json.loads(strip_jsonc(path.read_text(encoding="utf-8")))


def split_frontmatter(text):
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.S)
    if not m:
        return {}, text
    return yaml.safe_load(m.group(1)) or {}, m.group(2)


def load_agent(agent_id):
    path = CONFIG_DIR / "agents" / f"{agent_id}.md"
    if not path.is_file():
        raise ValueError(f"Unknown agent: {agent_id}")
    meta, body = split_frontmatter(path.read_text(encoding="utf-8"))
    return {"id": agent_id, "meta": meta, "system": body.strip(),
            "steps": int(meta.get("steps", 60)), "permissions": meta.get("permissions") or []}


def skill_index():
    """id -> (name, description, path) for every skill with a description."""
    out = {}
    for path in sorted((CONFIG_DIR / "skills").glob("*/SKILL.md")):
        meta, _ = split_frontmatter(path.read_text(encoding="utf-8"))
        if meta.get("description"):
            out[path.parent.name] = (meta.get("name", path.parent.name), meta["description"], path)
    return out


def load_skill_body(skill_id):
    index = skill_index()
    if skill_id not in index:
        raise ValueError(f"Unknown skill: {skill_id}")
    _, body = split_frontmatter(index[skill_id][2].read_text(encoding="utf-8"))
    return body.strip()
