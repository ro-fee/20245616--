"""Install the shared configuration into the layout the OpenCode runtime expects.

OpenCode reads `.opencode/agents`, `.opencode/skills` and `opencode.jsonc` from its working
directory. This copies them from ../configs into src/ so `opencode run` can be used instead of
`python -m krt`. Existing files are overwritten; nothing outside src/ is touched.
"""
import shutil
from pathlib import Path

SRC = Path(__file__).resolve().parent
CONFIGS = SRC.parent / "configs"

shutil.copy2(CONFIGS / "opencode.jsonc", SRC / "opencode.jsonc")
for name in ("agents", "skills"):
    target = SRC / ".opencode" / name
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(CONFIGS / name, target)
print(f"installed {len(list((SRC / '.opencode').rglob('*.md')))} agent/skill files into {SRC / '.opencode'}")
