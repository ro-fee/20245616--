"""One agent session: the observe-act loop with gate, pruning and trajectory logging.

Loop (per model step):
  prune context -> call model with tool schemas -> execute each tool call
  -> gate checks -> append tool results (images go in a follow-up user message)
The session ends on `finish`, when every expected sample has a result, or at the
agent's step budget. Every step is appended to RUN/trajectory.jsonl and token usage
to RUN/usage.json, so cost and behaviour can be audited per image.
"""
import json
import os
import re
import sys
import time
from pathlib import Path

from .config import load_agent, load_project_config, skill_index
from .context import ContextManager
from .gate import EvidenceGate
from .permissions import Permissions
from .toolbox import ToolBox, schemas


class Session:
    def __init__(self, agent_id, prompt, model, keep_images=3, max_nudges=2):
        self.agent = load_agent(agent_id)
        self.prompt, self.model, self.max_nudges = prompt, model, max_nudges
        kv = dict(re.findall(r"^([A-Z_]+)=(.*)$", prompt, re.M))
        self.run_dir = Path(kv["RUN"]).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.result_file = self.run_dir / ("verdicts.jsonl" if agent_id == "kagent-judge" else
                                           "authored.jsonl" if agent_id == "kagent-author" else
                                           "answers.jsonl")
        self.expected = re.findall(r"^- (\S+):", prompt, re.M)
        perms = Permissions(load_project_config().get("permissions"), self.agent["permissions"])
        self.box = ToolBox(perms, self.run_dir)
        self.gate = EvidenceGate(self.sample_sources(kv.get("DATASET")))
        os.environ["KAGENT_WORKER"] = kv.get("WORKER", agent_id)
        self.ctx = ContextManager(keep_images=keep_images)
        self.traj = (self.run_dir / "trajectory.jsonl").open("a", encoding="utf-8")

    def sample_sources(self, dataset):
        """sample_id -> source image paths, so the gate knows which views belong to which sample."""
        if not dataset:
            return {}
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "core"))
        from common import load_queries
        root, _, queries = load_queries(dataset)
        return {sid: [root / q[k] for k in ("visible", "infrared", "depth") if q.get(k)]
                for sid, q in queries.items() if sid in self.expected}

    def system(self):
        skills = "\n".join(f"- `{sid}`：{desc}" for sid, (_, desc, _) in skill_index().items())
        base = (f"{self.agent['system']}\n\n## 可加载的 Skill（用 load_skill 按需加载）\n{skills}\n\n"
                "## 运行时说明\n工具通过 run_tool 调用；图像通过 view_image 查看。"
                "提交前运行时会检查你是否真的查看过概览图和该框的渲染图。")
        return self.ctx.system_with_notes(base)

    def remaining(self):
        done = set()
        if self.result_file.exists():
            for line in self.result_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done.add(rec.get("sample_id") or rec.get("pair_id", "").split("__")[0])
        return [s for s in self.expected if s not in done]

    def log(self, step, **event):
        self.traj.write(json.dumps({"step": step, "time": time.time(), **event}, ensure_ascii=False) + "\n")
        self.traj.flush()

    def execute(self, step, call, images):
        name = call["function"]["name"]
        try:
            args = json.loads(call["function"]["arguments"] or "{}")
        except ValueError:
            return {"ok": False, "error": "arguments are not valid JSON"}
        if name == "run_tool":
            blocked = self.gate.check_commit(args["tool"], args["args"])
            if blocked:
                result = {"ok": False, "blocked_by_gate": True, "error": blocked}
            else:
                call_args = list(args["args"])
                if args["tool"] == "submit_answer.py" and "--sample-id" in call_args:
                    # the runtime, not the model, states which modalities were actually shown
                    sid = call_args[call_args.index("--sample-id") + 1]
                    call_args += ["--attested-viewed", ",".join(self.gate.attested(sid)) or "none"]
                result = self.box.run_tool(args["tool"], call_args)
                advice = self.gate.after_tool(args["tool"], args["args"], result)
                if advice:
                    result["runtime_advice"] = advice
        elif name == "view_image":
            result, url = self.box.view_image(args["path"])
            if url:
                self.gate.after_view(result["path"])
                images.append((url, {**result, "step": step}))
        elif name == "load_skill":
            result = self.box.load_skill(args["id"])
        elif name == "write_json":
            result = self.box.write_json(args["path"], args["content"])
        elif name == "note":
            result = self.ctx.add_note(args["text"])
        elif name == "finish":
            result = {"ok": True, "finish": True, "remaining": self.remaining()}
        else:
            result = {"ok": False, "error": f"unknown function {name}"}
        self.log(step, call=name, args=args, ok=result.get("ok"),
                 gate=result.get("blocked_by_gate", False),
                 summary=json.dumps(result, ensure_ascii=False)[:300])
        return result

    def run(self):
        messages = [{"role": "system", "content": self.system()},
                    {"role": "user", "content": self.prompt}]
        nudges, steps, tools = 0, self.agent["steps"], schemas()
        for step in range(1, steps + 1):
            messages[0]["content"] = self.system()
            self.ctx.prune(messages)
            reply = self.model.complete(self.ctx.wire(messages), tools)
            messages.append(reply)
            calls, images, finished = reply.get("tool_calls", []), [], False
            for call in calls:
                result = self.execute(step, call, images)
                finished |= bool(result.get("finish"))
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": json.dumps(result, ensure_ascii=False)})
            if images:
                parts = [{"type": "text", "text": "以下是你请求查看的图像："}]
                meta = {}
                for url, info in images:
                    meta[len(parts)] = info
                    parts.append({"type": "image_url", "image_url": {"url": url}})
                messages.append({"role": "user", "content": parts, "_image_meta": meta})
            left = self.remaining()
            if not left and (finished or not calls):
                break
            if (finished or not calls) and left:
                if nudges >= self.max_nudges:
                    break
                nudges += 1
                messages.append({"role": "user", "content": f"还有未提交的样本：{', '.join(left)}。"
                                 "请继续处理；确实无法确定的请提交 --status unresolved 或 deferred。"})
        summary = {"agent": self.agent["id"], "steps": step, "remaining": self.remaining(),
                   "usage": self.model.usage.as_dict()}
        (self.run_dir / "usage.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
        self.log(step, call="end", **summary)
        self.traj.close()
        return summary
