"""Unattended batch runner: one agent session per image, parallel workers, resumable.

Each image gets its own run directory runs/<stage>/<image_key>/. The agent writes
answers only through tools/submit_answer.py into RUN/answers.jsonl. After a session
ends, IDs without an answer are retried in a new session (same RUN, so earlier
answers and intermediate files are reused); after --max-retries they are recorded
as `unfinished` and the queue moves on. A DONE marker makes finished images skip
on restart.

The runner command is configurable. The default is `opencode run`; its flags differ
between versions, so check `opencode run --help`. The self-built runtime is used with
    --runner '["python", "-m", "krt", "run", "--agent", "{agent}", "--prompt", "{prompt}"]'
and exits non-zero when samples are left, which this script then retries.
"""
import argparse
import collections
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT / "tools" / "core"))
from common import load_queries  # noqa: E402

DEFAULT_RUNNER = ["opencode", "run", "--agent", "{agent}", "{prompt}"]
LOCK = threading.Lock()


def image_key(visible):
    return Path(visible).with_suffix("").as_posix().replace("/", "__")


def latest(answers_path):
    """Latest record per sample. Judge verdicts are keyed by pair_id = <sample_id>__ab|ba."""
    out = {}
    if answers_path.exists():
        for line in answers_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                sid = rec.get("sample_id") or rec.get("pair_id", "").split("__")[0]
                if not sid:
                    continue                    # authored query rows; the image closes with a finish row
                out[sid] = {"sample_id": sid, "status": "reviewed", **rec}
    return out


def build_prompt(dataset, run_dir, ids, queries, hints, extra):
    lines = [f"DATASET={dataset}", f"RUN={run_dir}", *(f"{k}={v}" for k, v in extra.items()),
             f"本图共 {len(ids)} 条查询，逐条完成并提交："]
    for sid in ids:
        lines.append(f"- {sid}: {queries[sid]['query']}")
        if sid in hints:
            lines.append(f"  HINT: {hints[sid]}")
    return "\n".join(lines)


def run_image(args, queries, key, ids, hints, extra, runner):
    run_dir = (Path(args.runs_root) / args.stage / key).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    done_marker, answers = run_dir / "DONE", run_dir / args.result_file
    if done_marker.exists():
        return key, latest(answers), 0
    attempts = 0
    for attempts in range(1, args.max_retries + 2):
        todo = [s for s in ids if s not in latest(answers)]
        if not todo:
            break
        prompt = build_prompt(args.dataset, run_dir, todo, queries, hints, extra)
        cmd = [c.format(agent=args.agent, prompt=prompt) for c in runner]
        t0 = time.time()
        with (run_dir / f"session_{attempts}.log").open("w", encoding="utf-8") as log:
            try:
                proc = subprocess.run(cmd, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT,
                                      timeout=args.timeout, text=True)
                code = proc.returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
            log.write(f"\n[orchestrator] exit={code} seconds={time.time() - t0:.0f}\n")
    final = latest(answers)
    for sid in ids:
        final.setdefault(sid, {"sample_id": sid, "status": "unfinished"})
    done_marker.write_text(json.dumps({"attempts": attempts}), encoding="utf-8")
    return key, final, attempts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs-root", default=str(PROJECT / "runs"))
    ap.add_argument("--stage", required=True, help="p1_main | r1_blind | r1_flip | r2_hard ...")
    ap.add_argument("--agent", default="kagent")
    ap.add_argument("--ids", help="JSON list of sample IDs (default: all)")
    ap.add_argument("--hints", help="JSON {sample_id: hint} from qc_probes.py")
    ap.add_argument("--extra", nargs="*", default=[], help="KEY=VALUE lines added to every task")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per session")
    ap.add_argument("--runner", default=json.dumps(DEFAULT_RUNNER))
    ap.add_argument("--result-file", default="answers.jsonl",
                    help="verdicts.jsonl (judge), authored.jsonl (author), findings.jsonl (screener)")
    ap.add_argument("--images-per-session", type=int, default=1,
                    help="images handled by one session (screening groups of 25 in the log)")
    ap.add_argument("--worker-prefix", default="agent_",
                    help="session n gets WORKER=<prefix><nn>, e.g. agent_01, difficult_01, quality_01")
    args = ap.parse_args()

    _, _, queries = load_queries(args.dataset)
    ids = json.load(open(args.ids, encoding="utf-8")) if args.ids else list(queries)
    hints = json.load(open(args.hints, encoding="utf-8")) if args.hints else {}
    extra = dict(e.split("=", 1) for e in args.extra)
    runner = json.loads(args.runner)
    groups = collections.defaultdict(list)
    for sid in ids:
        groups[image_key(queries[sid]["visible"])].append(sid)
    keys = list(groups)
    k = max(1, args.images_per_session)
    sessions = {}
    for n, start in enumerate(range(0, len(keys), k), 1):
        chunk = keys[start:start + k]
        name = chunk[0] if k == 1 else f"group_{n:02d}"
        sessions[name] = ([sid for key in chunk for sid in groups[key]], f"{args.worker_prefix}{n:02d}")
    groups = {name: v[0] for name, v in sessions.items()}
    out_path = Path(args.runs_root) / args.stage / "results.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[run] stage={args.stage} agent={args.agent} images={len(keys)} sessions={len(sessions)} "
          f"queries={len(ids)}")

    stats, t0 = collections.Counter(), time.time()
    with ThreadPoolExecutor(args.workers) as pool, out_path.open("a", encoding="utf-8") as out:
        futures = [pool.submit(run_image, args, queries, name, ids_, hints,
                               {**extra, "WORKER": worker}, runner)
                   for name, (ids_, worker) in sessions.items()]
        for n, fut in enumerate(futures, 1):
            key, final, attempts = fut.result()
            with LOCK:
                for sid in groups[key]:
                    rec = {**final[sid], "image_key": key, "stage": args.stage}
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    stats[rec["status"]] += 1
                out.flush()
                os.fsync(out.fileno())
                if n % 10 == 0 or n == len(futures):
                    rate = n / max(1e-9, time.time() - t0) * 3600
                    print(f"[run] {n}/{len(futures)} sessions  {dict(stats)}  {rate:.0f} sessions/h", flush=True)
    print(f"[run] results -> {out_path}")


if __name__ == "__main__":
    main()
