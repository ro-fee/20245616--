"""Audit what records claim about viewing each modality against what was actually shown.

Two sources of ground truth:
  KRT runs     answers.jsonl carries modality_roles[m].viewed, written by the runtime
               (attested). Any role text that claims a look while viewed=false is a mismatch.
  OpenCode     an exported session log (session/message/part tables, e.g. KimiK3_标注日志.json).
  logs         Files actually opened by the `read` tool are the only evidence of viewing, so the
               audit counts image reads per modality per session and compares them with the claims
               "已看"/"viewed: true" in that session's records.

Output is counts only; nothing is modified.
"""
import argparse
import collections
import glob
import json
import re
import sys
from pathlib import Path

CLAIM = re.compile(r"已看|看过|已查看|viewed", re.I)
BLOCK = re.compile(r"^\[\S+\] \d{6}_\d{3} status=\S+\n(?:.*\n){2}(\{.*\})\s*$", re.M)
MODS = ("visible", "infrared", "depth")


def audit_runs(paths):
    tot, mism = collections.Counter(), collections.Counter()
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            roles = rec.get("modality_roles") or {}
            for m in MODS:
                r = roles.get(m)
                if not isinstance(r, dict) or not r.get("attested"):
                    continue
                tot[m] += 1
                if r.get("claim_mismatch"):
                    mism[m] += 1
    print("KRT records (attested):")
    for m in MODS:
        print(f"  {m:9s} records {tot[m]:6d}   claimed-but-never-shown {mism[m]:5d}")


def modality_of(path):
    low = path.replace("\\", "/").lower()
    for m in MODS:
        if f"/images/{m}/" in low:
            return m
    return None


def audit_log(log_path):
    d = json.load(open(log_path, encoding="utf-8"))
    sessions = {s["id"]: s["title"] for s in d["session"]}
    reads = collections.defaultdict(collections.Counter)         # session -> modality -> reads
    for p in d["part"]:
        x = p["data"]
        if x.get("type") == "tool" and x.get("tool") == "read":
            inp = x.get("state", {}).get("input", {}) or {}
            m = modality_of(inp.get("filePath") or inp.get("path") or "")
            if m:
                reads[p["session_id"]][m] += 1
    claims = collections.defaultdict(collections.Counter)         # session -> modality -> claimed views
    records = collections.Counter()
    for p in d["part"]:
        x = p["data"]
        if x.get("type") != "text" or "modality_roles" not in x.get("text", ""):
            continue
        # a worker record block: header line, "query:" line, "bbox:" line, then one JSON line
        for m in BLOCK.finditer(x["text"]):
            try:
                mr = json.loads(m.group(1)).get("modality_roles", {})
            except ValueError:
                continue
            records["structured" if isinstance(mr.get("depth"), dict) else "free-text"] += 1
            for mod in MODS:
                v = mr.get(mod)
                said = (v.get("viewed") is True) if isinstance(v, dict) else bool(CLAIM.search(v or ""))
                if said:
                    claims[p["session_id"]][mod] += 1
    tr, tc = collections.Counter(), collections.Counter()
    for sid in sessions:
        for m in MODS:
            tr[m] += reads[sid][m]
            tc[m] += claims[sid][m]
    print(f"OpenCode log {log_path}: {len(sessions)} sessions")
    for m in MODS:
        print(f"  {m:9s} image reads {tr[m]:6d}   record claims of having viewed it {tc[m]:6d}")
    print(f"  record blocks parsed: {dict(records)} (a record repeated across sessions counts once per appearance)")
    never = [t for sid, t in sessions.items() if claims[sid]["depth"] and not reads[sid]["depth"]]
    print(f"  sessions whose records claim depth was viewed but that never opened a depth image: {len(never)}")
    return {m: (tr[m], tc[m]) for m in MODS}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=[], help="answers.jsonl files (glob allowed)")
    ap.add_argument("--log", help="OpenCode session export (.json)")
    a = ap.parse_args()
    files = [f for pat in a.runs for f in glob.glob(pat)]
    if files:
        audit_runs(files)
    if a.log:
        audit_log(a.log)
    if not files and not a.log:
        sys.exit("give --runs and/or --log")
