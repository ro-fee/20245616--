"""Commit one worker record for one sample (the only way an annotator writes results).

The JSONL line in answers.jsonl is the machine copy; the same block is appended to
records.log in human-readable form. Statuses: candidate (first box after viewing the
image), reviewed (confirmed on the rendered box; needs the three self-checks),
pending_review, unresolved, deferred, withheld, withdrawn. Old names are accepted:
committed -> reviewed, suspended/absent_after_force -> unresolved.
Every write is validated, appended, flushed and fsynced; a sample may get several
records (candidate, then reviewed), and the latest one wins.
"""
import argparse
import json
import os
import re
import time
from pathlib import Path
from _shared import BOXED, LEGACY_STATUS, emit, load_queries, normalize, pixel_box, require, source_path
from PIL import Image

STATUS = BOXED + ("unresolved", "deferred", "withheld", "withdrawn")
CHECKS = ("is_described_object", "tight_edges", "no_better_sibling")
MODALITIES = ("visible", "infrared", "depth")
CN = {"visible": "可见光", "infrared": "红外", "depth": "深度"}
LIMITS = {"infrared": "视场存在偏差且细节较模糊；不搬运坐标，不将灰度解释为绝对温度",
          "depth": "编码和距离方向未经确认，零值/黑色无效区不能当作最近；不据其单独推断远近",
          "visible": "目标身份与可见像素边界的主要依据"}
CLAIM = re.compile(r"已看|看过|已查看|viewed|inspected|examined|checked", re.I)


def modality_roles(roles, available, attested):
    """Structured per-modality entry. `viewed` comes from the runtime attestation when there is one
    (KRT passes --attested-viewed); free text claiming a look at a modality that was never shown is
    flagged instead of silently stored. Under another runtime viewed stays null (self-reported only)."""
    out, mismatch = {}, []
    for m in ("depth", "infrared", "visible"):
        text = roles.get(m, f"本条未记录{CN[m]}素材及其判读结论。")
        viewed = None if attested is None else (m in attested)
        out[m] = {"available": m in available, "viewed": viewed, "attested": attested is not None,
                  "role": text, "limitations": LIMITS[m]}
        if viewed is False and CLAIM.search(text):
            mismatch.append(m)
            out[m]["claim_mismatch"] = True
    return out, mismatch


def text_block(worker, sid, status, query, bbox, body):
    head = f"[{worker}] {sid} status={status}\nquery: {query}\nbbox: {json.dumps(bbox) if bbox else 'None'}\n"
    return head + json.dumps(body, ensure_ascii=False) + "\n\n"


def submit(dataset, answers, sample_id, status, box=None, worker="agent_01", facts=(), boundary="",
           evidence_en="", modality=(), checks=(), skills=(), steps=0, evidence="", attested_viewed=None):
    status = LEGACY_STATUS.get(status, status)
    require(status in STATUS, f"status must be one of {STATUS}")
    root, _, queries = load_queries(dataset)
    require(sample_id in queries, "Unknown sample ID")
    path = Path(answers).resolve()
    require(not path.is_relative_to(root), "Answers file must be outside the dataset")
    roles = dict(m.split("=", 1) for m in modality)
    require(set(roles) <= set(MODALITIES), f"--modality keys must be in {MODALITIES}")
    facts = [f for f in (*facts, evidence) if f]
    attested = None if attested_viewed is None else (
        set() if attested_viewed in ("", "none") else set(attested_viewed.split(",")))
    available = {m for m in MODALITIES if queries[sample_id].get(m)}
    mroles, mismatch = modality_roles(roles, available, attested)
    body = {"facts": facts, "boundary": boundary or "No consistent box could be confirmed for this one.",
            "evidence_en": evidence_en or "No reliable bounding box could be fixed from the available views.",
            "modality_roles": mroles}
    record = {"sample_id": sample_id, "worker": worker, "status": status, "query": queries[sample_id]["query"],
              **body, "skills": list(skills), "steps": steps, "time": time.time()}
    bbox = None
    if status in BOXED:
        require(box is not None, f"status={status} needs --box")
        require(facts and boundary and evidence_en, "A boxed record needs --fact, --boundary and --evidence-en")
        with Image.open(source_path(root, queries[sample_id])) as image:
            width, height = image.size
        pixel_box(box, width, height)
        bbox = normalize(box, width, height)
        record.update({"bbox_px": box, "bbox": bbox, "image_size": [width, height], "has_box": True})
        if status == "reviewed":
            parsed = dict(c.split("=", 1) for c in checks)
            require(set(parsed) == set(CHECKS), f"reviewed needs --check covering exactly {CHECKS}")
            require(all(v in ("pass", "fail") for v in parsed.values()), "check values: pass|fail")
            record.update({"self_check": parsed, "self_check_passed": all(v == "pass" for v in parsed.values())})
    else:
        require(box is None or status == "withheld", f"status={status} does not carry a box")
        record["has_box"] = False
    path.parent.mkdir(parents=True, exist_ok=True)
    for target, text in ((path, json.dumps(record, ensure_ascii=False) + "\n"),
                         (path.with_name("records.log"),
                          text_block(worker, sample_id, status, record["query"], bbox, body))):
        with target.open("a", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
    out = {"ok": True, "sample_id": sample_id, "status": status, "worker": worker}
    if mismatch:
        out["warning"] = f"claimed a look at {mismatch} but the runtime never showed it; role text kept, flagged"
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--answers", required=True, help="answers.jsonl in the run directory")
    parser.add_argument("--sample-id", required=True)
    parser.add_argument("--status", default="candidate", choices=STATUS + tuple(LEGACY_STATUS))
    parser.add_argument("--worker", default=os.environ.get("KAGENT_WORKER", "agent_01"))
    parser.add_argument("--box", type=int, nargs=4)
    parser.add_argument("--fact", action="append", default=[], help="one observed fact (repeatable, 中文)")
    parser.add_argument("--boundary", default="", help="how the box edges were decided")
    parser.add_argument("--evidence-en", default="", help="one English sentence of evidence")
    parser.add_argument("--modality", nargs="*", default=[], help="visible=... infrared=... depth=...")
    parser.add_argument("--check", nargs="*", default=[], help="is_described_object=pass ... (reviewed)")
    parser.add_argument("--skills", nargs="*", default=[])
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--evidence", default="", help="short note; stored as an extra fact")
    parser.add_argument("--attested-viewed", default=None,
                        help="set by the runtime only: modalities actually shown to the model (comma list or none)")
    args = parser.parse_args()
    emit(submit(args.dataset, args.answers, args.sample_id, args.status, args.box, args.worker, args.fact,
                args.boundary, args.evidence_en, args.modality, args.check, args.skills, args.steps,
                args.evidence, args.attested_viewed))
