#!/usr/bin/env python3
"""Progress of the FORA launch from files only (works without seeing the processes):
    python status.py STATE_DIR OUT_CT OUT_IH
"""
import csv
import json
import statistics
import sys
import time
from pathlib import Path

state, out_ct, out_ih = (Path(x) for x in sys.argv[1:4])
now = time.time()
print(f"state: {state}")
for name in ("step", "smoke/verdict.json"):
    p = state / name
    if p.exists():
        if name == "step":
            print("step:", p.read_text().strip(), f"(set {int((now - p.stat().st_mtime) / 60)} min ago)")
        else:
            v = json.loads(p.read_text())
            print("smoke:", "PASSED" if v["passed"] else "FAILED", *(["\n  " + "\n  ".join(v["problems"])] if v["problems"] else []))
            for r in v["rows"]:
                print(f"  {r['cohort']:8s} {r['volume']:28s} series={r['series']} A {r['A_s']}s/{r['A_gib']}G "
                      f"B {r['B_s']}s/{r['B_gib']}G tokens={r['new_tokens']} visual={r['visual']} aorta={r['aorta_hu']}")

totals = {"ctrate": 1564, "inhouse": 2953}
for cohort, out in (("ctrate", out_ct), ("inhouse", out_ih)):
    parts = out / "parts"
    done, raws, failed = set(), [], {}
    for p in sorted(parts.glob("*.csv")) if parts.exists() else []:
        with open(p, newline="") as f:
            done |= {r["VolumeName"] for r in csv.DictReader(f)}
    for p in sorted(parts.glob("*.raw.jsonl")) if parts.exists() else []:
        raws += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    for p in sorted(parts.glob("*.failed.jsonl")) if parts.exists() else []:
        for l in p.read_text().splitlines():
            r = json.loads(l)
            failed.setdefault(r["VolumeName"], r)
    failed = {k: v for k, v in failed.items() if k not in done}
    line = f"{cohort}: {len(done)}/{totals[cohort]} reports"
    if raws:
        per = [r["seconds_a"] + r["seconds_b"] for r in raws if r.get("seconds_a") is not None]
        recent = [r for r in raws if now - time.mktime(time.strptime(r["time"], "%Y-%m-%dT%H:%M:%S")) < 3 * 3600]
        rate = len(recent) / 3.0
        line += (f" | median A+B {statistics.median(per):.0f}s/study (excl. CADS + writer load) | last 3 h: "
                 f"{rate:.1f}/h")
        if rate > 0:
            line += f" -> ~{(totals[cohort] - len(done)) / rate:.0f} h left at that rate"
        caps = sum(1 for r in raws if r.get("token_cap"))
        trunc = sum(1 for r in raws if r.get("truncated"))
        bad = sum(1 for r in raws if r.get("orientation_ok") is False)
        line += f" | OOM-capped {caps}, truncated {trunc}, orientation-check failed {bad}"
        if cohort == "inhouse":
            line += f", contrast token {sum(1 for r in raws if r.get('study_type_ids') == [4])}"
    print(line)
    if failed:
        print(f"  failed (not yet redone): {len(failed)}; last: {list(failed.values())[-1]['error'][:200]}")
logs = sorted((state / "logs").glob("worker_gpu*.log"))
for p in logs:
    tail = p.read_text(errors="replace").strip().splitlines()[-1:] or [""]
    print(f"{p.name}: {int((now - p.stat().st_mtime) / 60)} min since last line | {tail[0][:180]}")
