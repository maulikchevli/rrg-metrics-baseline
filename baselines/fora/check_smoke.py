#!/usr/bin/env python3
"""Gate before the full FORA run: every smoke study must have produced a report, with no failure, a CT-RATE-style
Findings section (forced chest opener), the orientation checks from the CADS masks passing (right lobes right of the
left ones, upper lobes above lower ones, liver right of spleen where visible), and no OOM token-cap fallback.

    python check_smoke.py SMOKE_ROOT          (SMOKE_ROOT/{ctrate,inhouse}/parts/*.raw.jsonl)  -> exit 0 = pass
Writes SMOKE_ROOT/verdict.json and prints a short table (time and peak GPU memory per stage).
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
expected = json.loads((root / "expected.json").read_text())
problems, rows = [], []
for cohort, vols in expected.items():
    if cohort == "allow_cap":       # the memory stress study (largest CT-RATE bag) may use the OOM fallback
        continue
    parts = root / cohort / "parts"
    got = {}
    for p in sorted(parts.glob("*.raw.jsonl")) if parts.exists() else []:
        for line in p.read_text().splitlines():
            r = json.loads(line)
            got[r["VolumeName"]] = r
    for p in sorted(parts.glob("*.failed.jsonl")) if parts.exists() else []:
        for line in p.read_text().splitlines():
            r = json.loads(line)
            problems.append(f"{cohort} {r['VolumeName']}: failed at {r['stage']}: {r['error']}")
    for v in vols:
        r = got.get(v)
        if r is None:
            problems.append(f"{cohort} {v}: no report")
            continue
        text = r["report"]
        if not text.startswith("Findings:") or len(text) < 200:
            problems.append(f"{cohort} {v}: report too short or without the Findings opener ({len(text)} chars)")
        if r.get("orientation_ok") is not True:
            problems.append(f"{cohort} {v}: orientation check {r.get('orientation')}")
        if r.get("token_cap") and v not in expected.get("allow_cap", []):
            problems.append(f"{cohort} {v}: needed the OOM token cap {r['token_cap']}")
        rows.append(dict(cohort=cohort, volume=v, series=r.get("n_series"), types=r.get("study_type_ids"),
                         aorta_hu=r.get("aorta_median_hu"), orient=r.get("orientation"), A_s=r.get("seconds_a"),
                         A_gib=r.get("peak_a_gib"), B_s=r.get("seconds_b"), B_gib=r.get("peak_b_gib"),
                         new_tokens=r.get("new_tokens"), visual=f"{r.get('visual_tokens')}/{r.get('total_visual_tokens')}",
                         chars=len(text)))
verdict = dict(passed=not problems, problems=problems, rows=rows)
(root / "verdict.json").write_text(json.dumps(verdict, indent=1) + "\n")
for r in rows:
    print(json.dumps(r))
print("SMOKE PASSED" if not problems else "SMOKE FAILED:\n  " + "\n  ".join(problems))
sys.exit(0 if not problems else 1)
