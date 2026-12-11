"""Merge of one zfix imaging arm into the launcher's scoring format (jobs zfix_img.merge_<arm>; registry merge_job).

<derived>/zfix_img/gen/<arm>_noft.jsonl (infer.py records) -> runs/external_baselines/inhouse/<stem>/
  reports.csv       VolumeName,generated_report   (manifest order; what common.cohort.merge writes for the other arms)
  rate_arm.csv      accnr,generated_report        (accnr = volume_name without .nii.gz, generated_report = prediction:
                                                   the rule of image_route/inhouse/to_csv.py, which made the stored rows)
  merge_check.json  coverage + provenance: n_expected 2,953, n_present, n_missing (+ reasons from the token / sidecar
                    failure records), n_empty, batch size, peak memory, flip_z counts, zfix sha256, config / jsonl sha256
  missing.tsv       VolumeName, reason (header only when complete)
  gen_record.json   copy of the generation record (text)
Checks (exit 1 on any): rows only from the 2,953 cohort, no duplicates; every row's tokens were made with the CURRENT
table's flip_z (token provenance) and the generation ran on the current token / sidecar status (fingerprint); at most
max(1, 0.5%) = 14 cohort volumes missing (ZIMG_ALLOW_MISSING=<n> overrides); the config the jsonl came from is the twin
prep.py wrote. No padding: the scoring stage pads missing volumes as empty reports (scoring/tools.py).

    <.venv python> merge.py --work W --derived D --arm A [--out DIR]          merge
    python3 merge.py --check --work W --arm A [--out DIR]                       done check (stdlib): merge_check ok and
                                                                                rate_arm.csv / reports.csv unchanged
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zimg as Z  # noqa: E402

csv.field_size_limit(10 ** 9)


def check(work, arm, out):
    j = Z.read_json(Path(out) / "merge_check.json")
    if not j or not j.get("ok"):
        return False
    try:
        g = Z.read_json(Z.gen_rec(work, arm))
        return (g is not None and g.get("jsonl_sha256") == j["jsonl_sha256"]
                and all(Z.sha256(Path(out) / f) == j["files"][f] for f in ("reports.csv", "rate_arm.csv")))
    except (OSError, KeyError):
        return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--derived")
    ap.add_argument("--arm", required=True, choices=list(Z.ARMS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--zfix", default=os.environ.get("INHOUSE_ZFIX_TABLE"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out or Z.out_dir(a.arm))
    if a.check:
        return 0 if check(a.work, a.arm, out) else 1
    table, zsha = Z.zfix_table(a.zfix), Z.sha256(a.zfix)
    coh = Z.cohort(a.work)
    vols = [c[0] for c in coh]
    g = Z.read_json(Z.gen_rec(a.work, a.arm))
    reasons = []
    if not g or not g.get("ok"):
        raise SystemExit(f"generation record {Z.gen_rec(a.work, a.arm)} missing or not ok")
    jl = Z.jsonl_path(a.derived, a.arm)
    if Z.sha256(jl) != g["jsonl_sha256"]:
        reasons.append(f"{jl} changed after generation")
    if Z.sha256(Z.config_path(a.work, a.arm)) != g["config_sha256"]:
        reasons.append("config twin changed after generation")
    if Z.status_fingerprint(Z.gen_inputs(a.work, a.arm)) != g["inputs_fingerprint"]:
        reasons.append("tokens / sidecars changed after generation (re-run zfix_img.gen_" + a.arm + ")")
    recs = [json.loads(x) for x in open(jl, encoding="utf-8") if x.strip()]
    pred = {}
    dup = 0
    for r in recs:
        v = r["volume_name"]
        dup += v in pred
        pred[v] = r["prediction"]
    vset = set(vols)
    foreign = sorted(set(pred) - vset)
    if dup:
        reasons.append(f"{dup} duplicate volume rows")
    if foreign:
        reasons.append(f"{len(foreign)} rows outside the 2,953 cohort, e.g. {foreign[:3]}")
    sys.path.insert(0, str(HERE))
    from extract_tokens import latest_prov
    prov = latest_prov(Z.tok_rec_dir(a.work))
    stale = [v for v in pred if v in vset and (prov.get(Z.accnr_of(v), {}).get("flip_z") != str(table[Z.accnr_of(v)])
                                                or prov.get(Z.accnr_of(v), {}).get("zfix_sha256") != zsha)]
    if stale:
        reasons.append(f"{len(stale)} rows whose tokens were not made with the current table, e.g. {stale[:3]}")
    missing = [v for v in vols if v not in pred]
    tf, sv = Z.read_failed(Z.tok_rec_dir(a.work)), Z.ARMS[a.arm]["sidecar"]
    sf = Z.read_failed(Z.sc_rec_dir(a.work, sv)) if sv else {}
    why = {}
    for v in missing:
        x = Z.accnr_of(v)
        why[v] = (f"token: {tf[x][1]} [{tf[x][0]} failed runs]" if x in tf else
                  f"sidecar {sv}: {sf[x][1]} [{sf[x][0]} failed runs]" if x in sf else "no row (not recorded as failed)")
    allowed = Z.merge_allowed(len(vols))
    if len(missing) > allowed:
        reasons.append(f"{len(missing)} cohort volumes missing (> {allowed} allowed; {Z.ALLOW_ENV}=<n> overrides)")
    out.mkdir(parents=True, exist_ok=True)
    present = [v for v in vols if v in pred]
    files = {}
    for name, head, key in (("reports.csv", "VolumeName", lambda v: v),
                            ("rate_arm.csv", "accnr", lambda v: v.replace(".nii.gz", ""))):    # to_csv.py rule
        if reasons:                          # never leave a scoring input behind for a failed merge
            (out / name).unlink(missing_ok=True)
            continue
        p = out / name
        tmp = p.with_name(f".{name}.tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([head, "generated_report"])
            w.writerows([key(v), pred[v]] for v in present)
        os.replace(tmp, p)
        files[name] = Z.sha256(p)
    Z.write_tsv(out / "missing.tsv", ["VolumeName", "reason"], [[v, why[v]] for v in missing])
    Z.write_json(out / "gen_record.json", g)
    flips = {}
    for v in present:
        k = str(table[Z.accnr_of(v)])
        flips[k] = flips.get(k, 0) + 1
    mc = {"ok": not reasons, "reasons": reasons, "stem": Z.ARMS[a.arm]["stem"], "replaces": Z.ARMS[a.arm]["replaces"],
          "n_expected": len(vols), "n_present": len(present), "n_missing": len(missing), "missing": why,
          "allowed_missing": allowed, "n_empty": sum(1 for v in present if not (pred[v] or "").strip()),
          "flip_z_counts": flips, "zfix_sha256": zsha, "batch_size": g["batch_size"], "peak_gpu": g.get("peak_gpu"),
          "config": g["config"], "config_sha256": g["config_sha256"], "checkpoint": g["checkpoint"],
          "jsonl": str(jl), "jsonl_sha256": g["jsonl_sha256"], "files": files, "time": time.strftime("%F %T")}
    Z.write_json(out / "merge_check.json", mc)
    print(f"[zfix_img.merge {a.arm}] {'OK' if not reasons else 'FAIL: ' + '; '.join(reasons)}: {len(present)}/{len(vols)} "
          f"rows (flip_z {flips}), {len(missing)} missing, {mc['n_empty']} empty -> {out}", flush=True)
    return 0 if not reasons else 1


if __name__ == "__main__":
    sys.exit(main())
