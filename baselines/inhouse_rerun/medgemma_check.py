"""Checks and volume picking for the MedGemma 1.5 4B in-house arm (arms/medgemma.py, medgemma15_4b/infer_inhouse.py).

Volumes are always picked from the cohort manifest + orientation table, never passed as names on a command line
(accnrs may start with '-' or '_').

    python medgemma_check.py pick smoke|visual          print the picked VolumeNames (inhouse_rerun/pick.py, see pick())
    python medgemma_check.py progress OUT [--shard i/n]  print "<done>/<total>" (rows in OUT/parts/*.csv, empty rows count)
    python medgemma_check.py done OUT [--shard i/n]      exit 0 iff every volume of the shard has a row or is a recorded
                                                         failure (parts/<i>of<n>.failed.tsv: failed in 2 completed runs;
                                                         at most max(1, 1%) of the shard, or MEDGEMMA_ALLOW_MISSING
                                                         if larger; shard_failures.py) AND no written volume in OUT
                                                         carries another flip_z than the current table (a changed
                                                         table must not leave stale outputs looking done)
    python medgemma_check.py smoke-check OUT             exit 0 iff the smoke run is sane (see smoke_check())
    python medgemma_check.py complete OUT                coverage gate before the merge: >= 99.5% of the cohort written
                                                         (missing <= max(1, 0.5%), MEDGEMMA_ALLOW_MISSING=<n> overrides),
                                                         all with the CURRENT zfix decisions; writes OUT/merge_check.json
                                                         and OUT/missing.tsv and prints the missing volumes
    python medgemma_check.py merged OUT                  exit 0 iff the coverage gate passes and reports.csv +
                                                         rate_arm.csv hold every written volume (no padding), newer than
                                                         every part, after a `complete` (merge_check.json)

Env: INHOUSE_ZFIX_TABLE (orientation table, read via orient.py), MEDGEMMA_INHOUSE_MANIFEST (cohort manifest; tests only),
MEDGEMMA_ALLOW_MISSING (explicit count of missing volumes the merge accepts).
Needs numpy (orient.py) - run it with the arm's venv python.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

EB = Path(__file__).resolve().parents[1]
if str(EB) not in sys.path:
    sys.path.insert(0, str(EB))
from common import cohort, ctrate  # noqa: E402
from inhouse_rerun import orient  # noqa: E402
from inhouse_rerun import pick as P  # noqa: E402
from inhouse_rerun import shard_failures as SF  # noqa: E402

COHORT = "inhouse"
N_INPUT_TOKENS = 22496          # 85 slices x (256 image tokens + labels) + prompt; constant on CT-RATE (raw.jsonl)
N_SLICES = 85
MAX_NEW_TOKENS = 2000
ALLOW_ENV = "MEDGEMMA_ALLOW_MISSING"
csv.field_size_limit(10 ** 9)

if os.environ.get("MEDGEMMA_INHOUSE_MANIFEST"):
    cohort.MANIFESTS[COHORT] = Path(os.environ["MEDGEMMA_INHOUSE_MANIFEST"])
    cohort._CACHE.pop(COHORT, None)


def manifest_volumes():
    return list(cohort._load(COHORT))


def shard_volumes(shard=None):
    return cohort.volumes(COHORT, argparse.Namespace(volumes=None, limit=None, shard=shard))


def pick(kind):
    """smoke: pick.smoke_volumes(), the cases every arm's smoke covers: flip_z=1 with an L,P,I header (a '-' name if
    there is one), flip_z=0 with an L,P,S header, one odd header code (header codes from vista_content_table.tsv next to
    the table; without it the first two by flip_z only).
    visual: pick.smoke_volumes(extra=True) (+ one volume per further (header code, flip_z) combination), topped up to
    at least 3 with the next flip_z=1 (then flip_z=0) volumes in manifest order."""
    t = orient._table()             # raises (loud) if the orientation table is missing
    sel = P.smoke_volumes(orient.TABLE, extra=kind == "visual", manifest=cohort.MANIFESTS[COHORT])
    if kind == "visual" and len(sel) < 3:
        rest = [v for v in manifest_volumes() if orient.accnr_of(v) in t and v not in sel]
        sel += sorted(rest, key=lambda v: not t[orient.accnr_of(v)])[: 3 - len(sel)]
    if kind not in ("smoke", "visual") or len(sel) < 2:
        raise SystemExit(f"[medgemma_check] cannot pick volumes for {kind} from {orient.TABLE}")
    return sel


def raw_records(out):
    """VolumeName -> last raw.jsonl record over all parts (a truncated last line of a killed job is skipped)."""
    recs = {}
    for p in sorted((Path(out) / "parts").glob("*.raw.jsonl")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                recs[r["VolumeName"]] = r
    return recs


def stale_flip_records(out):
    """[(volume, recorded flip_z, current flip_z)] for written volumes whose recorded orientation decision differs from
    the current table (or was never recorded). Non-empty = the out dir was made with another zfix table."""
    bad = []
    for v, r in raw_records(out).items():
        cur = int(orient.flip_z(v))
        if r.get("flip_z") is None or int(r["flip_z"]) != cur:
            bad.append((v, r.get("flip_z"), cur))
    return bad


def smoke_check(out):
    errs, vols = [], pick("smoke")
    t = orient._table()
    miss_tab = [v for v in manifest_volumes() if orient.accnr_of(v) not in t]
    if miss_tab:
        errs.append(f"{len(miss_tab)} manifest volumes missing from {orient.TABLE} (e.g. {miss_tab[:2]})")
    stale = stale_flip_records(out)     # the pick follows the table: a changed table must re-run the smoke
    if stale:
        errs.append(f"{len(stale)} smoke volumes were generated with another orientation decision than {orient.TABLE} "
                    f"(e.g. {stale[:3]})")
    rows, recs = ctrate._read_parts(out), raw_records(out)
    for v in vols:
        r, rep = recs.get(v), (rows.get(v) or "").strip()
        if v not in rows or r is None:
            errs.append(f"{v}: no row / raw record in {out}/parts")
            continue
        print(f"  {v}: flip_z={r.get('flip_z')} header={r.get('axcodes_header')} used={r.get('axcodes_used')} "
              f"shape={r.get('nifti_shape')} tokens_in={r.get('n_input_tokens')} new={r.get('n_new_tokens')} "
              f"eos={r.get('stopped_on_eos')} peak_alloc={r.get('peak_vram_gib')} GiB "
              f"peak_reserved={r.get('peak_reserved_gib')} GiB | {rep[:120]!r}")
        if len(rep.split()) < 5:
            errs.append(f"{v}: empty/very short report ({len(rep.split())} words; "
                        f"thinking_unterminated={r.get('thinking_unterminated')})")
        if r.get("flip_z") is None or int(r["flip_z"]) != int(orient.flip_z(v)):
            errs.append(f"{v}: recorded flip_z={r.get('flip_z')} != table {int(orient.flip_z(v))}")
        if r.get("hu_ok") is not True:
            errs.append(f"{v}: hu_ok={r.get('hu_ok')} (volume does not look like HU)")
        if r.get("n_input_tokens") != N_INPUT_TOKENS:
            errs.append(f"{v}: n_input_tokens={r.get('n_input_tokens')} != {N_INPUT_TOKENS} (CT-RATE prompt length)")
        if len(r.get("slices_k") or []) != N_SLICES:
            errs.append(f"{v}: {len(r.get('slices_k') or [])} slices != {N_SLICES}")
        pr = r.get("peak_reserved_gib")
        if pr is not None and pr > 19.5:
            print(f"  WARNING {v}: peak reserved {pr} GiB is close to the 22 GB per-process budget (arms/medgemma.py)")
    if errs:
        print("SMOKE FAILED:\n  " + "\n  ".join(errs))
        return 1
    print(f"smoke OK: {len(vols)} volumes ({', '.join(vols)})")
    return 0


def coverage(out):
    """(stats, errors) of OUT against the cohort; no errors = mergeable. Missing volumes are tolerated up to
    max(1, 0.5% of the cohort) or MEDGEMMA_ALLOW_MISSING; rows without a raw record or with a stale flip_z never are."""
    vols = manifest_volumes()
    rows, recs = ctrate._read_parts(out), raw_records(out)
    present = [v for v in vols if v in rows]
    missing = [v for v in vols if v not in rows]
    allowed = SF.merge_allowed(len(vols), ALLOW_ENV)
    stale = stale_flip_records(out)
    no_rec = [v for v in present if v not in recs]
    loops = sum(1 for v in present if (recs.get(v) or {}).get("n_new_tokens", 0) >= MAX_NEW_TOKENS)
    stats = {"arm": "medgemma15_4b", "cohort": COHORT, "n_expected": len(vols), "n_present": len(present),
             "n_missing": len(missing), "n_allowed_missing": allowed, "missing": missing,
             "missing_reasons": SF.reasons(out, missing),
             "n_empty": sum(1 for v in present if not rows[v].strip()),
             "n_hit_max_new_tokens": loops, "share_hit_max_new_tokens": round(loops / max(1, len(present)), 4),
             "n_hu_ok_false": sum(1 for v in present if (recs.get(v) or {}).get("hu_ok") is False),
             "n_flip_z": sum(1 for v in present if (recs.get(v) or {}).get("flip_z") == 1),
             "n_rows_outside_cohort": len(set(rows) - set(vols)),
             "zfix_table": str(orient.TABLE)}
    errs = []
    if len(missing) > allowed:
        errs.append(f"INCOMPLETE: {len(missing)} of {len(vols)} volumes missing, allowed {allowed}"
                    f"{' by ' + ALLOW_ENV if SF.env_count(ALLOW_ENV) is not None else ' (>= 99.5% present)'} "
                    f"(e.g. {missing[:3]})")
    if no_rec:
        errs.append(f"{len(no_rec)} rows without a raw.jsonl record (e.g. {no_rec[:3]})")
    if stale:
        errs.append(f"{len(stale)} volumes were generated with another orientation decision than {orient.TABLE} "
                    f"(e.g. {stale[:3]}): this out dir is stale; move it away and re-run (never reuse a stem)")
    stats["errors"] = errs
    return stats, errs


def complete(out):
    """Coverage gate of the merge job: prints the stats and every missing volume, writes OUT/merge_check.json and
    OUT/missing.tsv (the merge does not pad: reports.csv / rate_arm.csv get the written volumes only)."""
    out = Path(out)
    st, errs = coverage(out)
    print(f"{out}: {st['n_present']}/{st['n_expected']} written, {st['n_missing']} missing (allowed "
          f"{st['n_allowed_missing']}), {st['n_empty']} empty, {st['n_hit_max_new_tokens']} hit max_new_tokens="
          f"{MAX_NEW_TOKENS} ({100 * st['share_hit_max_new_tokens']:.1f}%), hu_ok=False {st['n_hu_ok_false']}, "
          f"flip_z=1 {st['n_flip_z']}, rows outside the cohort {st['n_rows_outside_cohort']}")
    for v, why in st["missing_reasons"].items():
        print(f"  missing {v}\t{why}")
    if out.is_dir():
        st["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        (out / "merge_check.json").write_text(json.dumps(st, indent=1))
        SF.write_missing(out, st["missing_reasons"])
    for e in errs:
        print("ERROR: " + e)
    return 1 if errs else 0


def merged(out):
    out = Path(out)
    st, errs = coverage(out)
    if errs:
        for e in errs:
            print(f"[medgemma_check] {out}: {e} (merged outputs are stale or incomplete)", file=sys.stderr)
        return 1
    if not (out / "merge_check.json").is_file():
        return 1
    parts = list((out / "parts").glob("*.csv"))
    newest = max((p.stat().st_mtime for p in parts), default=0)
    for name in ("reports.csv", "rate_arm.csv"):
        p = out / name
        if not p.is_file() or p.stat().st_mtime < newest:
            return 1
        with open(p, newline="", encoding="utf-8") as f:
            if sum(1 for _ in csv.reader(f)) - 1 != st["n_present"]:
                return 1
    return 0


def shard_done(out, shard):
    """Every shard volume has a row or is a recorded failure (within the shard tolerance, raised to
    MEDGEMMA_ALLOW_MISSING if that is larger; recorded failures only, so a stopped shard never passes)."""
    vols = shard_volumes(shard)
    have = ctrate.done_volumes(out)
    left = [v for v in vols if v not in have]
    return not left or SF.tolerated(left, SF.read(out, SF.part_tag(shard)), len(vols), SF.env_count(ALLOW_ENV))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("pick", "progress", "done", "smoke-check", "complete", "merged"))
    ap.add_argument("arg", help="smoke|visual for pick, else the arm's out dir")
    ap.add_argument("--shard", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "pick":
        print("\n".join(pick(a.arg)))
        return 0
    if a.cmd in ("progress", "done"):
        vols = shard_volumes(a.shard)
        have = ctrate.done_volumes(a.arg)
        n = sum(1 for v in vols if v in have)
        if a.cmd == "progress":
            print(f"{n}/{len(vols)}")
            return 0
        if not shard_done(a.arg, a.shard):
            return 1
        stale = stale_flip_records(a.arg)
        if stale:   # not done: the shard job then runs and exits 3 (loud) instead of stale rows passing as finished
            print(f"[medgemma_check] {a.arg}: {len(stale)} written volumes carry another flip_z than {orient.TABLE} "
                  f"(e.g. {stale[:3]}): stale out dir", file=sys.stderr)
            return 1
        return 0
    return {"smoke-check": smoke_check, "complete": complete, "merged": merged}[a.cmd](a.arg)


if __name__ == "__main__":
    sys.exit(main())
