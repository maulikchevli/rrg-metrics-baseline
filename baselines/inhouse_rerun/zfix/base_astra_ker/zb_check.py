"""Checks for the zfix Astra / Ker-VLJEPA-3B in-house arms (component base_astra_ker; jobs: zfix/arms/zfix_base_astra_ker.py).

Stdlib only: the launcher's python3 runs the done / progress / merge checks; both runners import this module for their
guards (stale out dir, failure record, run config). Volumes are always picked from the cohort manifest + orientation
table (inhouse_rerun/pick.py), never named on a command line (accnrs may start with '-').

    python3 zb_check.py pick smoke|dryrun                   picked VolumeNames, one per line (smoke = pick.smoke_volumes(),
                                                            dryrun = pick.smoke_volumes(extra=True): one volume per
                                                            (header code, flip_z) combination)
    python3 zb_check.py progress --arm A OUT [--shard i/n]  "<done>/<total>" (rows in OUT/parts/*.csv; empty rows count)
    python3 zb_check.py done --arm A OUT --shard i/n        exit 0 iff every volume of the shard has a row or is a recorded
                                                            failure (parts/<i>of<n>.failed.tsv: failed in 2 completed runs,
                                                            <= max(1, 1%) of the shard or ZFIX_BASE_ALLOW_MISSING;
                                                            shard_failures.py) AND no written row in OUT lacks the zfix
                                                            provenance or carries another flip_z than the current table
                                                            AND no row of this shard lacks its raw.jsonl record (an
                                                            interrupted write: the shard's runner regenerates it)
    python3 zb_check.py dryrun-ok --arm A RECORD            the CPU orientation dry run (runner --orient-check) passed for
                                                            the current table (sha256) and the current dryrun pick
    python3 zb_check.py smoke-check --arm A OUT --orient RECORD [--quiet]
                                                            the 3 smoke volumes have a non-empty report, the recorded
                                                            flip_z equals the table, the recipe fields are the stored ones,
                                                            and the recorded model-input sha equals the zfix-route sha of
                                                            the dry run (= the GPU run fed the corrected tensor); peak VRAM
                                                            vs the budget; flip_z=0 report vs the stored row (info)
    python3 zb_check.py complete --arm A OUT                coverage + provenance gate of the merge (>= 99.5% of the 2,953,
                                                            i.e. <= max(1, 0.5%) missing; ZFIX_BASE_ALLOW_MISSING=<n>
                                                            overrides) -> OUT/merge_check.json, OUT/missing.tsv
    python3 zb_check.py merged --arm A OUT [--quiet]        exit 0 iff the gate passes and reports.csv + rate_arm.csv hold
                                                            every written volume, newer than every part
Env: INHOUSE_ZFIX_TABLE (orientation table; same default as inhouse_rerun/orient.py), ZFIX_BASE_MANIFEST (cohort
manifest; tests only), ZFIX_BASE_ALLOW_MISSING (explicit count of missing volumes a shard / the merge accepts).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import zlib
from pathlib import Path

sys.dont_write_bytecode = True                       # never drop __pycache__ into the shared tree
HERE = Path(__file__).resolve().parent                  # inhouse_rerun/zfix/base_astra_ker
EB = HERE.parents[2]                                    # external_baselines
REPO = EB.parent
if str(EB) not in sys.path:
    sys.path.insert(0, str(EB))
from common import cohort, ctrate  # noqa: E402
from inhouse_rerun import pick as P  # noqa: E402
from inhouse_rerun import shard_failures as SF  # noqa: E402

COHORT = "inhouse"
N_COHORT = 2953
RUNS = REPO / "runs/external_baselines"
TABLE = Path(os.environ.get("INHOUSE_ZFIX_TABLE", REPO / "runs/external_baselines/inhouse_rerun/orientation/zfix.tsv"))
ALLOW_ENV = "ZFIX_BASE_ALLOW_MISSING"
ROUTE = "zfix"                     # raw.jsonl / run_config marker of these runners
ORPHAN = "no raw.jsonl record"     # a CSV row whose raw record is missing (killed between ReportWriter's two flushes)
csv.field_size_limit(10 ** 9)

if os.environ.get("ZFIX_BASE_MANIFEST"):            # tests: synthetic in-house-like cohort
    cohort.MANIFESTS[COHORT] = Path(os.environ["ZFIX_BASE_MANIFEST"])
    cohort._CACHE.pop(COHORT, None)

KER_GEN = {"max_new_tokens": 384, "temperature": 0.6, "top_p": 0.9, "repetition_penalty": 1.1, "no_repeat_ngram_size": 4}
ARMS = {
    # stored recipe: astra/infer.py defaults as run by run_inhouse_baselines.sh (astra/run.sh infer <gpu> --cohort inhouse
    # --shard i/8): official load_ct, greedy, min/max new tokens 2/600, bf16 (logs/inhouse/astra/shard*.log)
    "astra": dict(stem="astra_zfix", stored="astra", gpu_gb=22.0, arm_field="astra",
                  recipe={"max_new_tokens": 600, "min_new_tokens": 2, "dtype": "bfloat16", "source": "ctrate",
                          "cohort": "inhouse"}),
    # stored recipe: rerun_fix/run_all.sh jmri (ARMS=jepa_inhouse): KER_SIZE=224 infer_inhouse.py = infer.py defaults (seed base
    # 20261010 + crc32(VolumeName), sampling T 0.6 / top-p 0.9 / rep 1.1 / no-repeat 4 / 384 tokens, TF32 encoder)
    "ker": dict(stem="ker_vljepa_3b_zfix", stored="ker_vljepa_3b_size224", gpu_gb=12.0, arm_field="ker_vljepa_3b_size224",
                recipe={"seed_base": 20261010, "ker_size": 224, "decoding": KER_GEN}),
}


# ------------------------------------------------------------------------------------------------------------ basics
def accnr_of(v: str) -> str:
    name = Path(str(v)).name
    return name[:-7] if name.endswith(".nii.gz") else name[:-4] if name.endswith(".nii") else name


def table() -> dict:
    """accnr -> flip_z (0/1) from the orientation table (raises when it is missing: no silent header fallback)."""
    if not TABLE.is_file():
        raise SystemExit(f"[zb_check] orientation table missing: {TABLE}")
    with open(TABLE, newline="", encoding="utf-8") as f:
        return {r["accnr"]: int(r["flip_z"].strip() == "1") for r in csv.DictReader(f, delimiter="\t")}


def sha256_file(p, n=None):
    try:
        h = hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except OSError:
        return None
    return h[:n] if n else h


def manifest_volumes():
    return list(cohort._load(COHORT))


def shard_volumes(shard=None):
    return cohort.volumes(COHORT, argparse.Namespace(volumes=None, limit=None, shard=shard))


def pick(kind):
    """smoke: pick.smoke_volumes() (flip_z=1 L,P,I with a '-' name, flip_z=0 L,P,S, one odd header code);
    dryrun: pick.smoke_volumes(extra=True) (+ one volume per further (header code, flip_z) combination)."""
    if kind not in ("smoke", "dryrun"):
        raise SystemExit(f"[zb_check] unknown pick {kind!r}")
    table()                                    # loud if missing
    sel = P.smoke_volumes(TABLE, extra=kind == "dryrun", manifest=cohort.MANIFESTS[COHORT])
    if len(sel) < 2:
        raise SystemExit(f"[zb_check] cannot pick volumes for {kind} from {TABLE}")
    return sel


def expected_seed(arm, v):
    return (ARMS[arm]["recipe"]["seed_base"] + zlib.crc32(v.encode())) % (2 ** 31)     # ker_vljepa_3b/infer.py:138


def raw_records(out):
    """VolumeName -> raw.jsonl record of the part that holds its row (same precedence as ctrate._read_parts: the first
    sorted part with a row wins; a truncated last line of a killed job is skipped)."""
    recs = {}
    parts = Path(out) / "parts"
    for p in sorted(parts.glob("*.raw.jsonl")) if parts.is_dir() else []:
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                recs.setdefault(r.get("VolumeName"), r)
    return recs


def run_configs(out):
    cfgs = []
    for p in sorted((Path(out) / "parts").glob("*.run_config.jsonl")) if (Path(out) / "parts").is_dir() else []:
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    cfgs.append((p.name, json.loads(line)))
                except ValueError:
                    continue
    return cfgs


def row_problems(arm, v, rec, flips):
    """Provenance problems of one written row (empty list = the row was made by this zfix runner with the stored
    recipe and the current orientation decision)."""
    if rec is None:
        return [ORPHAN]
    errs = []
    if rec.get("route") != ROUTE:
        errs.append(f"route={rec.get('route')!r} (not written by the zfix runner)")
    cur = flips.get(accnr_of(v))
    if cur is None:
        errs.append("volume not in the orientation table")
    elif rec.get("flip_z") is None or int(rec["flip_z"]) != cur:
        errs.append(f"recorded flip_z={rec.get('flip_z')} != table {cur}")
    if not rec.get("input_sha16"):
        errs.append("no model-input signature (input_sha16)")
    if rec.get("arm") != ARMS[arm]["arm_field"]:
        errs.append(f"arm={rec.get('arm')!r} != {ARMS[arm]['arm_field']!r}")
    rc = ARMS[arm]["recipe"]
    if arm == "astra":
        if rec.get("source") != rc["source"]:
            errs.append(f"source={rec.get('source')!r}")
        n = rec.get("n_new_tokens")
        if not isinstance(n, int) or n > rc["max_new_tokens"]:
            errs.append(f"n_new_tokens={n!r}")
        for k in ("max_new_tokens", "min_new_tokens", "dtype"):
            if rec.get(k) != rc[k]:
                errs.append(f"{k}={rec.get(k)!r} != {rc[k]!r}")
    else:
        if rec.get("seed") != expected_seed(arm, v):
            errs.append(f"seed={rec.get('seed')!r} != {expected_seed(arm, v)} (20261010 + crc32)")
        if rec.get("decoding") != rc["decoding"]:
            errs.append(f"decoding={rec.get('decoding')!r}")
        if rec.get("ker_size") != rc["ker_size"]:
            errs.append(f"ker_size={rec.get('ker_size')!r}")
    return errs


def stale_rows(arm, out, flips=None):
    """[(volume, [problems])] over every written row of OUT. Non-empty = the out dir holds rows of another orientation
    decision / another runner (e.g. stored rows copied in): never resume or merge it (new stem)."""
    flips = table() if flips is None else flips
    rows, recs = ctrate._read_parts(out), raw_records(out)
    bad = []
    for v in rows:
        p = row_problems(arm, v, recs.get(v), flips)
        if p:
            bad.append((v, p))
    return bad


def split_bad(bad):
    """stale_rows() -> (real, orphans). orphans = VolumeNames whose ONLY problem is a missing raw record: the job was
    killed between ReportWriter's CSV flush and its raw.jsonl write (or mid-write). Their own shard's runner drops those
    rows from its own part and regenerates them (zb_common.repair_own_part); everything else is a stale out dir."""
    real = [(v, p) for v, p in bad if p != [ORPHAN]]
    orphans = [v for v, p in bad if p == [ORPHAN]]
    return real, orphans


def part_rows(csv_path):
    """VolumeNames of the rows of one part CSV (empty if missing)."""
    p = Path(csv_path)
    if not p.is_file():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return [r.get("VolumeName") for r in csv.DictReader(f)]


def shard_done(out, shard):
    vols = shard_volumes(shard)
    have = ctrate.done_volumes(out)
    left = [v for v in vols if v not in have]
    return not left or SF.tolerated(left, SF.read(out, SF.part_tag(shard)), len(vols), SF.env_count(ALLOW_ENV))


def stored_reports(arm):
    """VolumeName -> report of the stored (header-oriented) row, read only (diagnostic: flip_z=0 inputs are identical)."""
    d = RUNS / "inhouse" / ARMS[arm]["stored"]
    p = d / "reports.csv"
    if not p.is_file():
        return {}
    with open(p, newline="", encoding="utf-8") as f:
        return {r["VolumeName"]: r["generated_report"] for r in csv.DictReader(f)}


def stored_identity(arm, rows, recs):
    """Share of flip_z=0 rows whose report equals the stored row (their model input is bit-identical to the stored
    run's; Astra decodes greedily, Ker samples with the same per-volume seed). Information, not a gate."""
    st = stored_reports(arm)
    f0 = [v for v in rows if (recs.get(v) or {}).get("flip_z") == 0 and v in st]
    same = sum(1 for v in f0 if rows[v].strip() == st[v].strip())
    f1 = [v for v in rows if (recs.get(v) or {}).get("flip_z") == 1 and v in st]
    same1 = sum(1 for v in f1 if rows[v].strip() == st[v].strip())
    return {"n_flip0_compared": len(f0), "n_flip0_identical_to_stored": same,
            "n_flip1_compared": len(f1), "n_flip1_identical_to_stored": same1}


# ------------------------------------------------------------------------------------------------------------ commands
def cmd_progress(a):
    vols = shard_volumes(a.shard)
    have = ctrate.done_volumes(a.out)
    print(f"{sum(1 for v in vols if v in have)}/{len(vols)}")
    return 0


def cmd_done(a):
    if not shard_done(a.out, a.shard):
        return 1
    bad, orphans = split_bad(stale_rows(a.arm, a.out))
    if bad:     # not done: the shard job then runs and its runner exits 3 (loud) instead of stale rows passing as done
        print(f"[zb_check] {a.out}: {len(bad)} written rows fail the zfix provenance check (e.g. {bad[:2]})",
              file=sys.stderr)
        return 1
    mine = sorted(set(orphans) & set(shard_volumes(a.shard)))
    if mine:    # interrupted writes of THIS shard: not done; its runner drops and regenerates them (other shards'
        print(f"[zb_check] {a.out}: {len(mine)} rows of shard {a.shard} have no raw.jsonl record (interrupted write; "
              f"the shard re-runs them): {mine[:3]}", file=sys.stderr)      # orphans do not block this shard)
        return 1
    return 0


def cmd_dryrun_ok(a):
    p = Path(a.record)
    try:
        r = json.loads(p.read_text())
    except (OSError, ValueError):
        if not a.quiet:
            print(f"[zb_check] no readable dry-run record {p}", file=sys.stderr)
        return 1
    errs = []
    if not r.get("passed"):
        errs.append(f"dry run did not pass: {r.get('reasons')}")
    if r.get("arm") != a.arm:
        errs.append(f"record is for arm {r.get('arm')!r}")
    if r.get("zfix_sha256") != sha256_file(TABLE):
        errs.append("made with another orientation table")
    if r.get("volumes") != pick("dryrun"):
        errs.append("made for another pick")
    if errs and not a.quiet:
        print("[zb_check] dry run not current: " + "; ".join(errs), file=sys.stderr)
    return 1 if errs else 0


def cmd_smoke_check(a):
    out = Path(a.out)
    errs, warns, info = [], [], {}
    flips = table()
    vols = pick("smoke")
    try:
        orec = json.loads(Path(a.orient).read_text())
    except (OSError, ValueError):
        orec = {}
        errs.append(f"no readable dry-run record {a.orient}")
    if orec and orec.get("zfix_sha256") != sha256_file(TABLE):
        errs.append("the dry-run record was made with another orientation table")
    ovol = {d["volume"]: d for d in orec.get("per_volume", [])}
    rows, recs = ctrate._read_parts(out), raw_records(out)
    budget = ARMS[a.arm]["gpu_gb"]
    stored = stored_reports(a.arm)
    for v in vols:
        r, rep = recs.get(v), (rows.get(v) or "").strip()
        if v not in rows or r is None:
            errs.append(f"{v}: no row / raw record in {out}/parts")
            continue
        errs += [f"{v}: {e}" for e in row_problems(a.arm, v, r, flips)]
        if len(rep.split()) < 5:
            errs.append(f"{v}: empty / very short report ({len(rep.split())} words)")
        o = ovol.get(v)
        if o is None:
            errs.append(f"{v}: not in the dry-run record")
        elif r.get("input_sha16") != o.get("zfix_sha16"):
            errs.append(f"{v}: model input sha {r.get('input_sha16')} != zfix-route sha {o.get('zfix_sha16')} of the CPU "
                        f"dry run (the GPU run did not feed the corrected tensor)")
        pr = r.get("peak_reserved_gib")
        if pr is None:
            warns.append(f"{v}: no peak VRAM recorded")
        elif pr > budget - 1.0:
            warns.append(f"{v}: peak reserved {pr} GiB leaves < 1 GiB of the {budget:g} GiB budget for the CUDA context: "
                         f"raise gpu_gb in zfix/arms/zfix_base_astra_ker.py")
        same = None if v not in stored else rep == stored[v].strip()
        info[v] = {"flip_z": r.get("flip_z"), "axcodes_header": r.get("axcodes_header"),
                   "axcodes_used": r.get("axcodes_used"), "input_sha16": r.get("input_sha16"),
                   "dryrun_relation_to_uncorrected": (o or {}).get("relation"), "peak_reserved_gib": pr,
                   "peak_alloc_gib": r.get("peak_alloc_gib"), "words": len(rep.split()),
                   "identical_to_stored_row": same}
        if not a.quiet:
            print(f"  {v}: flip_z={r.get('flip_z')} header={r.get('axcodes_header')} used={r.get('axcodes_used')} "
                  f"sha={r.get('input_sha16')} (dry run: {(o or {}).get('relation')}) peak_reserved={pr} GiB "
                  f"words={len(rep.split())} identical_to_stored={same} | {rep[:100]!r}")
    rec = {"arm": a.arm, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "volumes": vols, "passed": not errs,
           "errors": errs, "warnings": warns, "per_volume": info, "zfix_sha256": sha256_file(TABLE),
           "gpu_gb_budget": budget}
    if out.is_dir() and not a.quiet:
        (out / "smoke_check.json").write_text(json.dumps(rec, indent=1))
    if not a.quiet:
        for w in warns:
            print("WARNING " + w)
        print(("SMOKE FAILED:\n  " + "\n  ".join(errs)) if errs else f"smoke OK: {len(vols)} volumes ({', '.join(vols)})")
    return 1 if errs else 0


def coverage(arm, out):
    vols = manifest_volumes()
    flips = table()
    rows, recs = ctrate._read_parts(out), raw_records(out)
    present = [v for v in vols if v in rows]
    missing = [v for v in vols if v not in rows]
    allowed = SF.merge_allowed(len(vols), ALLOW_ENV)
    bad = stale_rows(arm, out, flips)
    outside = sorted(set(rows) - set(vols))
    stats = {"arm": ARMS[arm]["stem"], "replaces": ARMS[arm]["stored"], "cohort": COHORT, "n_expected": len(vols),
             "n_present": len(present), "n_missing": len(missing), "n_allowed_missing": allowed, "missing": missing,
             "missing_reasons": SF.reasons(out, missing), "n_empty": sum(1 for v in present if not rows[v].strip()),
             "n_flip_z": sum(1 for v in present if (recs.get(v) or {}).get("flip_z") == 1),
             "n_provenance_problems": len(bad), "provenance_problems": bad[:20],
             "n_rows_outside_cohort": len(outside), "rows_outside_cohort": outside[:20],
             "zfix_table": str(TABLE), "zfix_sha256": sha256_file(TABLE),
             "run_config_zfix_sha256": sorted({c.get("zfix_sha256") for _, c in run_configs(out)} - {None}),
             "stored_identity": stored_identity(arm, rows, recs)}
    if arm == "astra":
        stats["n_hit_max_new_tokens"] = sum(1 for v in present if (recs.get(v) or {}).get("stop") == "max_new_tokens")
    errs = []
    if len(vols) != N_COHORT and not os.environ.get("ZFIX_BASE_MANIFEST"):
        errs.append(f"cohort manifest has {len(vols)} volumes, expected {N_COHORT}")
    if len(missing) > allowed:
        errs.append(f"INCOMPLETE: {len(missing)} of {len(vols)} volumes missing, allowed {allowed} (e.g. {missing[:3]})")
    if bad:
        errs.append(f"{len(bad)} rows fail the zfix provenance check (e.g. {bad[:2]}): this out dir is stale or mixed; "
                    f"move it away and re-run (never reuse a stem)")
    if outside:
        errs.append(f"{len(outside)} rows outside the {len(vols)}-volume cohort (e.g. {outside[:3]})")
    stats["errors"] = errs
    return stats, errs


def cmd_complete(a):
    out = Path(a.out)
    st, errs = coverage(a.arm, out)
    print(f"{out}: {st['n_present']}/{st['n_expected']} written, {st['n_missing']} missing (allowed "
          f"{st['n_allowed_missing']}), {st['n_empty']} empty, flip_z=1 {st['n_flip_z']}, provenance problems "
          f"{st['n_provenance_problems']}, rows outside the cohort {st['n_rows_outside_cohort']} | stored identity "
          f"{st['stored_identity']}")
    for v, why in st["missing_reasons"].items():
        print(f"  missing {v}\t{why}")
    if out.is_dir():
        st["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        (out / "merge_check.json").write_text(json.dumps(st, indent=1))
        SF.write_missing(out, st["missing_reasons"])
    for e in errs:
        print("ERROR: " + e)
    return 1 if errs else 0


def cmd_merged(a):
    out = Path(a.out)
    st, errs = coverage(a.arm, out)
    if errs:
        if not a.quiet:
            for e in errs:
                print(f"[zb_check] {out}: {e}", file=sys.stderr)
        return 1
    if not (out / "merge_check.json").is_file():
        return 1
    newest = max((p.stat().st_mtime for p in (out / "parts").glob("*.csv")), default=0)
    for name in ("reports.csv", "rate_arm.csv"):
        p = out / name
        if not p.is_file() or p.stat().st_mtime < newest:
            return 1
        with open(p, newline="", encoding="utf-8") as f:
            if sum(1 for _ in csv.reader(f)) - 1 != st["n_present"]:
                return 1
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("pick", "progress", "done", "dryrun-ok", "smoke-check", "complete", "merged"))
    ap.add_argument("target", help="smoke|dryrun for pick, the dry-run record for dryrun-ok, else the arm's out dir")
    ap.add_argument("--arm", choices=sorted(ARMS))
    ap.add_argument("--shard", default=None)
    ap.add_argument("--orient", default=None, help="smoke-check: the dry-run record (runner --orient-check)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "pick":
        print("\n".join(pick(a.target)))
        return 0
    if not a.arm:
        ap.error("--arm is required")
    a.out = a.record = a.target
    if a.cmd == "done" and not a.shard:
        ap.error("done needs --shard")
    if a.cmd == "smoke-check" and not a.orient:
        ap.error("smoke-check needs --orient")
    return {"progress": cmd_progress, "done": cmd_done, "dryrun-ok": cmd_dryrun_ok, "smoke-check": cmd_smoke_check,
            "complete": cmd_complete, "merged": cmd_merged}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
