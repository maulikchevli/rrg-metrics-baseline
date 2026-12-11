"""CPU helpers of the zfix_base jobs (CT-CHAT -> ct_chat_zfix, NV-Reason-CT -> nvreason_ct_zfix). Stdlib only: runs with
the launcher's python3 (done / progress checks, merges) and is imported by both runners (the evaluation .venv and the
lexpert .venv). Every path comes in on the command line or from the constants below (env overrides are for tests).

    tools.py manifest       --zfix T --out CSV [--shard i/n | --volumes=a,b]   accnr,PatientID,npz_path of the 2,953 cohort
                                                                               (cohort manifest order, round-robin shards)
    tools.py smoke-volumes  --zfix T                                           pick.smoke_volumes() as accnrs (comma list)
    tools.py progress|done  --arm ctchat-encode|ctchat-gen|nvreason --out O --zfix T --shard i/n [--emb E]
                            prints "<done>/<total>" | exit 0 iff every shard volume has its output (made under the current
                            zfix decision) or is a tolerated recorded failure (inhouse_rerun/shard_failures.py rules)
    tools.py merge          --arm ctchat|nvreason --out O --zfix T     coverage + zfix + recipe checks -> reports.csv,
                                                                       rate_arm.csv, merge_check.json, missing.tsv
    tools.py merged         --arm ctchat|nvreason --out O --zfix T [--quiet]   the merge job's done check
    tools.py nv-extract     --raw JSONL --out CSV [--volumes=a,b]      NV-Reason-CT Findings+Impression extraction
                                                                       (= rerun_fix/run_all.sh merge_nv, the paper's CT-RATE row)
    tools.py smoke-check    --arm ctchat|nvreason --dir S --zfix T --volumes=a,b    gate of the smoke jobs (writes smoke.ok)

Layout of an arm's text out dir O = runs/external_baselines/inhouse/<stem>:
  CT-CHAT   manifests/<i>of<n>.csv, parts/<i>of<n>.csv (accnr,generated_report: run_ct_chat_inhouse.py generate output),
            parts/encode_<i>of<n>.jsonl (one provenance record per embedding written: accnr, zfix_flip_z, axcodes),
            parts/{encode_,}<i>of<n>.failed.tsv (failure records), parts/*.runs.jsonl (run records: recipe, code sha256,
            package versions, GPU peak). Embeddings (image-derived) live in <derived>/zfix_base_ctchat_nvreason/ct_chat_zfix/embeddings.
  NV        raw/shards/nvreasonct_shard<i>_of<n>.jsonl (scripts.nvreasonct_report_gen output, plus marker lines
            {"zfix_failed": ...} for recorded failures, which its resume logic skips), raw/shards/zfix_prov_shard<i>_of<n>.jsonl
            (provenance per scan), raw/nvreasonct_reports.jsonl (scripts.nvreasonct_report_merge), raw/hydra/<tag>/,
            parts/<i>of<n>.failed.tsv, parts/*.runs.jsonl.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent                 # inhouse_rerun/zfix/base_ctchat_nvreason
EB = HERE.parents[2]                                   # external_baselines
REPO = EB.parent
if str(EB) not in sys.path:
    sys.path.insert(0, str(EB))
from inhouse_rerun import shard_failures as SF  # noqa: E402

csv.field_size_limit(10 ** 9)
COHORT_MANIFEST = Path(os.environ.get(
    "ZFIX_BASE_COHORT_MANIFEST",
    "/workspace/code/text_route/report_writer/data/cohorts/inhouse_seg_manifest.csv"))
VOLUME_MANIFEST = Path(os.environ.get(
    "ZFIX_BASE_VOLUME_MANIFEST",
    "/workspace/code/evaluation/results/experiment_inhouse/volume_manifest.csv"))
N_COHORT = int(os.environ.get("ZFIX_BASE_N_COHORT", 2953))
ALLOW_ENV = "ZFIX_BASE_ALLOW_MISSING"          # explicit count of missing volumes a shard / merge tolerates
STEMS = {"ctchat": "ct_chat_zfix", "nvreason": "nvreason_ct_zfix"}

# stored recipes (the merge refuses parts whose run records say otherwise)
CTCHAT_RECIPE = {"batch_size": 4, "max_new_tokens": 512, "temperature": 0.0,
                 "model_path": "/workspace/data",
                 "model_base": "/workspace/data"}
CTCHAT_ENCODER = "/workspace/data"
NV_RECIPE = {"prompt": "write a structured chest CT report", "max_new_tokens": 2048, "enable_thinking": True,
             "report_batch": 4, "model.name": "nvreasonct", "model.hf_repo": "nvidia/NV-Reason-CT",
             "model.feature": "merger", "model.anatomy_region": "chest", "model.use_amp": True, "dataset.name": "inhouse"}


# ====================================================================================================================
# cohort, shards, zfix
# ====================================================================================================================
def accnr_of(v: str) -> str:
    name = Path(str(v)).name
    return name[:-7] if name.endswith(".nii.gz") else name[:-4] if name.endswith(".nii") else name


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_zfix(path) -> dict:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["accnr"]: int(r["flip_z"].strip() == "1") for r in csv.DictReader(f, delimiter="\t")}


def cohort(zfix) -> list:
    """The in-house test cohort as accnrs, cohort-manifest order. Every volume must be in the orientation table (a volume
    outside it would make orient.flip_z raise inside a DataLoader worker); the 48 non-manifest scans of the old 3,001-row
    runs are not in the manifest and therefore never selected."""
    with open(COHORT_MANIFEST, newline="", encoding="utf-8") as f:
        accs = [accnr_of(r["VolumeName"]) for r in csv.DictReader(f)]
    t = read_zfix(zfix)
    miss = [a for a in accs if a not in t]
    if miss:
        raise SystemExit(f"{len(miss)} cohort volumes are not in the orientation table {zfix}: {miss[:5]}")
    if len(set(accs)) != len(accs):
        raise SystemExit(f"{COHORT_MANIFEST}: duplicate volumes")
    if N_COHORT and len(accs) != N_COHORT:
        raise SystemExit(f"{COHORT_MANIFEST}: {len(accs)} volumes, expected {N_COHORT}")
    return accs


def volume_rows() -> dict:
    """accnr -> {PatientID, npz_path} from another account's experiment_inhouse/volume_manifest.csv (3,001 rows; the stored runs' input)."""
    with open(VOLUME_MANIFEST, newline="", encoding="utf-8") as f:
        return {r["accnr"]: r for r in csv.DictReader(f)}


def parse_shard(shard):
    i, n = (int(x) for x in str(shard).split("/"))
    if not (0 <= i < n):
        raise SystemExit(f"bad shard {shard}")
    return i, n


def tag_of(shard) -> str:
    return SF.part_tag(shard)                      # "i/n" -> "iofn"


def shard_vols(zfix, shard=None, volumes=None) -> list:
    if volumes:
        vols = [accnr_of(v.strip()) for v in volumes.split(",") if v.strip()]
        t = read_zfix(zfix)
        bad = [v for v in vols if v not in t]
        if bad:
            raise SystemExit(f"volumes not in the orientation table: {bad}")
        return vols
    allv = cohort(zfix)
    if shard:
        i, n = parse_shard(shard)
        return allv[i::n]
    return allv


# DataLoader / host failures that say nothing about the volume being loaded (a dead worker, shared memory, file handles,
# disk): never recorded as that volume's failure (NV would mark it as permanently skipped); the run fails as infrastructure.
INFRA_ERRORS = re.compile(r"DataLoader worker \(pid|exited unexpectedly|killed by signal|torch_shm_manager|"
                          r"shared memory|Too many open files|No space left on device|Cannot allocate memory|Bus error",
                          re.I)


def infra_error(msg) -> bool:
    return bool(INFRA_ERRORS.search(str(msg)))


def write_csv(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    os.replace(tmp, path)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def read_jsonl(path):
    out = []
    p = Path(path)
    if not p.is_file():
        return out
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue                            # a line cut by a killed job
    return out


def cmd_manifest(a):
    vols = shard_vols(a.zfix, a.shard, a.volumes)
    vm = volume_rows()
    miss = [v for v in vols if v not in vm]
    if miss:
        raise SystemExit(f"{len(miss)} volumes missing from {VOLUME_MANIFEST}: {miss[:5]}")
    rows = [[v, vm[v]["PatientID"], vm[v]["npz_path"]] for v in vols]
    out = Path(a.out)
    if out.is_file():                               # idempotent: never rewrite an identical manifest (mtime stays)
        with open(out, newline="", encoding="utf-8") as f:
            old = [[r["accnr"], r["PatientID"], r["npz_path"]] for r in csv.DictReader(f)]
        if old == rows:
            print(f"manifest {out}: {len(rows)} volumes (unchanged)")
            return 0
    write_csv(out, ["accnr", "PatientID", "npz_path"], rows)
    print(f"manifest {out}: {len(rows)} volumes" + (f" (shard {a.shard})" if a.shard else ""))
    return 0


def cmd_smoke_volumes(a):
    from inhouse_rerun import pick
    print(",".join(accnr_of(v) for v in pick.smoke_volumes(a.zfix, manifest=COHORT_MANIFEST)))
    return 0


# ====================================================================================================================
# CT-CHAT state
# ====================================================================================================================
def ctchat_rows(out, tag=None) -> dict:
    """accnr -> generated_report from parts/<i>of<n>.csv (every shard, or one), first occurrence wins (= run_inhouse_eval.sh's
    drop_duplicates(subset='accnr', keep='first') over the shard CSVs in shard order). Empty reports are kept as ''."""
    parts = Path(out) / "parts"
    files = [parts / f"{tag}.csv"] if tag else sorted(parts.glob("*of*.csv")) if parts.is_dir() else []
    rows = {}
    for p in files:
        if not p.is_file() or p.name.startswith("encode_"):
            continue
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.setdefault(str(r["accnr"]), r.get("generated_report") or "")
    return rows


def ctchat_prov(out) -> dict:
    """accnr -> [recorded zfix_flip_z, ...] from every parts/encode_*.jsonl (one record per embedding written)."""
    prov = {}
    parts = Path(out) / "parts"
    for p in sorted(parts.glob("encode_*.jsonl")) if parts.is_dir() else []:
        if p.name.endswith(".runs.jsonl"):
            continue
        for r in read_jsonl(p):
            prov.setdefault(str(r.get("accnr")), []).append(r.get("zfix_flip_z"))
    return prov


def prov_ok(prov: dict, acc: str, table: dict) -> bool:
    """The volume's input was made under the table's current decision: at least one record, all equal to the table."""
    recs = prov.get(acc) or []
    return bool(recs) and all(r is not None and int(r) == table.get(acc, -1) for r in recs)


# ====================================================================================================================
# NV-Reason-CT state
# ====================================================================================================================
def nv_shard_file(raw, shard):
    i, n = parse_shard(shard)
    return Path(raw) / "shards" / f"nvreasonct_shard{i}_of{n}.jsonl" if n > 1 else Path(raw) / "nvreasonct_reports.jsonl"


def nv_prov_file(raw, shard):
    i, n = parse_shard(shard)
    return Path(raw) / "shards" / f"zfix_prov_shard{i}_of{n}.jsonl" if n > 1 else Path(raw) / "zfix_prov.jsonl"


def nv_records(path):
    """(real records {id: record}, failure markers {id: record}) of one generator JSONL; the last record per id wins (as
    merge_nv's dict assignment does)."""
    real, marks = {}, {}
    for r in read_jsonl(path):
        sid = str(r.get("id"))
        if r.get("zfix_failed") is not None:
            marks[sid] = r
        else:
            real[sid] = r
    for sid in real:
        marks.pop(sid, None)
    return real, marks


def nv_prov(raw) -> dict:
    prov = {}
    raw = Path(raw)
    files = sorted((raw / "shards").glob("zfix_prov_shard*_of*.jsonl")) if (raw / "shards").is_dir() else []
    files += [raw / "zfix_prov.jsonl"] if (raw / "zfix_prov.jsonl").is_file() else []
    for p in files:
        for r in read_jsonl(p):
            prov.setdefault(str(r.get("id")), []).append(r.get("zfix_flip_z"))
    return prov


def report(r):                                   # Findings + Impression, as the paper scores; no thinking, no <answer> block
    # VERBATIM from rerun_fix/run_all.sh merge_nv() (the paper's CT-RATE NV-Reason-CT row, 2026-10-12)
    r = r.split("</think>")[-1]
    r = re.sub(r"<answer>.*?</answer>", " ", r, flags=re.S | re.I); r = re.sub(r"</?answer[^>]*>", " ", r, flags=re.I)  # noqa: E702
    m = re.search(r"FINDINGS?\s*:", r, flags=re.I)
    return re.sub(r"\s+", " ", r[m.start():] if m else r).strip()


def nv_extract(raw_jsonl) -> dict:
    """accnr -> extracted report (Findings + Impression) from a generator / merged JSONL; failure markers are skipped."""
    rows = {}
    for x in read_jsonl(raw_jsonl):
        if x.get("zfix_failed") is not None:
            continue
        rows[accnr_of(str(x["id"]))] = report(x["report"])
    return rows


def cmd_nv_extract(a):
    rows = nv_extract(a.raw)
    order = [accnr_of(v) for v in a.volumes.split(",") if v.strip()] if a.volumes else list(rows)
    write_csv(a.out, ["VolumeName", "generated_report"], [[v + ".nii.gz", rows[v]] for v in order if v in rows])
    print(f"NV-Reason-CT: {sum(v in rows for v in order)}/{len(order)} reports -> {a.out}")
    return 0


# ====================================================================================================================
# progress / done
# ====================================================================================================================
def shard_state(arm, out, zfix, shard, emb=None):
    """-> (vols, done set, left list, failure records, problems). A volume is done when its output exists AND was made
    under the table's current zfix decision; problems = outputs made under another decision (stale)."""
    vols = shard_vols(zfix, shard)
    table = read_zfix(zfix)
    tag = tag_of(shard)
    problems = []
    if arm == "ctchat-encode":
        emb = Path(emb)
        if not emb.is_dir():
            raise PermissionError(f"embedding dir {emb} not readable")
        have = {p.name[:-4] for p in emb.glob("*.npz") if not p.name.endswith(".tmp.npz")}
        prov = ctchat_prov(out)
        done = {v for v in vols if v in have and prov_ok(prov, v, table)}
        problems = [v for v in vols if v in have and prov.get(v) and not prov_ok(prov, v, table)]
        recs = SF.read(out, f"encode_{tag}")
    elif arm == "ctchat-gen":
        rows = ctchat_rows(out, tag)
        prov = ctchat_prov(out)
        done = {v for v in vols if (rows.get(v) or "").strip() and prov_ok(prov, v, table)}
        problems = [v for v in vols if (rows.get(v) or "").strip() and not prov_ok(prov, v, table)]
        recs = SF.read(out, tag)
    elif arm == "nvreason":
        raw = Path(out) / "raw"
        real, _ = nv_records(nv_shard_file(raw, shard))
        prov = nv_prov(raw)
        done = {v for v in vols if v in real and prov_ok(prov, v, table)}
        problems = [v for v in vols if v in real and not prov_ok(prov, v, table)]
        recs = SF.read(out, tag)
    else:
        raise SystemExit(f"unknown arm {arm}")
    left = [v for v in vols if v not in done]
    return vols, done, left, recs, problems


def cmd_progress(a, strict):
    try:
        vols, done, left, recs, problems = shard_state(a.arm, a.out, a.zfix, a.shard, a.emb)
    except (PermissionError, OSError) as e:        # derived tree unreadable (the development sandbox): quiet "not done"
        if not (strict and a.quiet):
            print(f"?/{len(shard_vols(a.zfix, a.shard))}")
            print(f"({e})", file=sys.stderr)
        return 1
    allow = SF.env_count(ALLOW_ENV)
    ok = not problems and (not left or SF.tolerated(left, recs, len(vols), allow))
    if not (strict and a.quiet):
        print(f"{len(done)}/{len(vols)}")
        if strict and problems:
            print(f"ERROR: {len(problems)} outputs were made under another zfix decision than {a.zfix}: {problems[:3]} "
                  f"(move the out dir away or use a new stem)", file=sys.stderr)
        if strict and left:
            print(f"missing {len(left)} ({'tolerated' if ok else 'not tolerated'}: recorded failures after "
                  f"{SF.FAIL_ATTEMPTS} runs, at most {SF.shard_tolerance(len(vols))}"
                  + (f", or {ALLOW_ENV}={allow}" if allow is not None else "") + "): "
                  + ", ".join(f"{v} ({recs[v][1][:60]}, {recs[v][0]} runs)" if v in recs else v for v in left[:5]),
                  file=sys.stderr)
    return 0 if (ok or not strict) else 1


# ====================================================================================================================
# merge
# ====================================================================================================================
def run_records(out):
    recs = {}
    parts = Path(out) / "parts"
    for p in sorted(parts.glob("*.runs.jsonl")) if parts.is_dir() else []:
        recs[p.name[: -len(".runs.jsonl")]] = read_jsonl(p)
    return recs


def recipe_errors(arm, out):
    """Every run record of a generation part must carry the stored recipe (CT-CHAT) / the paper's CT-RATE recipe (NV)."""
    errs = []
    rr = run_records(out)
    gen = {t: r for t, r in rr.items() if not t.startswith("encode_") and t != "smoke"}
    if not gen:
        return [f"no generation run records (parts/*.runs.jsonl) in {out}"]
    want = CTCHAT_RECIPE if arm == "ctchat" else NV_RECIPE
    for tag, recs in gen.items():
        for r in recs:
            got = r.get("recipe") or {}
            if not got:
                continue                            # a run that died before reading its config (the next one records)
            bad = {k: (got.get(k), v) for k, v in want.items() if got.get(k) != v}
            if bad:
                errs.append(f"part {tag}: recipe differs {bad}")
                break
        if not any(r.get("recipe") for r in recs):
            errs.append(f"part {tag}: no run record with a recipe")
    if arm == "ctchat":
        enc = [r for t, recs in rr.items() if t.startswith("encode_") for r in recs if r.get("recipe")]
        for r in enc:
            if r["recipe"].get("encoder_ckpt") != CTCHAT_ENCODER:
                errs.append(f"encode run with encoder {r['recipe'].get('encoder_ckpt')} != {CTCHAT_ENCODER}")
                break
    return errs


def collect(arm, out, zfix):
    """-> (stats dict, rows {accnr: report}) of an arm's out dir over the whole cohort."""
    out = Path(out)
    vols = cohort(zfix)
    want = set(vols)
    table = read_zfix(zfix)
    errs, warns = [], []
    if arm == "ctchat":
        raw_rows = ctchat_rows(out)
        prov = ctchat_prov(out)
        empty = sorted(v for v, t in raw_rows.items() if not t.strip())
        rows = {v: t for v, t in raw_rows.items() if t.strip()}
    else:
        raw = out / "raw"
        merged = raw / "nvreasonct_reports.jsonl"
        shard_real = {}
        for p in sorted((raw / "shards").glob("nvreasonct_shard*_of*.jsonl")) if (raw / "shards").is_dir() else []:
            shard_real.update(nv_records(p)[0])
        if not merged.is_file():
            errs.append(f"{merged} missing (run scripts.nvreasonct_report_merge)")
            rows = {}
        else:
            rows = nv_extract(merged)
            if set(rows) != {accnr_of(s) for s in shard_real}:
                errs.append(f"{merged.name} ({len(rows)} ids) does not match the shard files ({len(shard_real)} ids): "
                            f"re-run scripts.nvreasonct_report_merge")
        prov = nv_prov(raw)
        empty = sorted(v for v, t in rows.items() if not t.strip())
        if empty:
            warns.append(f"{len(empty)} NV-Reason-CT outputs extract to an empty report (kept, as merge_nv keeps them): "
                         f"{empty[:3]}")
    stray = sorted(set(rows) - want)
    if stray:
        errs.append(f"{len(stray)} rows not in the cohort: {stray[:3]}")
    missing = [v for v in vols if v not in rows]
    allowed = SF.merge_allowed(len(vols), ALLOW_ENV)
    if len(missing) > allowed:
        errs.append(f"{len(missing)} of {len(vols)} volumes missing (allowed {allowed}"
                    f"{'' if SF.env_count(ALLOW_ENV) is None else ' by ' + ALLOW_ENV}): {missing[:5]}")
    bad = [v for v in vols if v in rows and not prov_ok(prov, v, table)]
    if bad:
        errs.append(f"{len(bad)} rows without a provenance record made under the current zfix decision of {zfix}: "
                    f"{bad[:3]} (stale or unrecorded input; move the out dir away or use a new stem)")
    errs += recipe_errors(arm, out)
    texts = Counter(rows[v] for v in vols if v in rows)
    present = [v for v in vols if v in rows]
    stats = {"arm": STEMS[arm], "cohort": str(COHORT_MANIFEST), "zfix_table": str(zfix), "zfix_sha256": sha256(zfix),
             "n_expected": len(vols), "n_present": len(present), "n_missing": len(missing),
             "n_allowed_missing": allowed, "missing": missing, "missing_reasons": SF.reasons(out, missing),
             "n_empty": sum(1 for v in present if not rows[v].strip()),
             "n_empty_rows_dropped": len(empty) if arm == "ctchat" else 0,
             "n_zfix_flip": sum(table[v] for v in present),
             "n_rows_sharing_text": sum(c for c in texts.values() if c > 1),
             "n_distinct_shared_texts": sum(1 for c in texts.values() if c > 1),
             "words_median": statistics.median([len(rows[v].split()) for v in present]) if present else None,
             "errors": errs, "warnings": warns, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    return stats, rows, vols


def cmd_merge(a):
    out = Path(a.out)
    stats, rows, vols = collect(a.arm, out, a.zfix)
    if not stats["errors"]:
        order = [v for v in vols if v in rows]
        write_csv(out / "reports.csv", ["VolumeName", "generated_report"], [[v + ".nii.gz", rows[v]] for v in order])
        write_csv(out / "rate_arm.csv", ["accnr", "generated_report"], [[v, rows[v]] for v in order])
        stats["reports_sha256"] = sha256(out / "reports.csv")
        stats["rate_arm_sha256"] = sha256(out / "rate_arm.csv")
    write_json(out / "merge_check.json", stats)
    SF.write_missing(out, stats["missing_reasons"])
    print(json.dumps({k: v for k, v in stats.items() if k not in ("missing", "missing_reasons")}, indent=1))
    for w in stats["warnings"]:
        print("WARNING: " + w, file=sys.stderr)
    for e in stats["errors"]:
        print("ERROR: " + e, file=sys.stderr)
    print(f"merge {stats['arm']}: {'OK' if not stats['errors'] else 'FAILED'} ({stats['n_present']}/{stats['n_expected']} "
          f"rows, {stats['n_missing']} missing listed in {out / 'missing.tsv'})")
    return 1 if stats["errors"] else 0


def cmd_merged(a):
    out = Path(a.out)
    errs = []
    mc = out / "merge_check.json"
    try:
        m = json.loads(mc.read_text())
    except (OSError, ValueError):
        m = None
    if not m or m.get("errors"):
        errs.append("merge_check.json missing or has errors")
    else:
        for f, k in (("reports.csv", "reports_sha256"), ("rate_arm.csv", "rate_arm_sha256")):
            if not (out / f).is_file() or sha256(out / f) != m.get(k):
                errs.append(f"{f} missing or changed since the merge")
        stats, rows, vols = collect(a.arm, out, a.zfix)   # the parts / zfix table / recipe still give the same result
        if stats["errors"]:
            errs += stats["errors"]
        elif stats["n_present"] != m.get("n_present") or stats["zfix_sha256"] != m.get("zfix_sha256"):
            errs.append("parts or orientation table changed since the merge")
        else:
            with open(out / "rate_arm.csv", newline="", encoding="utf-8") as f:
                merged = {r["accnr"]: r["generated_report"] for r in csv.DictReader(f)}
            if merged != {v: rows[v] for v in vols if v in rows}:
                errs.append("rate_arm.csv differs from the current parts")
    if not a.quiet:
        for e in errs:
            print("ERROR: " + e, file=sys.stderr)
        print(f"merged {out}: {'OK' if not errs else 'NOT DONE'}")
    return 1 if errs else 0


# ====================================================================================================================
# smoke gate
# ====================================================================================================================
ENGLISH = re.compile(r"\b(the|no|is|are|of|and|with|in|lung|lungs|seen|there)\b", re.I)


def english(t):
    if not t.strip():
        return False
    ascii_share = sum(c.isascii() for c in t) / len(t)
    return ascii_share > 0.97 and len(ENGLISH.findall(t)) >= 3


def cmd_smoke_check(a):
    d = Path(a.dir)
    vols = [accnr_of(v) for v in a.volumes.split(",") if v.strip()]
    table = read_zfix(a.zfix)
    errs, info = [], {}
    if a.arm == "ctchat":
        rows, prov = ctchat_rows(d, "smoke"), ctchat_prov(d)
    else:
        rows = {}
        p = d / "reports.csv"
        if p.is_file():
            with open(p, newline="", encoding="utf-8") as f:
                rows = {accnr_of(r["VolumeName"]): r["generated_report"] for r in csv.DictReader(f)}
        prov = nv_prov(d / "raw")
    for v in vols:
        t = rows.get(v, "")
        if not english(t):
            errs.append(f"{v}: report missing, empty or not English: {t[:80]!r}")
        if not prov_ok(prov, v, table):
            errs.append(f"{v}: provenance flip_z {prov.get(v)} != table {table.get(v)}")
    try:
        orient_rec = json.loads((d / "orientation.json").read_text())
    except (OSError, ValueError):
        orient_rec = None
        errs.append("orientation.json missing (probe did not run)")
    if orient_rec is not None:
        per = {r["accnr"]: r for r in orient_rec.get("volumes", [])}
        for v in vols:
            r = per.get(v)
            if r is None:
                errs.append(f"{v}: no orientation signature")
                continue
            if int(r.get("zfix_flip_z", -1)) != table[v]:
                errs.append(f"{v}: orientation signature made with flip_z {r.get('zfix_flip_z')} != table {table[v]}")
            if not r.get("mirror_ok"):
                errs.append(f"{v}: corrected vs header input do not have the expected relation: {r.get('mirror_note')}")
        info["orientation"] = {v: {k: per[v].get(k) for k in ("zfix_flip_z", "axcodes_header", "axcodes_used",
                                                              "mean_abs_same", "mean_abs_mirror", "content_r_upright",
                                                              "content_r_flipped", "content_note")}
                               for v in vols if v in per}
    peaks = {}
    for tag, recs in run_records(d).items():
        for r in recs:
            if r.get("gpu_peak"):
                peaks[f"{tag}:{r.get('command')}"] = r["gpu_peak"]
    if orient_rec and orient_rec.get("gpu_peak"):
        peaks["probe"] = orient_rec["gpu_peak"]
    info["gpu_peak"] = peaks
    if a.arm == "nvreason":
        rec = [r.get("recipe") for recs in run_records(d).values() for r in recs if r.get("recipe")]
        if not rec:
            errs.append("no run record with the generation recipe")
        else:
            bad = {k: (rec[-1].get(k), w) for k, w in NV_RECIPE.items() if rec[-1].get(k) != w}
            if bad:
                errs.append(f"recipe differs from the paper's CT-RATE row: {bad}")
    res = {"arm": STEMS[a.arm], "volumes": vols, "passed": not errs, "errors": errs, **info,
           "zfix_sha256": sha256(a.zfix), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    write_json(d / "smoke.json", res)
    print(json.dumps(res, indent=1, default=str))
    if errs:
        print(f"SMOKE FAILED ({len(errs)} problems)", file=sys.stderr)
        return 1
    (d / "smoke.ok").write_text(f"{sha256(a.zfix)}\n{','.join(vols)}\n")
    print(f"smoke {STEMS[a.arm]}: PASSED ({len(vols)} volumes)")
    return 0


def cmd_smoke_done(a):
    p = Path(a.dir) / "smoke.ok"
    try:
        lines = p.read_text().splitlines()
    except OSError:
        return 1
    from inhouse_rerun import pick
    want = ",".join(accnr_of(v) for v in pick.smoke_volumes(a.zfix, manifest=COHORT_MANIFEST))
    return 0 if len(lines) >= 2 and lines[0] == sha256(a.zfix) and lines[1] == want else 1


# ====================================================================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("manifest")
    s.add_argument("--zfix", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--shard")
    s.add_argument("--volumes", help="comma list; pass as --volumes=a,b (accnrs may start with '-')")
    s = sub.add_parser("smoke-volumes")
    s.add_argument("--zfix", required=True)
    for name in ("progress", "done"):
        s = sub.add_parser(name)
        s.add_argument("--arm", choices=("ctchat-encode", "ctchat-gen", "nvreason"), required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--zfix", required=True)
        s.add_argument("--shard", required=True)
        s.add_argument("--emb")
        s.add_argument("--quiet", action="store_true")
    for name in ("merge", "merged"):
        s = sub.add_parser(name)
        s.add_argument("--arm", choices=("ctchat", "nvreason"), required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--zfix", required=True)
        s.add_argument("--quiet", action="store_true")
    s = sub.add_parser("nv-extract")
    s.add_argument("--raw", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--volumes")
    s = sub.add_parser("smoke-check")
    s.add_argument("--arm", choices=("ctchat", "nvreason"), required=True)
    s.add_argument("--dir", required=True)
    s.add_argument("--zfix", required=True)
    s.add_argument("--volumes", required=True)
    s = sub.add_parser("smoke-done")
    s.add_argument("--dir", required=True)
    s.add_argument("--zfix", required=True)
    a = ap.parse_args(argv)
    if a.cmd in ("progress", "done"):
        if a.arm == "ctchat-encode" and not a.emb:
            ap.error("--emb is required for ctchat-encode")
        return cmd_progress(a, strict=a.cmd == "done")
    return {"manifest": cmd_manifest, "smoke-volumes": cmd_smoke_volumes, "merge": cmd_merge, "merged": cmd_merged,
            "nv-extract": cmd_nv_extract, "smoke-check": cmd_smoke_check, "smoke-done": cmd_smoke_done}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
