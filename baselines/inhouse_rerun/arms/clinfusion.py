"""ClinFusion-8B jobs for the in-house missing-baselines launcher, plus the small CLI those jobs call.

Arms (registry.py):
  clinfusion_8b_pvseed      in-house, 2,953 volumes -> runs/external_baselines/inhouse/clinfusion_8b_pvseed
                            clinfusion_8b/infer_inhouse.py (orient.py loading, official preprocessing/prompt/decoding)
  clinfusion_8b_pvseed@ct   CT-RATE val, 1,564 volumes -> runs/external_baselines/ctrate/clinfusion_8b_pvseed
                            the ORIGINAL clinfusion_8b/infer.py
Recipe of both rows: official_fallback prompt, official decoding (Qwen3-VL generation_config sampling T 0.7 / top-p 0.8 /
top-k 20), max_new_tokens 4096 (official config, infer.py:52 = the paper's CT-RATE row), seed 42 + crc32(VolumeName) per
volume (CLINFUSION_SEED_PER_VOLUME=1, infer.py:662-664; the paper's CT-RATE row used a constant 42).

Jobs (DAG):
  clinfusion.dryrun_inhouse      CPU: official-chain equality + orientation checks on pick.smoke_volumes(extra=True) (flip LPI,
                             LPS, odd header code, one per further (header code, flip_z) pair) + the HU-suspect / odd-code
                             DRY_EXTRA volumes; anchor PNGs + pe3d .npy -> <derived>/clinfusion_8b/tmp/dryrun.
                             Done = stamped with the zfix table's sha256
  clinfusion.smoke           GPU: pick.smoke_volumes() (flip_z=1 L,P,I with a '-' name, flip_z=0 L,P,S, odd header code)
                             -> <work>/clinfusion/smoke_inhouse (fresh dir per attempt; done = stamped with the zfix table's
                             sha256 and the picked volumes)
  clinfusion.smoke_ct        GPU: 2 CT-RATE volumes with the paper row's constant seed -> compared with the paper row
                             (code/env drift check; informational, gates only on the 2 reports being produced)
  clinfusion.gen_inhouse.s<i>    GPU: in-house shard i/16, resumable          (deps: clinfusion.smoke)
  clinfusion.gen_ct.s<i>     GPU: CT-RATE shard i/8, resumable            (deps: clinfusion.smoke_ct)
  clinfusion.merge_inhouse       verify parts -> python3 -m common.cohort --merge inhouse <out> -> verify merged
                             (deps: the shards + vista_zfix.sanity, the orientation gate; generation does not wait for it)
  clinfusion.merge_ct        verify parts -> python3 common/ctrate.py --merge <out> -> verify merged (no orientation gate)

Failed volumes (rules in inhouse_rerun/shard_failures.py). infer.py's loop catches every per-volume exception,
including its ValueError('empty generation') (infer.py:670-671), which under the per-volume seed repeats on every retry.
The shard runners (infer_inhouse.py, and infer_ct.py = the original infer.py plus this hook; install_failure_record) record
them in parts/<tag>.failed.tsv; a shard job re-runs its runner once when volumes failed. A volume that failed in 2
completed runs is a recorded failure (CUDA out-of-memory never counts); the shard is done when every volume has a row or
is a recorded failure and those are <= max(1, 1%) of the shard. Exit 3 (5 consecutive failures, e.g. an OOM loop) and
exceptions (weights, clone, CUDA, model load) still fail the shard. The merges accept up to max(1, 0.5%) of the cohort
missing (>= 99.5% present), list them in <out>/missing.tsv and merge_check.json, and never pad: reports.csv /
rate_arm.csv hold generated rows only (scoring pads missing volumes as empty reports).

CLI (stdlib only; `python3 arms/clinfusion.py <cmd> -h`):
  progress|check --cohort inhouse|ctrate --out DIR [--shard i/n | --volumes=a,b]   "<done>/<total>"; check exits 1 unless
                                                                               complete or the rest are tolerated failures
  verify --cohort inhouse|ctrate --out DIR --stage parts|merged [--zfix TSV]       recipe / provenance / coverage gate
  smoke-volumes --zfix TSV --set gpu|dry                                       comma list (use as --volumes="$V"):
                                                                               inhouse_rerun/pick.py (header codes from
                                                                               vista_content_table.tsv next to TSV)
  sidecar --out DIR --tag TAG                                                  CT-RATE run record (infer.py lacks one)
  regress --out DIR --ref DIR --volumes=a,b                                    smoke_ct vs the paper row
  purge-zfix-mismatch --out DIR --zfix TSV                                     drop rows whose flip_z changed (manual)
CLINFUSION_ALLOW_MISSING=<n> (explicit count) lets a shard runner / check pass with up to n RECORDED failures in the
shard when n exceeds max(1, 1%) (a volume never attempted still keeps the shard not done, so a stopped shard is never
skipped on resume), and replaces the merges' default allowance of max(1, 0.5%) missing volumes (whatever the reason).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shlex
import socket
import statistics
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent          # inhouse_rerun/arms
IM = HERE.parent                                # inhouse_rerun
EB = IM.parent                                  # external_baselines
if str(EB) not in sys.path:
    sys.path.insert(0, str(EB))

from inhouse_rerun import registry  # noqa: E402
from inhouse_rerun import shard_failures as SF  # noqa: E402
from inhouse_rerun.jobspec import Job  # noqa: E402

KEY_INHOUSE, KEY_CT = "clinfusion_8b_pvseed", "clinfusion_8b_pvseed@ct"
MAX_NEW_TOKENS = 4096                           # infer.py:52 OFFICIAL_GENERATION_CONFIG / argparse default :717
SEED = 42
SEED_ENV = "CLINFUSION_SEED_PER_VOLUME"
RECIPE_ARGS = f"--prompt official_fallback --decoding official --seed {SEED} --max-new-tokens {MAX_NEW_TOKENS}"
GPU_GB = 30.0             # 22.5 GiB allocated after load (logs/clinfusion_8b/full_*of4.log) + activations/KV/context;
                          # 3 jobs/GPU ran side by side on one H100 (logs/rerun_fix/clin_s0-2.log); rerun_fix reserved 30
N_INHOUSE, N_CT = 2953, 1564
INHOUSE_SHARDS, CT_SHARDS = 16, 8
ORIENT_GATE = "vista_zfix.sanity"   # arms/vista_zfix.py: organ-order gate on the orientation-corrected labels
ALLOW_ENV = "CLINFUSION_ALLOW_MISSING"
# paper-row volumes with short EOS-terminated reports (168 / 284 new tokens in ctrate/clinfusion_8b/parts/*.raw.jsonl)
SMOKE_CT = ("valid_1007_a_1.nii.gz", "valid_100_a_1.nii.gz")
# in-house volumes worth a CPU dry run: odd header codes (PRS, ALI, RAI; logs/rerun_fix/{jmri,medarc}_s*.log) and the 3
# volumes Ker-VLJEPA's central-slice HU check warned about (logs/rerun_fix/jmri_s*.log)
DRY_EXTRA = ("<scan-id>.nii.gz", "<scan-id>.nii.gz", "<scan-id>.nii.gz",
             "<scan-id>.nii.gz", "<scan-id>.nii.gz", "<scan-id>.nii.gz")


# ====================================================================================================================
# jobs
# ====================================================================================================================
def _q(p):
    return shlex.quote(str(p))


def jobs(cfg):
    eb, work, derived = Path(cfg["eb"]), Path(cfg["work"]), Path(cfg["derived"])
    zfix = Path(cfg["zfix"])
    inhouse_out = Path(cfg["inhouse_out"]) / registry.stem(KEY_INHOUSE)
    ct_out = Path(cfg["ct_out"]) / registry.stem(KEY_CT)
    paper_ct = Path(cfg["ct_out"]) / "clinfusion_8b"          # the paper's CT-RATE row (read only)
    cw = work / "clinfusion"
    smoke_inhouse, smoke_ct = cw / "smoke_inhouse", cw / "smoke_ct"
    dry_ok, smoke_ok = cw / "dryrun_inhouse.ok", cw / "smoke_inhouse.ok"
    tmp_inhouse = derived / "clinfusion_8b" / "tmp"
    n_inhouse = int(cfg.get("clinfusion_inhouse_shards", INHOUSE_SHARDS))
    n_ct = int(cfg.get("clinfusion_ct_shards", CT_SHARDS))
    cli = f'"$PY" {_q(HERE / "clinfusion.py")}'                 # inside jobs (after env.sh)
    cli3 = f"python3 {_q(HERE / 'clinfusion.py')}"              # done/progress (plain launcher shell)
    zfix_deps = [cfg["zfix_job"]] if cfg.get("zfix_job") else []

    base = "\n".join([
        "set -euo pipefail",
        f"cd {_q(eb)}",
        "unset LOCAL_RANK RANK WORLD_SIZE                # the official adapter places the model on cuda:${LOCAL_RANK:-0}",
        "unset PYTHONPATH PYTHONHOME                     # the venv's own packages only (recipe parity)",
        "source clinfusion_8b/env.sh",
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false",
        "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1",
        f"mkdir -p {_q(cw)}",
    ])
    inhouse_env = "\n".join([
        base,
        f"export {SEED_ENV}=1 INHOUSE_ZFIX_TABLE={_q(zfix)}",
        f"export TMPDIR={_q(tmp_inhouse)}; export TEMP=\"$TMPDIR\" TMP=\"$TMPDIR\"   # in-house derived data: restricted tree",
        '(umask 007; mkdir -p "$TMPDIR")',
        'test -s "$INHOUSE_ZFIX_TABLE" || { echo "ERROR: orientation table $INHOUSE_ZFIX_TABLE missing '
        '(inhouse_rerun/make_zfix.py)" >&2; exit 2; }',
    ])
    ct_env = "\n".join([base, f"export {SEED_ENV}=1"])

    out = []
    # ---------------------------------------------------------------- in-house dry run (CPU) and smoke (GPU)
    out.append(Job(
        name="clinfusion.dryrun_inhouse", group="clinfusion", deps=zfix_deps, cpu_heavy=True, retries=1,
        cmd="\n".join([
            inhouse_env,
            f'DV=$({cli} smoke-volumes --zfix "$INHOUSE_ZFIX_TABLE" --set dry)',
            'echo "[clinfusion] dry-run volumes: $DV"',
            "umask 007                                       # PNG / npy / b2nd of in-house scans: group-only",
            f'hf_env env CUDA_VISIBLE_DEVICES= "$PY" -u clinfusion_8b/infer_inhouse.py --dry-run --volumes="$DV" '
            '--save-slices --skip-model-check --cpu-threads 16',
            f'sha256sum "$INHOUSE_ZFIX_TABLE" | cut -d" " -f1 > {_q(dry_ok)}',
        ]),
        done=f'test -s {_q(dry_ok)} && test "$(cat {_q(dry_ok)})" = "$(sha256sum {_q(zfix)} | cut -d" " -f1)"',
        note="ClinFusion in-house CPU dry run: official chain + orientation checks; anchor PNGs in the restricted tree"))
    out.append(Job(
        name="clinfusion.smoke", group="clinfusion", deps=["clinfusion.dryrun_inhouse"], gpu_gb=GPU_GB, retries=1,
        cmd="\n".join([
            inhouse_env,
            f'V=$({cli} smoke-volumes --zfix "$INHOUSE_ZFIX_TABLE" --set gpu)',
            'echo "[clinfusion] smoke volumes: $V"',
            # this job only runs while smoke_inhouse.ok is missing: start from an empty dir, else rows of an earlier
            # attempt (e.g. made under an older zfix table) are resumed and fail the zfix check on every retry
            f"rm -rf -- {_q(str(smoke_inhouse) + '.prev')}",
            f"if [ -e {_q(smoke_inhouse)} ]; then mv -- {_q(smoke_inhouse)} {_q(str(smoke_inhouse) + '.prev')}; fi",
            "rc=0",
            f'hf_env "$PY" -u clinfusion_8b/infer_inhouse.py --volumes="$V" {RECIPE_ARGS} --out-dir {_q(smoke_inhouse)} || rc=$?',
            'echo "[clinfusion] infer_inhouse.py exit $rc"',
            f'{cli} check --cohort inhouse --out {_q(smoke_inhouse)} --volumes="$V"',
            f'{cli} verify --cohort inhouse --out {_q(smoke_inhouse)} --zfix "$INHOUSE_ZFIX_TABLE" --stage parts --volumes="$V"',
            f'{{ sha256sum "$INHOUSE_ZFIX_TABLE" | cut -d" " -f1; echo "$V"; }} > {_q(smoke_ok)}   # line 1: table',
        ]),
        # done for this table AND this pick (line 2; pick.py also reads vista_content_table.tsv next to the table)
        done=(f'test -s {_q(smoke_ok)} && test "$(head -n1 {_q(smoke_ok)})" = "$(sha256sum {_q(zfix)} | cut -d" " -f1)"'
              f' && test "$(sed -n 2p {_q(smoke_ok)})" = "$({cli3} smoke-volumes --zfix {_q(zfix)} --set gpu)"'),
        note="ClinFusion in-house 3-volume GPU smoke (pick.smoke_volumes; final recipe, separate dir)"))
    # ---------------------------------------------------------------- CT-RATE smoke = regression vs the paper row
    vols_ct = ",".join(SMOKE_CT)
    out.append(Job(
        name="clinfusion.smoke_ct", group="clinfusion", gpu_gb=GPU_GB, retries=1,
        cmd="\n".join([
            base,
            f"unset {SEED_ENV}      # the paper row's constant seed 42: this run checks code/env drift",
            "rc=0",
            f'hf_env "$PY" -u clinfusion_8b/infer.py --volumes={vols_ct} {RECIPE_ARGS} --out-dir {_q(smoke_ct)} || rc=$?',
            'echo "[clinfusion] infer.py exit $rc"',
            f"{cli} regress --out {_q(smoke_ct)} --ref {_q(paper_ct)} --volumes={vols_ct}",
        ]),
        done=f"test -s {_q(smoke_ct / 'regress.json')}",
        note="ClinFusion CT-RATE 2-volume smoke, constant seed, compared with the paper row"))
    # ---------------------------------------------------------------- generation shards
    def gen(runner, sh, out_dir):
        """Run the shard; exit 1 = volumes failed (not yet tolerated): re-run once right away, so a volume that fails
        again becomes a recorded failure (parts/<tag>.failed.tsv). The check that follows decides the job."""
        run = f'hf_env "$PY" -u clinfusion_8b/{runner} --shard {sh} {RECIPE_ARGS} --out-dir {_q(out_dir)} || rc=$?'
        return ["rc=0", run,
                'if [ "$rc" = 1 ]; then echo "[clinfusion] volumes failed: re-running them once"; rc=0',
                f"  {run}", "fi",
                f'echo "[clinfusion] {runner} exit $rc"']

    for i in range(n_inhouse):
        sh = f"{i}/{n_inhouse}"
        out.append(Job(
            name=f"clinfusion.gen_inhouse.s{i}", group="clinfusion", deps=["clinfusion.smoke"], gpu_gb=GPU_GB, retries=3,
            cmd="\n".join([
                inhouse_env,
                *gen("infer_inhouse.py", sh, inhouse_out),
                f'{cli} check --cohort inhouse --out {_q(inhouse_out)} --shard {sh} --zfix "$INHOUSE_ZFIX_TABLE"',
            ]),
            done=f"{cli3} check --cohort inhouse --out {_q(inhouse_out)} --shard {sh} --zfix {_q(zfix)} --quiet",
            progress=f"{cli3} progress --cohort inhouse --out {_q(inhouse_out)} --shard {sh}",
            note=f"ClinFusion in-house shard {sh} (~185 volumes, ~4-5 h)"))
    for i in range(n_ct):
        sh, tag = f"{i}/{n_ct}", f"{i}of{n_ct}"
        out.append(Job(
            name=f"clinfusion.gen_ct.s{i}", group="clinfusion", deps=["clinfusion.smoke_ct"], gpu_gb=GPU_GB, retries=3,
            cmd="\n".join([
                ct_env,
                f"{cli} sidecar --out {_q(ct_out)} --tag {tag}",
                *gen("infer_ct.py", sh, ct_out),       # = the original infer.py + the failure record
                f"{cli} check --cohort ctrate --out {_q(ct_out)} --shard {sh}",
            ]),
            done=f"{cli3} check --cohort ctrate --out {_q(ct_out)} --shard {sh} --quiet",
            progress=f"{cli3} progress --cohort ctrate --out {_q(ct_out)} --shard {sh}",
            note=f"ClinFusion CT-RATE shard {sh} (~196 volumes, ~4-5 h)"))
    # ---------------------------------------------------------------- merges
    out.append(Job(
        name=registry.ARMS[KEY_INHOUSE]["merge_job"], group="clinfusion", deps=["clinfusion.gen_inhouse.*", ORIENT_GATE],
        retries=1,
        cmd="\n".join([
            "set -euo pipefail", f"cd {_q(eb)}",
            f"{cli3} verify --cohort inhouse --out {_q(inhouse_out)} --zfix {_q(zfix)} --stage parts",
            f"python3 -m common.cohort --merge inhouse {_q(inhouse_out)}",
            f"{cli3} verify --cohort inhouse --out {_q(inhouse_out)} --zfix {_q(zfix)} --stage merged",
        ]),
        done=f"{cli3} verify --cohort inhouse --out {_q(inhouse_out)} --zfix {_q(zfix)} --stage merged --quiet",
        note="ClinFusion in-house: verify recipe/orientation provenance + >= 99.5% coverage, merge -> reports.csv + "
             "rate_arm.csv (generated rows only; missing.tsv); waits for the orientation gate"))
    out.append(Job(
        name=registry.ARMS[KEY_CT]["merge_job"], group="clinfusion", deps=["clinfusion.gen_ct.*"], retries=1,
        cmd="\n".join([
            "set -euo pipefail", f"cd {_q(eb)}",
            f"{cli3} verify --cohort ctrate --out {_q(ct_out)} --stage parts",
            f"python3 common/ctrate.py --merge {_q(ct_out)}",
            f"{cli3} verify --cohort ctrate --out {_q(ct_out)} --stage merged",
        ]),
        done=f"{cli3} verify --cohort ctrate --out {_q(ct_out)} --stage merged --quiet",
        note="ClinFusion CT-RATE (seed per volume): verify recipe + >= 99.5% coverage, merge -> reports.csv"))
    return out


# ====================================================================================================================
# CLI helpers (stdlib only: run with the launcher's python3 or the arm venv)
# ====================================================================================================================
def _cohort_mod():
    from common import cohort
    if os.environ.get("CLINFUSION_INHOUSE_MANIFEST"):
        cohort.MANIFESTS["inhouse"] = Path(os.environ["CLINFUSION_INHOUSE_MANIFEST"])
    return cohort


def expected(cohort_name, shard=None, volumes=None):
    from common import ctrate
    if volumes:
        return [v.strip() for v in volumes.split(",") if v.strip()]
    if cohort_name == "inhouse":
        allv = list(_cohort_mod()._load("inhouse"))
    else:
        allv = ctrate.eval_volumes()
    return ctrate.select(allv, shard=shard)


def read_rows(out):
    from common import ctrate
    return ctrate._read_parts(out)


def read_raw(out):
    """First raw.jsonl record per VolumeName, same precedence as ctrate._read_parts (sorted part files)."""
    recs = {}
    parts = Path(out) / "parts"
    for p in sorted(parts.glob("*.raw.jsonl")) if parts.exists() else []:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue                    # a line cut by a killed job
                recs.setdefault(r.get("VolumeName"), r)
    return recs


def read_zfix(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["accnr"]: int(r["flip_z"].strip() == "1") for r in csv.DictReader(f, delimiter="\t")}


def accnr_of(v):
    return v[:-7] if v.endswith(".nii.gz") else v


def seed_for(v, seed=SEED):
    return (seed + zlib.crc32(v.encode())) % 2**32


def zfix_mismatches(out, vols, zfix_path):
    """Volumes (among vols, done) whose recorded zfix_flip_z differs from the table (or is missing)."""
    if not vols:
        return []
    if not Path(zfix_path).is_file():
        return list(vols)                       # no table: nothing can be confirmed
    t = read_zfix(zfix_path)
    raw = read_raw(out)
    bad = []
    for v in vols:
        r = raw.get(v)
        if r is None:
            continue
        rec = (r.get("preprocess") or {}).get("zfix_flip_z")
        if rec is None or int(rec) != t.get(accnr_of(v), -1):
            bad.append(v)
    return bad


def allow_missing():
    """CLINFUSION_ALLOW_MISSING as an int, None when unset (then the default rules apply)."""
    return SF.env_count(ALLOW_ENV)


def merge_allowed(n, adhoc=False):
    """Missing volumes a merge accepts: CLINFUSION_ALLOW_MISSING if set, else max(1, 0.5% of n); ad-hoc lists (smoke): 0."""
    return SF.merge_allowed(n, ALLOW_ENV) if (allow_missing() is not None or not adhoc) else 0


def install_failure_record(M):
    """Hook a ClinFusion infer.py module M (run/log are looked up at call time) for shard / whole-list runs: per-volume
    failures, which infer.run() catches and logs as "[k/n] FAILED <volume>: <type>: <msg>", go to shard_failures.record;
    the run then returns 0 iff the volumes left are tolerated (else 1). Exit 3 (5 consecutive failures) and exceptions
    (weights, clone, CUDA, model load) pass through unchanged; --volumes / --limit runs (smoke) are not recorded."""
    fails, log0, run0 = {}, M.log, M.run

    def log(msg):
        m = re.search(r"\] FAILED (\S+): (.*)", str(msg).split("\n", 1)[0])
        if m:
            fails[m.group(1)] = m.group(2)
        return log0(msg)

    def run(args, vols):
        if args.volumes or args.limit or getattr(args, "dry_run", False):
            return run0(args, vols)
        out = Path(args.out_dir) if args.out_dir else M.ctrate.results_dir(M.ARM)
        out = out if out.is_absolute() else Path.cwd() / out             # before infer.py chdirs into its clone
        fails.clear()
        rc = run0(args, vols)
        if rc not in (0, 1):
            return rc
        tag = SF.part_tag(args.shard)
        left, ok = SF.record(out, tag, vols, M.ctrate.done_volumes(out), fails, allow_missing())
        if left:
            log0(f"{len(left)} of {len(vols)} volumes without a report ({SF.failed_path(out, tag)}): "
                 f"{'tolerated' if ok else 'NOT tolerated yet'} (each must fail in {SF.FAIL_ATTEMPTS} runs; at most "
                 f"{SF.shard_tolerance(len(vols))}): {left[:10]}")
        return 0 if ok else 1

    M.log, M.run = log, run


def cmd_progress(a, strict):
    vols = expected(a.cohort, a.shard, a.volumes)
    rows = read_rows(a.out)
    n = sum(v in rows for v in vols)
    miss = [v for v in vols if v not in rows]
    recs = {} if a.volumes else SF.read(a.out, SF.part_tag(a.shard))       # ad-hoc lists (smoke) stay strict
    env = allow_missing()
    msgs = []
    # recorded failures only, env count raises the shard cap: a stopped shard (volumes never attempted) is never done
    cover = not miss or (not a.volumes and SF.tolerated(miss, recs, len(vols), env))
    ok = cover
    if strict and a.cohort == "inhouse" and a.zfix:
        bad = zfix_mismatches(a.out, [v for v in vols if v in rows], a.zfix)
        if bad:
            ok = False
            msgs.append(f"{len(bad)} done volumes were generated under a different zfix decision than {a.zfix} "
                        f"(e.g. {bad[:3]}); run: python3 {HERE / 'clinfusion.py'} purge-zfix-mismatch --out {a.out} "
                        f"--zfix {a.zfix}")
    if not (strict and a.quiet):
        print(f"{n}/{len(vols)}")
        for m in msgs:
            print("ERROR: " + m, file=sys.stderr)
        if strict and miss:
            print(f"missing {len(miss)} ({'tolerated' if cover else 'not tolerated'}: recorded failures after "
                  f"{SF.FAIL_ATTEMPTS} runs, at most {SF.shard_tolerance(len(vols))}"
                  + (f", or {ALLOW_ENV}={env}" if env is not None else "") + "): "
                  + ", ".join(f"{v} ({recs[v][1][:80]}, {recs[v][0]} runs)" if v in recs else v for v in miss[:5]),
                  file=sys.stderr)
    return 0 if (ok or not strict) else 1


def run_configs(out):
    return {p.name[: -len(".run_config.json")]: json.loads(p.read_text())
            for p in sorted((Path(out) / "parts").glob("*.run_config.json"))}


def cmd_verify(a):
    out = Path(a.out)
    vols = expected(a.cohort, None, a.volumes)
    want = set(vols)
    rows = read_rows(out)
    errs, warns = [], []
    stray = sorted(set(rows) - want)
    missing = [v for v in vols if v not in rows]
    allowed = merge_allowed(len(vols), adhoc=bool(a.volumes))
    if stray and not a.volumes:
        errs.append(f"{len(stray)} rows not in the {a.cohort} list: {stray[:3]}")
    if len(missing) > allowed:
        errs.append(f"{len(missing)} of {len(vols)} volumes missing (allowed {allowed}"
                    f"{'' if allow_missing() is None else ' by ' + ALLOW_ENV}): {missing[:5]}")
    empty = [v for v in vols if v in rows and not rows[v].strip()]
    if empty:       # infer.py raises on an empty generation (a recorded failure), so an empty row is a foreign file
        errs.append(f"{len(empty)} empty reports: {empty[:3]}")
    if a.stage == "parts":
        cfgs = run_configs(out)
        if not cfgs:
            errs.append("no parts/*.run_config.json")
        for tag, c in cfgs.items():
            got = (c.get("prompt_mode"), c.get("decoding"), c.get("seed"),
                   (c.get("adapter_gen_kwargs") or {}).get("max_new_tokens"))
            if got != ("official_fallback", "official", SEED, MAX_NEW_TOKENS):
                errs.append(f"part {tag}: recipe {got} != official_fallback/official/{SEED}/{MAX_NEW_TOKENS}")
        raw = read_raw(out)
        done = [v for v in vols if v in rows]
        no_raw = [v for v in done if v not in raw]
        if no_raw:
            warns.append(f"{len(no_raw)} rows without a raw.jsonl record (job killed between the two writes): "
                         f"{no_raw[:3]}")
        if a.cohort == "inhouse":
            bad_seed = [v for v in done if v in raw and (raw[v].get("seed_mode") != "per_volume_crc32"
                                                         or raw[v].get("seed_effective") != seed_for(v))]
            if bad_seed:
                errs.append(f"{len(bad_seed)} rows not generated with the per-volume seed: {bad_seed[:3]}")
            if a.zfix:
                bad = zfix_mismatches(out, done, a.zfix)
                if bad:
                    errs.append(f"{len(bad)} rows generated under another zfix decision than {a.zfix}: {bad[:3]} "
                                f"(purge-zfix-mismatch, then re-run the shards)")
            else:
                errs.append("--zfix is required for the in-house cohort")
        else:
            tags = sorted(p.name[:-4] for p in (out / "parts").glob("*.csv"))
            for tag in tags:
                sc = out / "parts" / f"{tag}.pvseed_runs.jsonl"
                recs = [json.loads(line) for line in sc.read_text().splitlines() if line.strip()] if sc.exists() else []
                if not recs or any(r.get(SEED_ENV) != "1" for r in recs):
                    errs.append(f"part {tag}: no seed-per-volume run record ({sc.name})")
        toks = [raw[v]["n_new_tokens"] for v in done if v in raw and "n_new_tokens" in raw[v]]
        texts = Counter(rows[v] for v in done)
        stats = {"stage": a.stage, "cohort": a.cohort, "n_expected": len(vols), "n_present": len(done),
                 "n_rows": len(done), "n_missing": len(missing), "n_allowed_missing": allowed, "missing": missing,
                 "missing_reasons": SF.reasons(out, missing), "n_empty": len(empty),
                 "n_hit_max_new_tokens": sum(t >= MAX_NEW_TOKENS for t in toks),
                 "new_tokens_mean": round(statistics.mean(toks), 1) if toks else None,
                 "new_tokens_median": statistics.median(toks) if toks else None,
                 "n_rows_sharing_text": sum(c for c in texts.values() if c > 1),
                 "n_distinct_shared_texts": sum(1 for c in texts.values() if c > 1),
                 "n_hu_warn": sum(1 for v in done if (raw.get(v, {}).get("preprocess") or {}).get("hu_ok") is False),
                 "n_zfix_flip": sum(1 for v in done if (raw.get(v, {}).get("preprocess") or {}).get("zfix_flip_z")),
                 "errors": errs, "warnings": warns, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if not a.volumes:
            (out / "merge_check.json").write_text(json.dumps(stats, indent=1))
            SF.write_missing(out, stats["missing_reasons"])
        if not a.quiet:
            print(json.dumps({k: v for k, v in stats.items() if k not in ("missing", "missing_reasons")}, indent=1))
            if missing:
                print(f"missing {len(missing)} of {len(vols)} (allowed {allowed}; not padded, listed in "
                      f"{out / 'missing.tsv'}):")
                for v in missing[:50]:
                    print(f"  {v}\t{stats['missing_reasons'][v]}")
                if len(missing) > 50:
                    print(f"  ... {len(missing) - 50} more")
    else:   # merged
        files = [out / "reports.csv"] + ([out / "rate_arm.csv"] if a.cohort == "inhouse" else [])
        for f in files:
            if not f.exists():
                errs.append(f"{f.name} missing")
                continue
            with open(f, newline="", encoding="utf-8") as fh:
                n = sum(1 for _ in csv.DictReader(fh))
            if n != len([v for v in vols if v in rows]):
                errs.append(f"{f.name}: {n} rows, parts have {len([v for v in vols if v in rows])}")
            newest = max((p.stat().st_mtime for p in (out / "parts").glob("*.csv")), default=0)
            if f.stat().st_mtime + 1 < newest:
                errs.append(f"{f.name} is older than the newest part")
        mc = out / "merge_check.json"
        if not mc.exists() or json.loads(mc.read_text()).get("errors"):
            errs.append("merge_check.json missing or has errors (run --stage parts)")
        if a.cohort == "inhouse":
            # the merge job's done check: a zfix table changed after the merge must invalidate reports.csv too, else
            # the merge is skipped as done and scoring reads rows made under the old orientation decision
            if a.zfix:
                bad = zfix_mismatches(out, [v for v in vols if v in rows], a.zfix)
                if bad:
                    errs.append(f"{len(bad)} rows generated under another zfix decision than {a.zfix}: {bad[:3]} "
                                f"(purge-zfix-mismatch, then re-run the shards)")
            else:
                errs.append("--zfix is required for the in-house cohort")
    for w in warns:
        if not a.quiet:
            print("WARNING: " + w, file=sys.stderr)
    for e in errs:
        if not a.quiet:
            print("ERROR: " + e, file=sys.stderr)
    if not a.quiet:
        print(f"verify {a.cohort} {a.stage} {out}: {'OK' if not errs else 'FAILED'}")
    return 1 if errs else 0


def cmd_smoke_volumes(a):
    """gpu: inhouse_rerun/pick.smoke_volumes() (flip_z=1 L,P,I preferring a name that starts with '-', flip_z=0 L,P,S,
    one odd header code), the same cases every arm's smoke covers. dry: pick.smoke_volumes(extra=True) (+ one volume per
    further (header code, flip_z) combination of vista_content_table.tsv next to the table) + DRY_EXTRA in the manifest."""
    from inhouse_rerun import pick
    man = _cohort_mod().MANIFESTS["inhouse"]
    sel = pick.smoke_volumes(a.zfix, extra=a.set == "dry", manifest=man)
    if a.set == "dry":
        t = read_zfix(a.zfix)
        known = {v for v in _cohort_mod()._load("inhouse") if accnr_of(v) in t}
        sel += [v for v in DRY_EXTRA if v in known and v not in sel]
    print(",".join(sel))
    return 0


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def cmd_sidecar(a):
    parts = Path(a.out) / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    arm = EB / "clinfusion_8b"
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "host": socket.gethostname(), "tag": a.tag,
           SEED_ENV: os.environ.get(SEED_ENV), "seed_rule": "42 + crc32(VolumeName) mod 2**32 (infer.py:664)",
           "runner": "clinfusion_8b/infer_ct.py (original infer.py + failure record)", "max_new_tokens": MAX_NEW_TOKENS,
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "code_sha256": {n: _sha(arm / n) for n in ("infer.py", "infer_ct.py", "env.sh")}
           | {"common/ctrate.py": _sha(EB / "common/ctrate.py"), "inhouse_rerun/arms/clinfusion.py": _sha(__file__)}}
    with open(parts / f"{a.tag}.pvseed_runs.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    return 0


def cmd_regress(a):
    vols = expected("ctrate", None, a.volumes)
    got, ref = read_rows(a.out), read_rows(a.ref)
    if not ref and (Path(a.ref) / "reports.csv").exists():
        with open(Path(a.ref) / "reports.csv", newline="") as f:
            ref = {r["VolumeName"]: r["generated_report"] for r in csv.DictReader(f)}
    res = {"volumes": vols, "produced": [v for v in vols if v in got],
           "identical_to_paper_row": [v for v in vols if v in got and got[v] == ref.get(v)],
           "note": "constant seed 42 as in the paper run; identical text = same code/weights/env; a difference alone "
                   "is not an error (bf16/FA2 kernels may differ), but should be looked at",
           "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    print(f"smoke_ct: produced {len(res['produced'])}/{len(vols)}, identical to the paper row "
          f"{len(res['identical_to_paper_row'])}/{len(vols)}")
    if len(res["identical_to_paper_row"]) < len(vols):
        print("WARNING: smoke_ct reports differ from the paper row (see regress.json)")
    if len(res["produced"]) == len(vols):
        (Path(a.out) / "regress.json").write_text(json.dumps(res, indent=1))
        return 0
    return 1


def cmd_purge(a):
    """Move rows whose recorded zfix decision differs from the table out of the parts (originals kept in
    parts/_purged_<time>/). Run only while no clinfusion in-house job is writing."""
    out = Path(a.out)
    parts = out / "parts"
    newest = max((p.stat().st_mtime for p in parts.glob("*.csv")), default=0)
    if time.time() - newest < 600 and not a.force:
        print("ERROR: a part file changed in the last 10 min (job running?); stop the jobs or pass --force",
              file=sys.stderr)
        return 1
    rows = read_rows(out)
    bad = set(zfix_mismatches(out, list(rows), a.zfix))
    if not bad:
        print("no zfix mismatches")
        return 0
    bk = parts / f"_purged_{time.strftime('%Y%m%d_%H%M%S')}"
    bk.mkdir()
    for p in sorted(parts.glob("*.csv")) + sorted(parts.glob("*.raw.jsonl")):
        (bk / p.name).write_bytes(p.read_bytes())
        if p.suffix == ".csv":
            with open(p, newline="", encoding="utf-8") as f:
                keep = [r for r in csv.DictReader(f) if r["VolumeName"] not in bad]
            with open(p, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["VolumeName", "generated_report"])
                w.writerows([r["VolumeName"], r["generated_report"]] for r in keep)
        else:
            lines = [ln for ln in p.read_text(encoding="utf-8").splitlines()
                     if ln.strip() and json.loads(ln).get("VolumeName") not in bad]
            p.write_text("".join(ln + "\n" for ln in lines), encoding="utf-8")
    print(f"purged {len(bad)} rows (backup {bk}); re-run the in-house shards")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="ClinFusion launcher helpers")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("progress", "check"):
        s = sub.add_parser(name)
        s.add_argument("--cohort", choices=("inhouse", "ctrate"), required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--shard")
        s.add_argument("--volumes", help="comma list; pass as --volumes=a,b (names may start with '-')")
        s.add_argument("--zfix", help="inhouse: also require recorded zfix decisions to match this table")
        s.add_argument("--quiet", action="store_true")
    s = sub.add_parser("verify")
    s.add_argument("--cohort", choices=("inhouse", "ctrate"), required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--stage", choices=("parts", "merged"), required=True)
    s.add_argument("--zfix")
    s.add_argument("--volumes")
    s.add_argument("--quiet", action="store_true")
    s = sub.add_parser("smoke-volumes")
    s.add_argument("--zfix", required=True)
    s.add_argument("--set", choices=("gpu", "dry"), default="gpu")
    s = sub.add_parser("sidecar")
    s.add_argument("--out", required=True)
    s.add_argument("--tag", required=True)
    s = sub.add_parser("regress")
    s.add_argument("--out", required=True)
    s.add_argument("--ref", required=True)
    s.add_argument("--volumes", required=True)
    s = sub.add_parser("purge-zfix-mismatch")
    s.add_argument("--out", required=True)
    s.add_argument("--zfix", required=True)
    s.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd in ("progress", "check"):
        return cmd_progress(a, strict=a.cmd == "check")
    return {"verify": cmd_verify, "smoke-volumes": cmd_smoke_volumes, "sidecar": cmd_sidecar,
            "regress": cmd_regress, "purge-zfix-mismatch": cmd_purge}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
