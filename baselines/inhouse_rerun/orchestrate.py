#!/usr/bin/env python3
"""Launcher (orchestrator) for the missing in-house external baselines: one GPU-aware, resumable job DAG built from
every arms/<module>.py (jobs(cfg) -> list[jobspec.Job]). Normally driven through run.sh (start | status | stop | dry).

    python3 orchestrate.py run       [only <grp|glob>...] [skip <grp|glob>...]   scheduler loop (run.sh start detaches it)
    python3 orchestrate.py dry       [only/skip] [--no-check]   DAG in simulated start order, done-state, est. wall time
    python3 orchestrate.py preflight [only/skip]                checks before start (exit 1 on any FAIL)
    python3 orchestrate.py status    [--all] [--no-live]        from state.json + heartbeat (works when the loop is dead)
    python3 orchestrate.py stop                                 kill exactly the recorded process groups; jobs -> stopped
    python3 orchestrate.py alive [--wait S]                     exit 0 if a live orchestrator holds the lock / heartbeat

Scheduling rules
  * deps: names or prefixes ending in "*"; a job becomes ready when every dep is done. Its `done` check is evaluated only
    then (never at startup for all jobs), so scoring stamps are compared against merges that ran in this launch.
    scoring.summary (AFTER_DEP_JOBS) has "after" deps: it runs once its deps are terminal (done, failed or blocked).
  * priority: longest remaining critical path (EST_HOURS) first; smoke / dry-run / plan / check / calibration jobs
    (FAIL_FAST_RE, e.g. orientation.check) get FAIL_FAST_BONUS so a broken environment fails in the first hour.
  * success = the done check passes after the job exits (if the job has one), else exit code 0. A failed job is retried
    `retries` times (RETRY_DELAY_S apart); then it is failed and everything downstream is blocked; other branches go on.
  * GPU jobs: placed on the GPU with the most effective free memory >= gpu_gb (GiB = nvidia-smi MiB / 1024), where
    effective free = total - foreign use - sum over our jobs on that GPU of max(gpu_gb, measured use, measured peak) -
    margin. Foreign use = used minus what our process groups hold (nvidia-smi compute-apps -> /proc/<pid>/stat pgrp).
    The mapping is judged launch-wide: once any compute app mapped to one of our groups it is trusted on every GPU (a
    job that has not allocated yet / already released its memory then counts at its reservation, foreign use stays
    exact). Only if no app ever mapped although a GPU job runs > MAPPING_GRACE_S (other PID namespace) or the
    compute-app query fails, our jobs are assumed to use exactly their reservation. After a start, the same GPU gets no
    other start for STAGGER_S (120 s: models allocate ~60 s after launch).
  * exclusive jobs (RATE / judges): only when none of our GPU jobs runs, no non-exclusive GPU job is ready (generation
    first) and every GPU has >= gpu_gb + 2 GiB free (min of total - used and memory.free: the stages' own checks,
    judged.sh's util x total + 2048 MiB and score.sh's memory.free, must pass at once); one at a time; while one runs no
    GPU job starts. They get CUDA_VISIBLE_DEVICES = GPUS = all launcher GPUs.
  * when the loop ends (finished / stopped / crashed) leftover processes of finished jobs are SIGKILLed after
    LEFTOVER_GRACE_S; the reason is written to heartbeat.json 'finished' (status prints it).
  * at most MAX_CPU_HEAVY cpu_heavy jobs, MAX_CPU CPU jobs and MAX_NET net jobs at once. CPU jobs get
    CUDA_VISIBLE_DEVICES="" (no unaccounted GPU use).
  * each job runs as `bash -c <cmd>` from cfg["repo"] in its OWN session / process group (pgid recorded in state.json);
    stop kills exactly those groups. Leftover group members after a job exits are terminated too.
Environment of every job (jobspec.py): PYTHONUTF8=1, HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 (not for
net jobs), safe.directory='*' APPENDED to any GIT_CONFIG_* entries, GIT_OPTIONAL_LOCKS=0, CUDA_DEVICE_ORDER=PCI_BUS_ID,
CUDA_VISIBLE_DEVICES/GPU (GPU jobs), PYTHONDONTWRITEBYTECODE=1, PYTHONUNBUFFERED=1, OMP/MKL_NUM_THREADS=16 unless set,
LANG=C.UTF-8 if unset/C, TMPDIR=<derived>/tmp (restricted tree; arms' env.sh may override), PYTHONPATH/PYTHONHOME unset,
XDG_CACHE_HOME / TRITON_CACHE_DIR / TORCHINDUCTOR_CACHE_DIR / CUDA_CACHE_PATH under <work>/cache unless already set,
IM_JOB / IM_LAUNCH / IM_ATTEMPT / IM_LOG (IM_LAUNCH also lets `stop` verify group membership).
Files (cfg["work"] = runs/external_baselines/inhouse_rerun): state.json, heartbeat.json (rewritten every
HEARTBEAT_S), orchestrator.lock (flock held for the lifetime), orchestrator.pgid, logs/orchestrator.log, logs/<job>.log.
Test hooks (env): IM_WORK, IM_ARMS_DIR, IM_DERIVED, IM_GPUS, IM_POLL_S, IM_HEARTBEAT_S, IM_STAGGER_S, IM_RETRY_DELAY_S,
IM_MAX_CPU_HEAVY, IM_MAX_CPU, IM_MAX_NET, IM_GPU_MARGIN_GB, IM_STOP_GRACE_S, IM_LEFTOVER_GRACE_S, IM_DONE_TIMEOUT_S,
IM_AFTER_DEPS, IM_NO_PREFLIGHT_GPU.
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import errno
import fcntl
import fnmatch
import hashlib
import importlib
import importlib.util
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.dont_write_bytecode = True                       # never drop __pycache__ into the tree
HERE = Path(__file__).resolve().parent               # baselines/inhouse_rerun
EB = HERE.parent
REPO = EB.parent
if str(EB) not in sys.path:
    sys.path.insert(0, str(EB))
from inhouse_rerun.jobspec import Job  # noqa: E402,F401

RUNS = REPO / "runs/external_baselines"
DERIVED_DEFAULT = "/workspace/data/inhouse/derived_inhouse_rerun"
RATE_DIR = "/workspace/code/shared/segmentation_inhouse/rate_de"
MANIFEST = Path("/workspace/code/text_route/report_writer/data/cohorts/inhouse_seg_manifest.csv")
N_INHOUSE = 2953


def _env_f(k, d):
    try:
        return float(os.environ.get(k, d))
    except ValueError:
        return float(d)


POLL_S = _env_f("IM_POLL_S", 10)
HEARTBEAT_S = _env_f("IM_HEARTBEAT_S", 20)
STALE_S = max(90.0, 4 * HEARTBEAT_S) if "IM_HEARTBEAT_S" not in os.environ else 4 * HEARTBEAT_S + 2
STAGGER_S = _env_f("IM_STAGGER_S", 120)
RETRY_DELAY_S = _env_f("IM_RETRY_DELAY_S", 120)
MAX_CPU_HEAVY = int(_env_f("IM_MAX_CPU_HEAVY", 4))
MAX_CPU = int(_env_f("IM_MAX_CPU", 12))
MAX_NET = int(_env_f("IM_MAX_NET", 2))
GPU_MARGIN_MIB = _env_f("IM_GPU_MARGIN_GB", 1.0) * 1024
STOP_GRACE_S = _env_f("IM_STOP_GRACE_S", 45)
LEFTOVER_GRACE_S = _env_f("IM_LEFTOVER_GRACE_S", 30)   # leftovers of a finished job: SIGTERM, SIGKILL after this
DONE_TIMEOUT_S = _env_f("IM_DONE_TIMEOUT_S", 900)
PROGRESS_TIMEOUT_S = 60
PROGRESS_EVERY_S = 300
MAPPING_GRACE_S = 300          # no compute app ever mapped to our groups although a GPU job is this old -> mapping unusable
EXCL_MARGIN_MIB = 2048         # exclusive start: judged.sh wants memory.free >= util x total + 2048, score.sh memory.free
                               # >= SCORING_RATE_MIB; gpu_gb alone (on total - used) could start a stage that then waits 6 h
SIM_GPU_GIB = 93.5             # H100 NVL: 95,830 MiB (dry-run simulation only; live runs read nvidia-smi)
AFTER_DEP_JOBS = {"scoring.summary"} | {x for x in os.environ.get("IM_AFTER_DEPS", "").split(",") if x}
TERMINAL = ("done", "failed", "blocked")
INHOUSE_GROUPS = {"medgemma", "clinfusion", "vista_zfix", "reg2rg", "adaragct", "orientation",
                  "zfix_base", "zfix_seg", "zfix_img", "zfix_sym",
                  "zfix2_seg", "zfix2_img", "zfix2_sym", "zfix2_mirror",
                  "zfix3_nv"}

# typical hours per job when GPUs are shared as the packing rules allow (component estimates; used for priorities and
# the dry-run simulation only). First match wins.
EST_HOURS = [
    (r"^medgemma\.smoke$", 0.15), (r"^medgemma\.visual$", 0.05), (r"^medgemma\.gen\.", 3.0), (r"^medgemma\.", 0.02),
    (r"^clinfusion\.dryrun_inhouse$", 0.2), (r"^clinfusion\.smoke$", 0.25), (r"^clinfusion\.smoke_ct$", 0.1),
    (r"^clinfusion\.gen_", 4.5), (r"^clinfusion\.", 0.02),
    (r"^vista_zfix\.plan$", 0.05), (r"^vista_zfix\.seg\.", 0.7), (r"^vista_zfix\.sanity$", 0.2),
    (r"^reg2rg\.prep_ct_vista$", 0.4), (r"^reg2rg\.dice_ct$", 0.4), (r"^reg2rg\.prep_inhouse$", 1.5),
    (r"^reg2rg\.smoke_inhouse$", 0.15), (r"^reg2rg\.smoke", 0.1), (r"^reg2rg\.gen_", 2.5), (r"^reg2rg\.", 0.02),
    (r"^adaragct\.env$", 0.0), (r"^adaragct\.download$", 0.4), (r"^adaragct\.smoke$", 0.4),
    (r"^adaragct\.calib\.", 0.5), (r"^adaragct\.calib_select$", 0.1), (r"^adaragct\.feat_", 1.25),
    (r"^adaragct\.index_", 0.1), (r"^adaragct\.gen_ct\.", 1.25), (r"^adaragct\.gen_inhouse\.", 1.75),
    (r"^adaragct\.smoke_inhouse$", 0.3), (r"^adaragct\.", 0.02),
    (r"^orientation\.check$", 0.2),
    (r"^scoring\.canary_ih$", 0.15), (r"\.rate87$", 0.5), (r"\.ctfb$", 0.35), (r"^scoring\.", 0.05),
]


FAIL_FAST_RE = r"\.(smoke|smoke_\w+|dryrun\w*|visual|plan|check|calib\.s\d+)$"   # check: orientation.check
FAIL_FAST_BONUS = 100.0


# arms modules may define their own EST_HOURS (same format; load_jobs collects them): their specific patterns are tried
# before EST_HOURS and their catch-alls (^<group>\.) after it, so a second module of the same group is not shadowed.
_MOD_EST, _MOD_EST_CATCHALL = [], []


def add_module_est_hours(entries):
    for pat, h in entries or ():
        dst = _MOD_EST_CATCHALL if re.fullmatch(r"\^\w+\\\.", pat) else _MOD_EST
        if (pat, h) not in dst:
            dst.append((pat, h))


def est_hours(j):
    for pat, h in _MOD_EST + EST_HOURS + _MOD_EST_CATCHALL:
        if re.search(pat, j.name):
            return h
    return 0.5 if (j.gpu_gb or j.exclusive) else 0.05


# ====================================================================================================================
# small helpers
# ====================================================================================================================
def now_iso(ts=None):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts or time.time()))


def log(msg):
    print(f"[{now_iso()}] {msg}", flush=True)


def natkey(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def fmt_dur(s):
    s = int(max(0, s))
    return f"{s // 3600}h{(s % 3600) // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=False, default=str)
    os.replace(tmp, path)


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def pidns():
    try:
        return os.readlink("/proc/self/ns/pid")
    except OSError:
        return "?"


def tail(path, n=3, width=220, own=True):
    """last n non-empty lines; own=False drops the launcher's '=====' attempt headers / footers."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 64 * 1024))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return []
    lines = [ln.rstrip() for ln in lines if ln.strip() and (own or not ln.startswith("====="))]
    return [ln[:width] for ln in lines[-n:]]


def run_cmd(cmd, env, cwd, timeout):
    """bash -c cmd in its own process group; the whole group is killed on timeout. -> (rc, stdout, stderr, secs)."""
    t0 = time.time()
    try:
        p = subprocess.Popen(["bash", "-c", cmd], cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             stdin=subprocess.DEVNULL, start_new_session=True)
    except OSError as e:
        return 127, "", str(e), 0.0
    try:
        out, err = p.communicate(timeout=timeout)
        return p.returncode, out.decode("utf-8", "replace"), err.decode("utf-8", "replace"), time.time() - t0
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
        try:
            out, err = p.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            out, err = b"", b""
        return 124, out.decode("utf-8", "replace"), (err.decode("utf-8", "replace") + f"\n[timeout {timeout:.0f}s]"), \
            time.time() - t0


def group_alive(pgid):
    if not pgid:
        return False
    try:
        os.killpg(int(pgid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def proc_pgrp(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            s = f.read()
        return int(s[s.rindex(")") + 2:].split()[2])
    except (OSError, ValueError, IndexError):
        return None


def group_members(pgid):
    out = []
    try:
        names = os.listdir("/proc")
    except OSError:
        return out
    for n in names:
        if n.isdigit() and proc_pgrp(n) == int(pgid):
            out.append(int(n))
    return out


def member_has_launch(pids, launch):
    want = f"IM_LAUNCH={launch}".encode()
    for pid in pids:
        try:
            with open(f"/proc/{pid}/environ", "rb") as f:
                if want in f.read().split(b"\0"):
                    return True
        except OSError:
            continue
    return False


def killpg(pgid, sig):
    try:
        os.killpg(int(pgid), sig)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


# ====================================================================================================================
# config, arms, DAG
# ====================================================================================================================
def build_cfg(dry=False):
    work = Path(os.environ.get("IM_WORK", RUNS / "inhouse_rerun"))
    gpus = [int(g) for g in os.environ.get("IM_GPUS", "0,1,2,3").replace(",", " ").split()]
    return dict(repo=str(REPO), eb=str(EB), runs=str(RUNS), inhouse_out=str(RUNS / "inhouse"), ct_out=str(RUNS / "ctrate"),
                work=str(work), logs=str(work / "logs"), derived=os.environ.get("IM_DERIVED", DERIVED_DEFAULT),
                rate_dir=RATE_DIR,
                zfix=os.environ.get("INHOUSE_ZFIX_TABLE", str(RUNS / "inhouse_rerun/orientation/zfix.tsv")),
                gpus=gpus, dry=bool(dry))


def files(cfg):
    w = Path(cfg["work"])
    return dict(state=w / "state.json", heartbeat=w / "heartbeat.json", lock=w / "orchestrator.lock",
                pgid=w / "orchestrator.pgid", log=Path(cfg["logs"]) / "orchestrator.log")


def arm_modules():
    d = os.environ.get("IM_ARMS_DIR")
    base = Path(d) if d else HERE / "arms"
    return [p for p in sorted(base.glob("*.py")) if not p.name.startswith("_")]


def load_jobs(cfg, skip_modules=()):
    """-> (jobs, errors). Imports every arms/*.py (or IM_ARMS_DIR/*.py) and calls jobs(cfg)."""
    jobs, errors = [], []
    for p in arm_modules():
        if p.stem in skip_modules:
            continue
        try:
            if os.environ.get("IM_ARMS_DIR"):
                spec = importlib.util.spec_from_file_location(f"im_test_arms_{p.stem}", p)
                m = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(m)
            else:
                m = importlib.import_module(f"inhouse_rerun.arms.{p.stem}")
            if not hasattr(m, "jobs"):
                errors.append(f"{p}: no jobs(cfg)")
                continue
            J = list(m.jobs(dict(cfg)))
            add_module_est_hours(getattr(m, "EST_HOURS", None))
        except Exception as e:  # noqa: BLE001
            errors.append(f"{p}: {type(e).__name__}: {e}")
            continue
        for j in J:
            if not all(hasattr(j, a) for a in ("name", "cmd", "group", "deps", "gpu_gb", "exclusive", "done", "progress",
                                               "retries", "net", "cpu_heavy", "log", "note")):
                errors.append(f"{p}: {j!r} is not a jobspec.Job")
                continue
            j._module = p.stem
            jobs.append(j)
    return jobs, errors


def resolve(jobs, max_gpu_gib=None):
    """Validate the DAG. -> (byname, rdeps {name: [concrete deps]}, errors)."""
    errors = []
    byname = {}
    for j in jobs:
        if j.name in byname:
            errors.append(f"duplicate job name {j.name} ({byname[j.name]._module} and {j._module})")
        byname[j.name] = j
        if not re.fullmatch(r"[A-Za-z0-9_\-]+(\.[A-Za-z0-9_\-]+)+", j.name):
            errors.append(f"bad job name {j.name!r} (want dotted '<arm>.<stage>[.s<i>]')")
        if not j.group:
            errors.append(f"{j.name}: empty group")
        if not isinstance(j.cmd, str) or not j.cmd.strip():
            errors.append(f"{j.name}: empty cmd")
        if j.gpu_gb < 0 or j.retries < 0:
            errors.append(f"{j.name}: negative gpu_gb/retries")
        if max_gpu_gib and j.gpu_gb > max_gpu_gib:
            errors.append(f"{j.name}: gpu_gb {j.gpu_gb} exceeds a GPU ({max_gpu_gib:.1f} GiB)")
        if isinstance(j.deps, str):
            errors.append(f"{j.name}: deps must be a list")
    names = list(byname)
    rdeps = {}
    for j in jobs:                      # every job, duplicates included, so no dep error hides behind a duplicate
        out = []
        for d in (j.deps if not isinstance(j.deps, str) else [j.deps]):
            if d.endswith("*"):
                m = [n for n in names if n.startswith(d[:-1]) and n != j.name]
                if not m:
                    errors.append(f"{j.name}: dep prefix {d!r} matches no job")
                out += m
            elif d in byname:
                out.append(d)
            else:
                errors.append(f"{j.name}: dep {d!r} does not exist")
        rdeps[j.name] = sorted(set(out), key=natkey)
    # cycles (Kahn)
    indeg = {n: len(rdeps[n]) for n in byname}
    users = {n: [] for n in byname}
    for n, ds in rdeps.items():
        for d in ds:
            users[d].append(n)
    q = [n for n, k in indeg.items() if k == 0]
    seen = 0
    while q:
        n = q.pop()
        seen += 1
        for u in users[n]:
            indeg[u] -= 1
            if indeg[u] == 0:
                q.append(u)
    if seen != len(byname):
        cyc = sorted(n for n, k in indeg.items() if k > 0)
        errors.append(f"dependency cycle among {len(cyc)} jobs: {', '.join(cyc[:12])}{' ...' if len(cyc) > 12 else ''}")
    return byname, rdeps, errors


def parse_selection(argv):
    """['only', 'a', 'b', 'skip', 'c', '--flag'] -> (only, skip, flags)"""
    only, skip, flags, cur = [], [], [], None
    for a in argv:
        if a in ("only", "--only"):
            cur = only
        elif a in ("skip", "--skip"):
            cur = skip
        elif a.startswith("--"):
            flags.append(a)
        elif cur is None:
            raise SystemExit(f"unexpected argument {a!r} (use: only <group|glob>... / skip <group|glob>...)")
        else:
            cur += [x for x in a.split(",") if x]
    return only, skip, flags


def _match(j, tok):
    return j.group == tok or j._module == tok or fnmatch.fnmatchcase(j.name, tok) or j.name == tok


def select(byname, rdeps, only, skip):
    """-> (selected set, pulled-in deps, excluded set, unmatched tokens). only: matched + transitive deps (after-dep
    jobs do not pull their deps in); skip: matched + transitive dependents (after-dep jobs just lose those deps)."""
    unmatched = [t for t in only + skip if not any(_match(j, t) for j in byname.values())]
    users = {n: [] for n in byname}
    for n, ds in rdeps.items():
        for d in ds:
            users[d].append(n)
    if only:
        sel = {n for n, j in byname.items() if any(_match(j, t) for t in only)}
        stack, pulled = list(sel), set()
        while stack:
            n = stack.pop()
            if n in AFTER_DEP_JOBS:
                continue
            for d in rdeps[n]:
                if d not in sel:
                    sel.add(d)
                    pulled.add(d)
                    stack.append(d)
    else:
        sel, pulled = set(byname), set()
    if skip:
        drop = {n for n, j in byname.items() if any(_match(j, t) for t in skip)}
        stack = list(drop)
        while stack:
            n = stack.pop()
            for u in users[n]:
                if u not in drop and u not in AFTER_DEP_JOBS:
                    drop.add(u)
                    stack.append(u)
        sel -= drop
        pulled -= drop
    return sel, pulled, set(byname) - sel, unmatched


def priorities(byname, rdeps, sel):
    """critical path (hours) from a job to the end of the DAG, own estimate included."""
    users = {n: [] for n in sel}
    for n in sel:
        for d in rdeps[n]:
            if d in sel:
                users[d].append(n)
    # reverse topological order (DAG already validated acyclic)
    indeg = {n: len(users[n]) for n in sel}
    q = [n for n, k in indeg.items() if k == 0]
    memo = {}
    while q:
        n = q.pop()
        memo[n] = est_hours(byname[n]) + max((memo[u] for u in users[n]), default=0.0)
        for d in rdeps[n]:
            if d in indeg:
                indeg[d] -= 1
                if indeg[d] == 0:
                    q.append(d)
    # fail fast: smoke / dry-run gates first (a broken env or recipe should surface in the first hour, not after 14 h)
    return {n: memo.get(n, 0.0) + (FAIL_FAST_BONUS if re.search(FAIL_FAST_RE, n) else 0.0) for n in sel}


def load_dag(cfg, only=(), skip=()):
    """-> dict(byname, rdeps, sel, pulled, excluded, prio, errors)"""
    skip_mods = [t for t in skip if (HERE / "arms" / f"{t}.py").exists() or
                 (os.environ.get("IM_ARMS_DIR") and (Path(os.environ["IM_ARMS_DIR"]) / f"{t}.py").exists())]
    jobs, errors = load_jobs(cfg, skip_modules=())
    # a module that fails to import blocks the run unless it is skipped by name
    errors = [e for e in errors if not any(e.startswith(str(p)) and p.stem in skip_mods for p in arm_modules())]
    byname, rdeps, e2 = resolve(jobs, max_gpu_gib=None)
    errors += e2
    if e2:
        return dict(byname=byname, rdeps=rdeps, sel=set(), pulled=set(), excluded=set(), prio={}, errors=errors,
                    unmatched=[])
    sel, pulled, excluded, unmatched = select(byname, rdeps, list(only), list(skip))
    for n in sel:   # after-dep jobs keep only selected deps
        if n in AFTER_DEP_JOBS:
            rdeps[n] = [d for d in rdeps[n] if d in sel]
    for t in unmatched:
        errors.append(f"selection token {t!r} matches no group, module or job name")
    return dict(byname=byname, rdeps=rdeps, sel=sel, pulled=pulled, excluded=excluded,
                prio=priorities(byname, rdeps, sel), errors=errors, unmatched=unmatched)


# ====================================================================================================================
# environment of jobs and checks
# ====================================================================================================================
def base_env(cfg, net=False):
    env = dict(os.environ)
    for k in ("PYTHONPATH", "PYTHONHOME", "CUDA_VISIBLE_DEVICES", "GPU", "GPUS", "IM_JOB", "IM_ATTEMPT", "IM_LOG"):
        env.pop(k, None)
    env.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", CUDA_DEVICE_ORDER="PCI_BUS_ID",
               GIT_OPTIONAL_LOCKS="0", IM_WORK=str(cfg["work"]))
    if env.get("LANG", "C") in ("", "C", "POSIX"):
        env["LANG"] = "C.UTF-8"
    if env.get("LC_ALL") in ("C", "POSIX"):
        env["LC_ALL"] = "C.UTF-8"
    env.setdefault("OMP_NUM_THREADS", "16")
    env.setdefault("MKL_NUM_THREADS", "16")
    env["TMPDIR"] = str(Path(cfg["derived"]) / "tmp")
    # compiler caches that ignore XDG_CACHE_HOME default to ~ or /tmp on the nearly full root FS; keep them on the data disk
    cache = Path(cfg["work"]) / "cache"
    env.setdefault("XDG_CACHE_HOME", str(cache / "xdg"))
    env.setdefault("TRITON_CACHE_DIR", str(cache / "triton"))
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache / "torchinductor"))
    env.setdefault("CUDA_CACHE_PATH", str(cache / "nv_compute"))
    if net:
        for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
            env.pop(k, None)
    else:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    # safe.directory='*' appended to the caller's GIT_CONFIG_* (a broken/partial list is replaced)
    try:
        n = int(env.get("GIT_CONFIG_COUNT", "0") or 0)
    except ValueError:
        n = 0
    if any(f"GIT_CONFIG_KEY_{i}" not in env or f"GIT_CONFIG_VALUE_{i}" not in env for i in range(n)):
        for k in [k for k in env if k.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))]:
            env.pop(k)
        n = 0
    if not any(env.get(f"GIT_CONFIG_KEY_{i}") == "safe.directory" and env.get(f"GIT_CONFIG_VALUE_{i}") == "*"
               for i in range(n)):
        env[f"GIT_CONFIG_KEY_{n}"], env[f"GIT_CONFIG_VALUE_{n}"] = "safe.directory", "*"
        n += 1
    env["GIT_CONFIG_COUNT"] = str(n)
    return env


def check_env(cfg):
    env = base_env(cfg)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["TMPDIR"] = str(Path(cfg["work"]) / "tmp")    # done/progress checks read outputs only
    try:
        Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    except OSError:
        env["TMPDIR"] = os.environ.get("TMPDIR", "/tmp")
    return env


# ====================================================================================================================
# GPUs
# ====================================================================================================================
def gpu_snapshot():
    """-> ({index: dict(used, total, util, bus, free)}, apps [(index, pid, mib)] or None, error)"""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id,memory.used,memory.total,utilization.gpu,"
                            "memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as e:
        return {}, None, f"nvidia-smi: {e}"
    if r.returncode != 0:
        return {}, None, f"nvidia-smi rc={r.returncode}: {r.stderr.strip()[:200]}"
    gpus, bus2idx = {}, {}
    for line in r.stdout.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 5:
            continue
        try:
            i = int(p[0])
            gpus[i] = dict(bus=p[1], used=float(p[2]), total=float(p[3]),
                           util=float(p[4]) if p[4].replace(".", "", 1).isdigit() else None,
                           free=float(p[5]) if len(p) > 5 and p[5].replace(".", "", 1).isdigit() else None)
            bus2idx[p[1].lower()] = i
        except ValueError:
            continue
    apps = None
    try:
        r2 = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,used_memory",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        if r2.returncode == 0:
            apps = []
            for line in r2.stdout.strip().splitlines():
                p = [x.strip() for x in line.split(",")]
                if len(p) >= 3 and p[0].lower() in bus2idx:
                    try:
                        apps.append((bus2idx[p[0].lower()], int(p[1]), float(p[2])))
                    except ValueError:
                        pass
    except (OSError, subprocess.TimeoutExpired):
        apps = None
    return gpus, apps, None


# ====================================================================================================================
# the scheduler
# ====================================================================================================================
class Orchestrator:
    def __init__(self, cfg, dag, only, skip):
        self.cfg, self.dag = cfg, dag
        self.f = files(cfg)
        self.J = dag["byname"]
        self.sel = sorted(dag["sel"], key=natkey)
        self.rdeps, self.prio = dag["rdeps"], dag["prio"]
        self.users = {n: [] for n in self.sel}
        for n in self.sel:
            for d in self.rdeps[n]:
                if d in self.users:
                    self.users[d].append(n)
        self.launch = time.strftime("L%Y%m%d-%H%M%S") + f"-{os.getpid()}"
        self.only, self.skip = list(only), list(skip)
        self.procs, self.fh = {}, {}
        self.pool = cf.ThreadPoolExecutor(max_workers=8)
        self.futs = {}                 # name -> (kind, future)
        self.prog_futs = {}
        self.last_start = {}           # gpu -> ts
        self.leftovers = []            # (pgid, kill_at)
        self.stop_req = False
        self.lock = threading.RLock()
        self.gpu = {}                  # last snapshot
        self.gpu_err = None
        self.loop_ts = time.time()
        self.last_note, self.last_note_ts = "", 0.0
        self.last_prog = 0.0
        self.mapping_ok = False        # an nvidia-smi compute app has mapped to one of our process groups this launch
        self.end_reason = None         # why the loop ended (heartbeat 'finished'; status shows it)
        self.dirty = True
        try:
            self.zfix_sha = sha256(cfg["zfix"])
        except OSError:
            self.zfix_sha = None
        prev = read_json(self.f["state"]) or {}
        prevj = prev.get("jobs", {})
        self.S = {}
        for n in self.sel:
            j = self.J[n]
            p = prevj.get(n, {})
            self.S[n] = dict(
                name=n, group=j.group, state="waiting", tries=0, rc=None, gpu=None, pgid=None, start=None, end=None,
                started_ts=None, gpu_gb=j.gpu_gb, exclusive=j.exclusive, cpu_heavy=j.cpu_heavy, net=j.net,
                retries=j.retries, deps=list(j.deps), log=j.log or str(Path(cfg["logs"]) / f"{n}.log"),
                progress_cmd=j.progress, progress=p.get("progress"), progress_ts=p.get("progress_ts"),
                note=j.note, reason="", via=None, next_ts=None, peak_mib=p.get("peak_mib"),
                prev_state=p.get("state"), attempts=p.get("attempts", [])[-6:])
        self.excluded = sorted(dag["excluded"], key=natkey)

    # ------------------------------------------------------------------ persistence
    def save(self, force=False):
        if not (self.dirty or force):
            return
        with self.lock:
            st = dict(launch=self.launch, started=self.started_iso, updated=now_iso(), pid=os.getpid(),
                      pgid=os.getpgid(0), host=socket.gethostname(), pidns=pidns(), only=self.only, skip=self.skip,
                      zfix=self.cfg["zfix"], zfix_sha256=self.zfix_sha, cfg=self.cfg, gpus=self.cfg["gpus"],
                      excluded=self.excluded, finished=self.finished, stopped=self.stop_req, end_reason=self.end_reason,
                      jobs={n: self.S[n] for n in self.sel})
            atomic_json(self.f["state"], st)
            self.dirty = False

    def heartbeat_loop(self):
        while not self.hb_stop.is_set():
            self.write_heartbeat()
            self.hb_stop.wait(HEARTBEAT_S)

    def write_heartbeat(self, final=None):
        with self.lock:
            hb = dict(ts=time.time(), iso=now_iso(), pid=os.getpid(), pgid=os.getpgid(0), host=socket.gethostname(),
                      pidns=pidns(), launch=self.launch, loop_ts=self.loop_ts, finished=final,
                      running=[n for n in self.sel if self.S[n]["state"] == "running"],
                      gpu={str(g): v for g, v in self.gpu.items()}, gpu_err=self.gpu_err)
        try:
            atomic_json(self.f["heartbeat"], hb)
        except OSError as e:
            log(f"WARNING heartbeat write failed: {e}")

    def set(self, n, **kw):
        with self.lock:
            self.S[n].update(kw)
            self.dirty = True

    # ------------------------------------------------------------------ job processes
    def job_env(self, n, gpu):
        j, s = self.J[n], self.S[n]
        env = base_env(self.cfg, net=j.net)
        env.update(IM_JOB=n, IM_LAUNCH=self.launch, IM_ATTEMPT=str(s["tries"]), IM_LOG=s["log"])
        if j.exclusive:
            csvg = ",".join(str(g) for g in self.cfg["gpus"])
            env.update(CUDA_VISIBLE_DEVICES=csvg, GPUS=csvg, GPU=str(self.cfg["gpus"][0]))
        elif j.gpu_gb > 0:
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), GPU=str(gpu))
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""
        return env

    def start_job(self, n, gpu):
        j, s = self.J[n], self.S[n]
        s["tries"] += 1
        Path(s["log"]).parent.mkdir(parents=True, exist_ok=True)
        fh = open(s["log"], "ab")
        where = "all GPUs " + ",".join(map(str, self.cfg["gpus"])) if j.exclusive else (f"gpu {gpu}" if j.gpu_gb else "cpu")
        c = j.cmd.strip()
        c = c if len(c) <= 6000 else c[:6000] + " ..."
        fh.write((f"\n===== {now_iso()} {n} attempt {s['tries']}/{j.retries + 1} on {where} (launch {self.launch})\n"
                  + "".join(f"===== | {ln}\n" for ln in c.splitlines())).encode())
        fh.flush()
        try:
            p = subprocess.Popen(["bash", "-c", j.cmd], cwd=self.cfg["repo"], env=self.job_env(n, gpu), stdout=fh,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        except OSError as e:
            fh.write(f"===== could not start: {e}\n".encode())
            fh.close()
            self.finish(n, 127, ok=False, why=f"could not start: {e}")
            return
        self.procs[n], self.fh[n] = p, fh
        self.set(n, state="running", gpu=("all" if j.exclusive else gpu if j.gpu_gb else None), pgid=p.pid, pid=p.pid,
                 start=now_iso(), started_ts=time.time(), end=None, rc=None, reason="", peak_mib=None)
        if j.gpu_gb and not j.exclusive:
            self.last_start[gpu] = time.time()
        log(f"start  {n} [{where}{f', {j.gpu_gb:g} GiB' if j.gpu_gb else ''}] attempt {s['tries']}/{j.retries + 1} "
            f"pgid {p.pid}")

    def finish(self, n, rc, ok, why=""):
        j, s = self.J[n], self.S[n]
        dur = time.time() - (s["started_ts"] or time.time())
        att = dict(start=s["start"], end=now_iso(), rc=rc, gpu=s["gpu"], ok=ok, secs=round(dur), launch=self.launch)
        s["attempts"] = (s["attempts"] + [att])[-6:]
        if n in self.fh:
            try:
                verdict = "OK" if ok else ("STOPPED" if self.stop_req else "FAILED")
                self.fh[n].write(f"===== {now_iso()} exit rc={rc} after {fmt_dur(dur)}: "
                                 f"{verdict}{(' - ' + why) if why else ''}\n".encode())
                self.fh[n].close()
            except OSError:
                pass
            del self.fh[n]
        if ok:
            self.set(n, state="done", rc=rc, end=now_iso(), via="run", reason=why)
            log(f"done   {n} (rc={rc}, {fmt_dur(dur)}){(' - ' + why) if why else ''}")
        elif self.stop_req:
            self.set(n, state="stopped", rc=rc, end=now_iso(), reason="stopped by user")
            log(f"stopped {n}")
        elif s["tries"] <= j.retries:
            self.set(n, state="retry_wait", rc=rc, end=now_iso(), next_ts=time.time() + RETRY_DELAY_S,
                     reason=f"attempt {s['tries']} failed (rc={rc}{', ' + why if why else ''}); retry in "
                            f"{RETRY_DELAY_S:.0f}s")
            log(f"retry  {n} (rc={rc}{', ' + why if why else ''}) -> attempt {s['tries'] + 1} in {RETRY_DELAY_S:.0f}s")
        else:
            self.set(n, state="failed", rc=rc, end=now_iso(),
                     reason=f"failed after {s['tries']} attempt(s) (rc={rc}{', ' + why if why else ''})")
            log(f"FAILED {n} (rc={rc}{', ' + why if why else ''}) -> {s['log']}")
            self.block_downstream(n)
        pg = s.get("pgid")
        if pg and group_alive(pg):            # leftovers (e.g. servers) of a finished job
            killpg(pg, signal.SIGTERM)
            self.leftovers.append((pg, time.time() + LEFTOVER_GRACE_S))
            log(f"note   {n}: terminated leftover processes of process group {pg}")

    def block_downstream(self, n):
        stack = list(self.users.get(n, []))
        while stack:
            u = stack.pop()
            if u in AFTER_DEP_JOBS:
                continue
            if self.S[u]["state"] in ("waiting", "checking", "ready", "retry_wait", "stopped"):
                self.set(u, state="blocked", reason=f"upstream {n} {self.S[n]['state']}")
                log(f"block  {u} (upstream {n} {self.S[n]['state']})")
                stack += self.users.get(u, [])

    # ------------------------------------------------------------------ done / progress checks (thread pool)
    def submit_check(self, n, kind, rc=None):
        cmd = self.J[n].done
        env = check_env(self.cfg)
        fut = self.pool.submit(run_cmd, cmd, env, self.cfg["repo"], DONE_TIMEOUT_S)
        self.futs[n] = (kind, fut, rc)

    def collect_checks(self):
        for n, (kind, fut, rc) in list(self.futs.items()):
            if not fut.done():
                continue
            del self.futs[n]
            try:
                crc, out, err, secs = fut.result()
            except Exception as e:  # noqa: BLE001
                crc, out, err, secs = 1, "", str(e), 0
            passed = crc == 0
            if self.stop_req:
                if self.S[n]["state"] in ("checking", "verifying"):
                    self.set(n, state="stopped" if kind == "verify" else "waiting")
                continue
            if kind == "pre":
                if passed:
                    self.set(n, state="done", via="check", end=now_iso(), reason="done check passed (not run)")
                    log(f"skip   {n} (done check passed, {secs:.1f}s)")
                else:
                    why = "done check timed out" if crc == 124 else "not done"
                    self.set(n, state="ready", reason=why)
            else:   # verify after the job exited
                if passed:
                    self.finish(n, rc, ok=True, why="" if rc == 0 else f"exit {rc} but done check passes")
                else:
                    e = (err.strip().splitlines() or [""])[-1][:160]
                    why = ("exit 0 but done check fails" if rc == 0 else "done check fails") + (f": {e}" if e else "")
                    self.finish(n, rc, ok=False, why=why)

    def refresh_progress(self):
        if time.time() - self.last_prog >= PROGRESS_EVERY_S:
            self.last_prog = time.time()
            env = check_env(self.cfg)
            for n in self.sel:
                s = self.S[n]
                if s["state"] == "running" and s["progress_cmd"] and n not in self.prog_futs:
                    self.prog_futs[n] = self.pool.submit(run_cmd, s["progress_cmd"], env, self.cfg["repo"],
                                                         PROGRESS_TIMEOUT_S)
        for n, fut in list(self.prog_futs.items()):
            if fut.done():
                del self.prog_futs[n]
                try:
                    rc, out, err, _ = fut.result()
                    line = (out.strip().splitlines() or [""])[-1][:80]
                    if line:
                        self.set(n, progress=line, progress_ts=now_iso())
                except Exception:  # noqa: BLE001
                    pass

    # ------------------------------------------------------------------ state transitions
    def promote(self):
        now = time.time()
        for n in self.sel:
            s = self.S[n]
            st = s["state"]
            if st == "retry_wait" and now >= (s["next_ts"] or 0):
                self.set(n, state="ready", next_ts=None, reason="retry")
            if st != "waiting":
                continue
            ds = self.rdeps[n]
            if n in AFTER_DEP_JOBS:
                if not all(self.S[d]["state"] in TERMINAL for d in ds):
                    continue
            else:
                bad = [d for d in ds if self.S[d]["state"] in ("failed", "blocked")]
                if bad:
                    self.set(n, state="blocked", reason=f"upstream {bad[0]} {self.S[bad[0]]['state']}")
                    log(f"block  {n} (upstream {bad[0]} {self.S[bad[0]]['state']})")
                    continue
                if not all(self.S[d]["state"] == "done" for d in ds):
                    continue
            if self.J[n].done:
                self.set(n, state="checking", reason="evaluating done check")
                self.submit_check(n, "pre")
            else:
                self.set(n, state="ready", reason="")

    def reap(self):
        for n, p in list(self.procs.items()):
            rc = p.poll()
            if rc is None:
                continue
            del self.procs[n]
            if self.stop_req:
                self.finish(n, rc, ok=False, why="stopped")
                continue
            if self.J[n].done:
                self.set(n, state="verifying", rc=rc, reason=f"exited rc={rc}; running done check")
                self.submit_check(n, "verify", rc=rc)
            else:
                self.finish(n, rc, ok=(rc == 0))
        for pg, t in list(self.leftovers):
            if not group_alive(pg):
                self.leftovers.remove((pg, t))
            elif time.time() > t:
                self._kill_leftover(pg)
                self.leftovers.remove((pg, t))

    def _kill_leftover(self, pg):
        """SIGKILL a finished job's leftover group, but only while a member still carries this launch's IM_LAUNCH (the
        pgid could have been reused once the group emptied)."""
        if member_has_launch(group_members(pg), self.launch):
            killpg(pg, signal.SIGKILL)
            log(f"note   SIGKILL leftover process group {pg}")

    def drain_leftovers(self, grace=None):
        """at exit: leftovers of finished jobs got SIGTERM in finish(); give them `grace` s, then SIGKILL (else a
        server that ignores SIGTERM keeps its GPU memory after the orchestrator is gone)."""
        t_end = time.time() + (LEFTOVER_GRACE_S if grace is None else grace)
        while self.leftovers and time.time() < t_end:
            self.leftovers = [(pg, t) for pg, t in self.leftovers if group_alive(pg)]
            if self.leftovers:
                time.sleep(0.5)
        for pg, _ in self.leftovers:
            if group_alive(pg):
                self._kill_leftover(pg)
        self.leftovers = []

    # ------------------------------------------------------------------ GPU accounting
    def effective_free(self, gpus, apps):
        """-> {gpu: MiB} free for a new job on each launcher GPU (None if unknown); also records measured use."""
        meas = {}                                  # name -> MiB
        pg2n = {self.S[n]["pgid"]: n for n in self.procs if self.S[n]["pgid"]}
        if apps is not None:
            for g, pid, mib in apps:
                n = pg2n.get(proc_pgrp(pid))
                if n is not None:
                    meas[n] = meas.get(n, 0.0) + mib
        for n, m in meas.items():
            if m > (self.S[n]["peak_mib"] or 0):
                self.S[n]["peak_mib"] = m
        # The pid -> process-group mapping is a property of the host (same PID namespace as nvidia-smi), not of one GPU:
        # once any compute app mapped to one of our groups it works for every GPU. Deciding per GPU ("nothing of ours
        # mapped here and a job here is > MAPPING_GRACE_S old") misfires for a lone job that has not allocated yet or
        # has already released its memory (final CPU check) and then under-counts foreign use by that job's reservation.
        if meas:
            self.mapping_ok = True
        mapping_ok = getattr(self, "mapping_ok", False)
        eff = {}
        now = time.time()
        old = any(now - (self.S[n]["started_ts"] or now) > MAPPING_GRACE_S for n in self.procs
                  if self.J[n].gpu_gb > 0 and not self.J[n].exclusive)
        for g in self.cfg["gpus"]:
            if g not in gpus:
                eff[g] = None
                continue
            used, total = gpus[g]["used"], gpus[g]["total"]
            ours = [n for n in self.procs if self.S[n]["gpu"] == g and not self.J[n].exclusive]
            need = {n: self.J[n].gpu_gb * 1024 for n in ours}
            m_tot = sum(meas.get(n, 0.0) for n in ours)
            broken = apps is None or (not mapping_ok and old)
            if broken:      # no per-process attribution (other PID namespace / no compute-app query): reservations
                foreign = max(0.0, used - sum(need.values()))
                res = sum(need.values())
            else:           # exact: what our groups hold now is ours, the rest is foreign; ours count at >= peak
                foreign = max(0.0, used - m_tot)
                res = sum(max(need[n], meas.get(n, 0.0), self.S[n]["peak_mib"] or 0.0) for n in ours)
            eff[g] = total - foreign - res - GPU_MARGIN_MIB
        return eff

    # ------------------------------------------------------------------ placement
    def schedule(self):
        gpus, apps, err = gpu_snapshot()
        with self.lock:
            self.gpu = {g: dict(used=v["used"], total=v["total"], util=v["util"]) for g, v in gpus.items()}
            self.gpu_err = err
        eff = self.effective_free(gpus, apps)
        ready = sorted((n for n in self.sel if self.S[n]["state"] == "ready"),
                       key=lambda n: (-self.prio.get(n, 0), natkey(n)))
        if not ready:
            return []
        running = [n for n in self.procs]
        excl_running = any(self.J[n].exclusive for n in running)
        gpu_running = [n for n in running if self.J[n].gpu_gb > 0 and not self.J[n].exclusive]
        n_cpu = sum(1 for n in running if not self.J[n].gpu_gb and not self.J[n].exclusive)
        n_heavy = sum(1 for n in running if self.J[n].cpu_heavy)
        n_net = sum(1 for n in running if self.J[n].net)
        # GPU work that is about to start (ready, retry pending, done check pending) keeps priority over exclusive jobs
        ready_gpu = [n for n in self.sel if self.S[n]["state"] in ("ready", "retry_wait", "checking")
                     and self.J[n].gpu_gb > 0 and not self.J[n].exclusive]
        notes = []
        now = time.time()
        for n in ready:
            if self.stop_req:
                break
            j = self.J[n]
            why = None
            if j.exclusive:
                if excl_running:
                    why = "another exclusive job runs"
                elif gpu_running:
                    why = f"exclusive: waits for {len(gpu_running)} GPU job(s) of this launcher"
                elif ready_gpu:
                    why = f"exclusive: {len(ready_gpu)} GPU job(s) ready first"
                elif err or any(g not in gpus for g in self.cfg["gpus"]):
                    why = f"exclusive: GPU state unknown ({err or 'GPU missing'})"
                else:
                    def avail(g):      # what the stage's own checks see: nvidia-smi memory.free (when reported)
                        a = gpus[g]["total"] - gpus[g]["used"]
                        return min(a, gpus[g]["free"]) if gpus[g].get("free") is not None else a
                    need = (j.gpu_gb * 1024 + EXCL_MARGIN_MIB) if j.gpu_gb else None
                    short = [g for g in self.cfg["gpus"] if avail(g) < (need if need else gpus[g]["total"] - 3072)]
                    if short:
                        why = (f"exclusive: needs {j.gpu_gb:g}+{EXCL_MARGIN_MIB / 1024:g} GiB free on every GPU; GPU(s) "
                               f"{short} have " + ", ".join(f"{avail(g) / 1024:.0f}" for g in short) + " GiB")
                if why is None:
                    self.start_job(n, None)
                    excl_running = True
                    continue
            elif j.gpu_gb > 0:
                biggest = max((gpus[g]["total"] for g in self.cfg["gpus"] if g in gpus), default=None)
                if excl_running:
                    why = "an exclusive job holds all GPUs"
                elif err:
                    why = f"GPU state unknown ({err})"
                elif biggest is not None and j.gpu_gb * 1024 > biggest - GPU_MARGIN_MIB:
                    self.set(n, state="failed", reason=f"gpu_gb {j.gpu_gb:g} exceeds every GPU "
                                                       f"({biggest / 1024:.1f} GiB)")
                    log(f"FAILED {n}: gpu_gb {j.gpu_gb:g} exceeds every GPU")
                    self.block_downstream(n)
                    continue
                else:
                    need = j.gpu_gb * 1024
                    fits = [(eff[g], g) for g in self.cfg["gpus"] if eff.get(g) is not None and eff[g] >= need]
                    ok = [(f, g) for f, g in fits if now - self.last_start.get(g, 0) >= STAGGER_S]
                    if ok:
                        f, g = max(ok, key=lambda x: (x[0], -x[1]))
                        self.start_job(n, g)
                        eff[g] -= need
                        gpu_running.append(n)
                        continue
                    if fits:
                        why = "stagger: GPU(s) " + ",".join(str(g) for _, g in fits) + " started a job < " \
                              f"{STAGGER_S:.0f}s ago"
                    else:
                        best = max(((v, g) for g, v in eff.items() if v is not None), default=(None, None))
                        why = (f"GPU memory: needs {j.gpu_gb:g} GiB, best effective free "
                               + (f"{best[0] / 1024:.1f} GiB on GPU {best[1]}" if best[0] is not None else "unknown"))
            else:
                if j.cpu_heavy and n_heavy >= MAX_CPU_HEAVY:
                    why = f"cpu_heavy cap ({MAX_CPU_HEAVY})"
                elif n_cpu >= MAX_CPU:
                    why = f"CPU job cap ({MAX_CPU})"
                elif j.net and n_net >= MAX_NET:
                    why = f"net job cap ({MAX_NET})"
                else:
                    self.start_job(n, None)
                    n_cpu += 1
                    n_heavy += int(j.cpu_heavy)
                    n_net += int(j.net)
                    continue
            if why and self.S[n]["reason"] != why:
                self.set(n, reason=why)
            if why:
                notes.append(f"{n}: {why}")
        return notes

    # ------------------------------------------------------------------ main loop
    def run(self):
        self.started_iso = now_iso()
        self.finished = None
        Path(self.cfg["logs"]).mkdir(parents=True, exist_ok=True)
        self.lockfh = open(self.f["lock"], "a+")
        try:
            fcntl.flock(self.lockfh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            log("another orchestrator holds the lock; exiting")
            return 3
        orph = orphans(self.cfg)
        if orph:
            log(f"REFUSING to start: {len(orph)} job process group(s) of the previous launch are still alive "
                f"({', '.join(f'{n}:{pg}' for n, pg in orph[:6])}); run `run.sh stop` first")
            return 3
        self.lockfh.seek(0)
        self.lockfh.truncate()
        self.lockfh.write(f"{os.getpid()} {self.launch}\n")
        self.lockfh.flush()
        if os.getpgid(0) != os.getpid():
            try:
                os.setsid()
            except OSError:
                pass
        self.f["pgid"].write_text(f"{os.getpgid(0)}\n")
        prev = self.f["state"]
        if prev.exists():
            shutil.copy2(prev, prev.with_name("state.prev.json"))
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, self._on_signal)
        d = Path(self.cfg["derived"])
        try:
            if not d.exists():
                os.makedirs(d, mode=0o770)
                os.chmod(d, 0o770)
                log(f"created {d} (mode 0770)")
            (d / "tmp").mkdir(mode=0o770, exist_ok=True)
            os.chmod(d / "tmp", 0o770)
        except OSError as e:
            log(f"WARNING cannot prepare derived dir {d}: {e} (in-house jobs writing there will fail)")
        (Path(self.cfg["work"]) / "tmp").mkdir(parents=True, exist_ok=True)
        log(f"launch {self.launch}: {len(self.sel)} jobs selected ({len(self.excluded)} excluded), GPUs "
            f"{self.cfg['gpus']}, pgid {os.getpgid(0)}, pidns {pidns()}, only={self.only} skip={self.skip}, "
            f"zfix sha256 {str(self.zfix_sha)[:12]}")
        self.hb_stop = threading.Event()
        threading.Thread(target=self.heartbeat_loop, daemon=True).start()
        self.save(force=True)
        rc, errs = 0, 0
        try:
            while True:
                self.loop_ts = time.time()
                if self.stop_req:
                    self.shutdown()
                    break
                busy_checks, all_done = False, False
                try:
                    self.reap()
                    self.collect_checks()
                    self.promote()
                    notes = self.schedule()
                    self.refresh_progress()
                    note = "; ".join(notes[:4]) + (f"; +{len(notes) - 4} more" if len(notes) > 4 else "")
                    if note and note != self.last_note and time.time() - self.last_note_ts > 300:
                        log(f"wait   {note}")
                        self.last_note, self.last_note_ts = note, time.time()
                    busy_checks = bool(self.futs)
                    self.save()
                    all_done = (all(self.S[n]["state"] in TERMINAL for n in self.sel) and not self.procs
                                and not self.futs)
                    errs = 0
                except Exception as e:  # noqa: BLE001  (transient: disk full, NFS hiccup, ...) -> retry the loop
                    import traceback
                    errs += 1
                    log(f"ERROR in scheduler loop ({errs}/20): {type(e).__name__}: {e}\n{traceback.format_exc()}")
                    if errs >= 20:
                        log("20 consecutive scheduler errors: stopping all jobs (start resumes)")
                        self.end_reason = (f"FAILED: stopped after 20 consecutive scheduler errors ({type(e).__name__}: "
                                           f"{str(e)[:120]}; see logs/orchestrator.log)")
                        self.stop_req = True
                        rc = 1
                        continue
                if all_done:
                    c = {k: sum(self.S[n]["state"] == k for n in self.sel) for k in TERMINAL}
                    self.finished = now_iso()
                    self.end_reason = f"all finished: done={c['done']} failed={c['failed']} blocked={c['blocked']}"
                    log(f"ALL FINISHED: done={c['done']} failed={c['failed']} blocked={c['blocked']}")
                    for n in self.sel:
                        if self.S[n]["state"] == "failed":
                            log(f"  failed  {n}: {self.S[n]['reason']} -> {self.S[n]['log']}")
                    self.save(force=True)
                    break
                time.sleep(min(1.0, POLL_S) if busy_checks else POLL_S)    # done-check cascades resolve quickly
        except BaseException as e:  # noqa: BLE001  (bug outside the guarded body): never leave untracked jobs
            import traceback
            log(f"ORCHESTRATOR CRASH: {type(e).__name__}: {e}\n{traceback.format_exc()}")
            self.end_reason = f"CRASHED: {type(e).__name__}: {str(e)[:160]} (see logs/orchestrator.log; jobs stopped)"
            self.stop_req = True
            try:
                self.shutdown()
            except Exception:  # noqa: BLE001
                for n in list(self.procs):
                    killpg(self.S[n]["pgid"], signal.SIGKILL)
            rc = 1
        finally:
            self.hb_stop.set()
            try:
                self.drain_leftovers()
            except Exception:  # noqa: BLE001
                pass
            try:
                self.write_heartbeat(final=self.end_reason or ("stopped" if self.stop_req else "exited"))
                self.save(force=True)
            except Exception:  # noqa: BLE001
                pass
            self.pool.shutdown(wait=False, cancel_futures=True)
        return rc

    def _on_signal(self, signum, frame):
        if not self.stop_req:
            log(f"signal {signum}: stopping (jobs -> stopped; start resumes)")
            if self.end_reason is None:
                self.end_reason = f"stopped (signal {signum}, e.g. run.sh stop); start resumes"
        self.stop_req = True

    def shutdown(self):
        live = {n: p for n, p in self.procs.items() if p.poll() is None}
        log(f"stop: terminating {len(live)} running job(s): {', '.join(sorted(live, key=natkey)) or '-'}")
        for n in list(self.procs):
            killpg(self.S[n]["pgid"], signal.SIGTERM)
        t_end = time.time() + STOP_GRACE_S
        while time.time() < t_end and any(p.poll() is None for p in self.procs.values()):
            time.sleep(0.5)
        for n in list(self.procs):
            pg = self.S[n]["pgid"]
            if group_alive(pg):
                killpg(pg, signal.SIGKILL)
                log(f"stop: SIGKILL process group {pg} ({n})")
        for n, p in list(self.procs.items()):
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            self.finish(n, p.returncode, ok=False, why="stopped")
            self.procs.pop(n, None)
        for n in self.sel:
            if self.S[n]["state"] in ("checking", "verifying"):
                self.set(n, state="stopped" if self.S[n]["state"] == "verifying" else "waiting")
            if self.S[n]["state"] == "running":
                self.set(n, state="stopped")
        self.save(force=True)
        log("stop: done; `run.sh start` resumes (done checks skip finished work)")


# ====================================================================================================================
# liveness, stop, status
# ====================================================================================================================
def lock_held(cfg):
    p = files(cfg)["lock"]
    if not p.exists():
        return False
    try:
        with open(p, "a+") as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return True
            fcntl.flock(fh, fcntl.LOCK_UN)
            return False
    except OSError:
        return False


def heartbeat_age(cfg):
    hb = read_json(files(cfg)["heartbeat"])
    if not hb:
        return None, None
    return time.time() - float(hb.get("ts", 0)), hb


def is_alive(cfg):
    age, hb = heartbeat_age(cfg)
    fresh = age is not None and age < STALE_S and not (hb or {}).get("finished")
    return lock_held(cfg) or fresh


def orphans(cfg):
    """job process groups of an earlier launch that are still alive (orchestrator crashed / killed without stop).
    Starting again would run those shards twice -> refuse until `run.sh stop` cleaned them up."""
    st = read_json(files(cfg)["state"]) or {}
    launch = st.get("launch")
    out = []
    for n, s in (st.get("jobs") or {}).items():
        pg = s.get("pgid")
        if pg and s.get("state") in ("running", "verifying", "stopped") and group_alive(pg):
            mem = group_members(pg)
            if mem and member_has_launch(mem, launch):
                out.append((n, pg))
    return out


def cmd_alive(cfg, flags):
    """no flag: exit 0 if an orchestrator holds the lock or its heartbeat is fresh. --wait=S: wait up to S seconds for
    a NEW orchestrator (lock held + heartbeat younger than 10 s)."""
    wait = None
    for f in flags:
        if f.startswith("--wait="):
            wait = float(f.split("=", 1)[1])
    if wait is None:
        return 0 if is_alive(cfg) else 1
    t_end = time.time() + wait
    while time.time() < t_end:
        age, hb = heartbeat_age(cfg)
        if lock_held(cfg) and age is not None and age < 10 and not hb.get("finished"):
            return 0
        time.sleep(0.5)
    return 1


def cmd_stop(cfg):
    f = files(cfg)
    age, hb = heartbeat_age(cfg)
    st = read_json(f["state"]) or {}
    my_ns = pidns()
    rec_ns = (hb or {}).get("pidns") or st.get("pidns")
    if rec_ns and rec_ns != my_ns:
        print(f"WARNING: the launcher ran in PID namespace {rec_ns}, this shell is in {my_ns}: its processes may be "
              "invisible from here. Run stop from the shell (host) that started it.")
    if lock_held(cfg):
        pid = int((hb or {}).get("pid") or st.get("pid") or 0)
        try:
            pid = pid or int(f["pgid"].read_text().split()[0])
        except (OSError, ValueError, IndexError):
            pass
        if pid:
            print(f"stopping orchestrator pid {pid} (it terminates its jobs, up to {STOP_GRACE_S:.0f}s grace) ...")
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                print(f"  ERROR: the lock is held but pid {pid} is not visible from this shell (other PID namespace / "
                      f"host {(hb or {}).get('host')}?). Run `run.sh stop` from the shell that started it.")
                return 1
            except PermissionError:
                print("  ERROR: not allowed to signal the orchestrator (started from another account?)")
                return 1
            t_end = time.time() + STOP_GRACE_S + 60
            while time.time() < t_end and lock_held(cfg):
                time.sleep(1)
            if lock_held(cfg):
                pg = int((hb or {}).get("pgid") or pid)
                print(f"  orchestrator still holds the lock: SIGKILL its process group {pg}")
                killpg(pg, signal.SIGKILL)
                time.sleep(2)
    else:
        print("orchestrator is not running (no lock holder); cleaning up recorded job process groups")
    # whatever is left (orchestrator crashed / killed): recorded groups, verified by IM_LAUNCH in a member's environment
    st = read_json(f["state"]) or {}
    launch = st.get("launch")
    jobs = st.get("jobs", {})
    killed, changed = [], False
    cand = {n: s for n, s in jobs.items() if s.get("pgid") and s.get("state") in ("running", "verifying", "stopped")}
    for n, s in cand.items():
        pg = int(s["pgid"])
        mem = group_members(pg)
        if not mem:
            if group_alive(pg):
                print(f"  {n}: process group {pg} exists but its members are not visible (other PID namespace?) - "
                      "not killed")
            continue
        if not member_has_launch(mem, launch):
            print(f"  {n}: process group {pg} is alive but not from launch {launch} (pid reuse?) - not killed")
            continue
        killpg(pg, signal.SIGTERM)
        killed.append((n, pg))
    if killed:
        print(f"  SIGTERM to {len(killed)} leftover job group(s): " + ", ".join(f"{n}({pg})" for n, pg in killed))
        t_end = time.time() + 30
        while time.time() < t_end and any(group_alive(pg) for _, pg in killed):
            time.sleep(1)
        for n, pg in killed:
            if group_alive(pg) and member_has_launch(group_members(pg), launch):
                killpg(pg, signal.SIGKILL)
                print(f"  SIGKILL {n} ({pg})")
    if not lock_held(cfg):
        for n, s in jobs.items():
            if s.get("state") in ("running", "verifying", "checking"):
                s["state"] = "stopped" if s["state"] != "checking" else "waiting"
                s["reason"] = "stopped by run.sh stop"
                changed = True
        if changed or st:
            st["stopped"] = True
            st["updated"] = now_iso()
            atomic_json(f["state"], st)
        if hb and not hb.get("finished"):
            hb["finished"] = ("DIED without cleanup (killed / host crash?); `run.sh stop` cleaned up its jobs at "
                              f"{now_iso()}; start resumes")
            atomic_json(f["heartbeat"], hb)
    left = [n for n, s in jobs.items() if s.get("pgid") and group_alive(s["pgid"]) and
            member_has_launch(group_members(s["pgid"]), launch)]
    if left:
        print("STILL ALIVE: " + ", ".join(left))
        return 1
    print("stopped: no process of this launcher is left; `bash run.sh start` resumes")
    return 0


def _results_status(cfg):
    p = Path(cfg["work"]) / "RESULTS.md"
    if not p.exists():
        return p, []
    lines, on = [], False
    for ln in p.read_text(errors="replace").splitlines():
        if ln.startswith("## "):
            if on:
                break
            on = ln.strip() == "## Status"
        elif on:
            lines.append(ln)
    return p, [ln for ln in lines if ln.strip()][:40]


def cmd_status(cfg, flags):
    f = files(cfg)
    st = read_json(f["state"])
    age, hb = heartbeat_age(cfg)
    held = lock_held(cfg)
    print(f"== inhouse_rerun launcher   ({now_iso()}; state {f['state']})")
    if hb is None:
        print("orchestrator: never started (no heartbeat)")
    elif hb.get("finished"):
        print(f"orchestrator: NOT RUNNING - ended ({hb['finished']}) at {hb.get('iso')}")
    elif age < STALE_S:
        la = time.time() - float(hb.get("loop_ts") or hb["ts"])
        print(f"orchestrator: ALIVE  heartbeat {age:.0f}s ago, pid {hb.get('pid')} pgid {hb.get('pgid')} on "
              f"{hb.get('host')}, launch {hb.get('launch')}" + (f"  (WARNING: scheduler loop silent for {fmt_dur(la)})"
                                                                 if la > max(300, 10 * POLL_S) else ""))
    else:
        print(f"orchestrator: DEAD?  last heartbeat {fmt_dur(age)} ago (pid {hb.get('pid')} on {hb.get('host')})"
              + ("; lock still held" if held else "; lock free") + " -> `run.sh stop` cleans up, `run.sh start` resumes")
    if not st:
        print("no state.json yet")
        return 0
    print(f"launch {st.get('launch')} started {st.get('started')}  only={st.get('only') or '-'} "
          f"skip={st.get('skip') or '-'}  excluded jobs: {len(st.get('excluded') or [])}")
    try:
        cur = sha256(st.get("zfix") or cfg["zfix"])
        if st.get("zfix_sha256") and cur != st["zfix_sha256"]:
            print(f"WARNING: {st.get('zfix')} CHANGED since this launch started (sha {st['zfix_sha256'][:12]} -> "
                  f"{cur[:12]}): in-house jobs will refuse stale outputs (see README 'orientation table changed')")
    except OSError:
        print(f"WARNING: orientation table {st.get('zfix')} not readable")
    op = Path(cfg["work"]) / "orientation" / "summary.json"          # orientation.check (arms/orientation.py)
    osum = read_json(op)
    if osum and osum.get("verdict"):
        try:
            stale = op.stat().st_mtime <= Path(st.get("zfix") or cfg["zfix"]).stat().st_mtime
        except OSError:
            stale = False
        print(f"orientation check (not a gate; {osum.get('generated', '?')}): {osum['verdict']}"[:400]
              + ("  [older than zfix.tsv: re-runs]" if stale else ""))
    jobs = st.get("jobs", {})
    # GPUs
    gpus, apps, err = gpu_snapshot()
    src = "nvidia-smi now"
    if err:
        gpus = {int(k): v for k, v in ((hb or {}).get("gpu") or {}).items()}
        src = f"heartbeat snapshot, {fmt_dur(age or 0)} old ({err.split(':')[0]} unavailable here)"
    ours = {}
    for n, s in jobs.items():
        if s.get("state") == "running" and s.get("gpu") is not None:
            for g in ([*cfg["gpus"]] if s["gpu"] == "all" else [s["gpu"]]):
                ours.setdefault(int(g), []).append(f"{n}({s.get('gpu_gb', 0):g})")
    print(f"-- GPUs ({src})")
    for g in sorted(gpus):
        v = gpus[g]
        u = f", util {v['util']:.0f}%" if v.get("util") is not None else ""
        print(f"  GPU {g}: {v['used'] / 1024:5.1f}/{v['total'] / 1024:.1f} GiB used{u}; ours: "
              f"{', '.join(ours.get(g, [])) or '-'}")
    # groups
    states = ["done", "running", "verifying", "checking", "ready", "waiting", "retry_wait", "stopped", "failed",
              "blocked"]
    groups = {}
    for n, s in jobs.items():
        groups.setdefault(s["group"], {}).setdefault(s["state"], 0)
        groups[s["group"]][s["state"]] += 1
    short = dict(done="done", running="run", verifying="vrfy", checking="chk", ready="ready", waiting="wait",
                 retry_wait="retry", stopped="stop", failed="FAIL", blocked="blkd")
    print("-- jobs per group")
    print("  " + f"{'group':12s}" + "".join(f"{short[k]:>6s}" for k in states) + f"{'total':>7s}")
    for g in sorted(groups):
        c = groups[g]
        print("  " + f"{g:12s}" + "".join(f"{c.get(k, 0) or '.':>6}" for k in states) + f"{sum(c.values()):>7d}")
    # running with live progress
    run = sorted((n for n, s in jobs.items() if s["state"] in ("running", "verifying")), key=natkey)
    orch_alive = hb is not None and not hb.get("finished") and age is not None and age < STALE_S
    ghost = {}            # orchestrator not alive: is each 'running' job's process group still there? (/proc, no ps)
    if not orch_alive:
        for n in run:
            pg = jobs[n].get("pgid")
            if not pg or not group_alive(pg):
                ghost[n] = "NO PROCESS (state is stale)"
            else:
                mem = group_members(pg)
                if not mem:
                    ghost[n] = "group not verifiable from here (other PID namespace?)"
                elif member_has_launch(mem, st.get("launch")):
                    ghost[n] = "ORPHAN still running (`run.sh stop` kills it)"
                else:
                    ghost[n] = "NO PROCESS (pgid reused by another process)"
        if run:
            n_orph = sum(v.startswith("ORPHAN") for v in ghost.values())
            print(f"WARNING: the orchestrator is not running but {len(run)} job(s) are recorded as running: {n_orph} "
                  f"still have live processes, {sum(v.startswith('NO PROCESS') for v in ghost.values())} have none. "
                  "`run.sh stop` cleans up, `run.sh start` resumes.")
    live = {}
    want = run + ([n for n, s in jobs.items() if s.get("progress_cmd") and s["state"] not in ("running", "verifying")]
                  if "--all" in flags else [])
    if "--no-live" not in flags and want:
        env = check_env(cfg)
        with cf.ThreadPoolExecutor(max_workers=16) as ex:
            fut = {n: ex.submit(run_cmd, jobs[n]["progress_cmd"], env, cfg["repo"], 30) for n in want
                   if jobs[n].get("progress_cmd")}
            for n, fu in fut.items():
                rc, out, err2, _ = fu.result()
                ln = (out.strip().splitlines() or [""])[-1][:40]
                live[n] = ln if ln else f"(progress rc={rc})"
    print(f"-- running ({len(run)})")
    for n in run:
        s = jobs[n]
        el = fmt_dur(time.time() - time.mktime(time.strptime(s["start"], "%Y-%m-%d %H:%M:%S"))) if s.get("start") else "?"
        prog = live.get(n) or (f"{s['progress']} @{s['progress_ts'][11:16]}" if s.get("progress") else "")
        gpu = "all" if s.get("gpu") == "all" else (f"gpu{s['gpu']}" if s.get("gpu") is not None else "cpu")
        pk = f" peak {s['peak_mib'] / 1024:.1f}G" if s.get("peak_mib") else ""
        t = tail(s["log"], 1, 110, own=False)
        print(f"  {n:34s} {gpu:5s} {el:>7s} try {s['tries']}/{s['retries'] + 1} {prog:>12s}{pk}  | "
              f"{t[0] if t else '(no output yet)'}" + (f"\n      ^ {ghost[n]}" if n in ghost else ""))
    if "--all" in flags:
        for n in sorted((x for x in live if x not in run), key=natkey):
            print(f"  [{jobs[n]['state']:8s}] {n:34s} progress {live[n]}")
    fails = sorted((n for n, s in jobs.items() if s["state"] in ("failed", "retry_wait")), key=natkey)
    if fails:
        print(f"-- failed / retrying ({len(fails)})")
        for n in fails:
            s = jobs[n]
            print(f"  {s['state']:10s} {n}: {s.get('reason', '')}\n             log {s['log']}")
            for ln in tail(s["log"], 3, 160):
                print(f"               | {ln}")
            if n == "adaragct.gate":
                for ln in tail(s["log"], 400, 400):
                    if "ABORTED" in ln:
                        print(f"  RESULT (designed abort, not a crash): {ln.strip()}")
                        break
    gate = read_json(Path(cfg["work"]) / "reg2rg" / "gate_ct_radgenome.json")   # reg2rg.gate_ct: soft, exits 0 either way
    if gate and gate.get("passed") is False:
        print("-- reg2rg.gate_ct: FLAGGED (soft gate, generation not blocked): "
              + "; ".join(str(r) for r in gate.get("reasons") or [] if not str(r).startswith("ok"))[:300])
    blk = [n for n, s in jobs.items() if s["state"] == "blocked"]
    if blk:
        roots = {}
        for n in blk:
            r = jobs[n].get("reason", "").replace("upstream ", "")
            roots.setdefault(r, []).append(n)
        print(f"-- blocked ({len(blk)})")
        for r, ns in sorted(roots.items()):
            print(f"  by {r}: {len(ns)} job(s) e.g. {', '.join(sorted(ns, key=natkey)[:4])}")
    wt = sorted((n for n, s in jobs.items() if s["state"] == "ready" and s.get("reason")), key=natkey)
    if wt:
        print(f"-- ready but waiting ({len(wt)})")
        seen = {}
        for n in wt:
            seen.setdefault(jobs[n]["reason"], []).append(n)
        for r, ns in list(seen.items())[:8]:
            print(f"  {len(ns):3d} x {r}  (e.g. {ns[0]})")
    stp = [n for n, s in jobs.items() if s["state"] == "stopped"]
    if stp:
        print(f"-- stopped ({len(stp)}): resume with `run.sh start`: {', '.join(sorted(stp, key=natkey)[:8])}"
              f"{' ...' if len(stp) > 8 else ''}")
    # scoring logs + RESULTS.md
    for pat in ("scoring.*.rate87.log", "scoring.*.ctfb.log"):
        for p in sorted(Path(cfg["logs"]).glob(pat), key=lambda x: x.stat().st_mtime)[-2:]:
            if time.time() - p.stat().st_mtime < 6 * 3600:
                print(f"-- {p.name} (tail)")
                for ln in tail(p, 3, 160):
                    print(f"  | {ln}")
    rp, rl = _results_status(cfg)
    if rl:
        print(f"-- {rp} : Status")
        for ln in rl:
            print(f"  {ln}")
    else:
        print(f"-- results: {rp} (not written yet)")
    print("-- orchestrator log (tail)")
    for ln in tail(f["log"], 6, 200):
        print(f"  | {ln}")
    return 0


# ====================================================================================================================
# preflight
# ====================================================================================================================
def _readable_tsv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def preflight(cfg, dag, strict_gpu=True):
    """-> list of (level, message); level in FAIL / WARN / ok / info."""
    R = []
    sel = dag["sel"]
    J = dag["byname"]
    groups = {J[n].group for n in sel}
    inh = bool(groups & INHOUSE_GROUPS)
    add = lambda lvl, msg: R.append((lvl, msg))  # noqa: E731
    # DAG
    for e in dag["errors"]:
        add("FAIL", f"DAG: {e}")
    # instance
    if is_alive(cfg):
        add("FAIL", "another orchestrator is running (lock held or fresh heartbeat): `run.sh status` / `run.sh stop`")
    else:
        orph = orphans(cfg)
        if orph:
            add("FAIL", f"{len(orph)} job process group(s) of the previous launch still alive (e.g. {orph[0][0]}, pgid "
                        f"{orph[0][1]}): run `run.sh stop` first (they would run twice)")
    # orientation table + manifest
    man = []
    try:
        with open(MANIFEST, newline="", encoding="utf-8") as fh:
            man = list(csv.DictReader(fh))
        names = [r["VolumeName"] for r in man]
        if len(set(names)) != N_INHOUSE:
            add("FAIL" if inh else "WARN", f"manifest {MANIFEST}: {len(set(names))} unique volumes, expected {N_INHOUSE}")
        else:
            add("ok", f"manifest: {N_INHOUSE} unique volumes")
    except (OSError, KeyError) as e:
        add("FAIL" if inh else "WARN", f"manifest {MANIFEST} unreadable: {e}")
    try:
        rows = _readable_tsv(cfg["zfix"])
        tab = {r["accnr"]: r["flip_z"].strip() for r in rows}
        want = {r["VolumeName"][:-7] if r["VolumeName"].endswith(".nii.gz") else r["VolumeName"] for r in man}
        miss = sorted(want - set(tab))
        badv = sorted(a for a, v in tab.items() if v not in ("0", "1"))
        nflip = sum(v == "1" for a, v in tab.items() if a in want)
        if miss or badv or not man:
            add("FAIL" if inh else "WARN", f"zfix table {cfg['zfix']}: {len(miss)} manifest volumes missing "
                f"(e.g. {miss[:3]}), {len(badv)} bad flip_z values")
        else:
            add("ok", f"zfix table covers all {len(want)} manifest volumes ({nflip} flip_z=1), sha256 "
                f"{sha256(cfg['zfix'])[:12]}")
        # which rule built it (make_zfix.py: vista_content / majority_<code> / rule_none / unknown_header_kept)
        src = {}
        for r in rows:
            src[r.get("source") or "?"] = src.get(r.get("source") or "?", 0) + 1
        add("info", "zfix rule (source column): " + ", ".join(f"{k} {v}" for k, v in sorted(src.items(), key=lambda x: -x[1]))
            + f"; sha256 {sha256(cfg['zfix'])}")
        osum = read_json(Path(cfg["work"]) / "orientation" / "summary.json")
        if osum and osum.get("verdict"):
            add("info", f"orientation check (not a gate; {osum.get('generated', '?')}): {osum['verdict']}"[:400])
    except (OSError, KeyError) as e:
        add("FAIL" if inh else "WARN", f"zfix table {cfg['zfix']} unreadable: {e} (make_zfix.py builds it)")
    if man and inh:
        bad = [r["nifti_path"] for r in man if not os.access(r.get("nifti_path", ""), os.R_OK)]
        if bad:
            add("FAIL", f"{len(bad)}/{len(man)} manifest NIfTIs not readable from this shell (e.g. {bad[0]})")
        else:
            add("ok", f"all {len(man)} in-house NIfTIs readable")
    # interpreters
    pys = {"launcher python3": sys.executable}
    E = EB / "_work/envs"
    if "medgemma" in groups:
        pys["medgemma venv"] = str(E / "medgemma15_4b/bin/python")
    if "clinfusion" in groups:
        pys["clinfusion venv"] = str(E / "clinfusion_8b/bin/python")
    if "reg2rg" in groups:
        pys["reg2rg venv"] = str(E / "reg2rg/bin/python")
    if "vista_zfix" in groups:
        try:
            from inhouse_rerun.arms import vista_zfix as _vz
            pys["VISTA venv"] = _vz.VISTA_PY
        except Exception:  # noqa: BLE001
            pys["VISTA venv"] = "/workspace/code/evaluation/.venv_vista/bin/python"
    if "adaragct" in groups:
        envjob = "adaragct.env" in sel
        if not (E / "adaragct_8b/bin/python").exists() and envjob:
            add("info", "adaragct venv missing: adaragct.env job builds it (net)")
        else:
            pys["adaragct venv"] = str(E / "adaragct_8b/bin/python")
    if "orientation" in groups:
        try:
            from inhouse_rerun.arms import orientation as _or
            pys["orientation check (lexpert venv)"] = _or.PY
        except Exception:  # noqa: BLE001
            pys["orientation check (lexpert venv)"] = "/workspace/.venvs/lexpert/bin/python"
    if "scoring" in groups:
        pys["repo .venv (scoring)"] = str(REPO / ".venv/bin/python")
        pys["vLLM judge env"] = "/workspace/.venvs/vllm/bin/python"
        pys["RATE venv"] = "/workspace/data/other_works/rate/.venv/bin/python"
        pys["RATE scorer (score_arm_f1.py)"] = "/workspace/code/.venv/bin/python"
    # command-line tools (jobs inherit this shell's PATH): run.sh / done checks always; scoring: judge.lock, judge health
    # checks, staging compare, port picking, the other-RATE guard
    tools = {t: "FAIL" for t in ("bash", "setsid", "nohup", "sha256sum", "timeout", "awk", "sed")}
    if "scoring" in groups:
        tools.update({t: "FAIL" for t in ("flock", "curl", "cmp", "diff")}, ss="WARN", pgrep="WARN")
    for lvl in ("FAIL", "WARN"):
        miss = sorted(t for t, l_ in tools.items() if l_ == lvl and not shutil.which(t))
        if miss:
            add(lvl, f"commands not on PATH: {', '.join(miss)}")
    if not any(not shutil.which(t) for t in tools):
        add("ok", f"commands on PATH: {', '.join(sorted(tools))}")

    def _chk(item):
        k, p = item
        if not os.access(p, os.X_OK):
            return k, p, False, "missing / not executable"
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        env.pop("PYTHONPATH", None)
        rc, out, err, _ = run_cmd(f"{shlex_q(p)} -c 'import sys; print(sys.version.split()[0])'", env, str(REPO), 180)
        return k, p, rc == 0, (f"python {out.strip()}" if rc == 0 else f"rc={rc} {err.strip()[-120:]}")

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        for k, p, good, msg in ex.map(_chk, pys.items()):
            add("ok" if good else "FAIL", f"{k}: {p} ({msg})")

    # weights / external inputs
    def need(_unused, cond, msg_ok, msg_bad, lvl="FAIL"):
        add("ok" if cond else lvl, msg_ok if cond else msg_bad)
    if "medgemma" in groups:
        snap = Path("/workspace/data"
                    "91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b")
        okm = snap.is_dir() and any(snap.glob("*.safetensors")) and (snap / "config.json").exists()
        need(None, okm, f"MedGemma weights: {snap}", f"MedGemma weights missing: {snap}")
    if "clinfusion" in groups:
        mdir = EB / "_work/third_party/clinfusion_8b/cache/models"
        ents = list(mdir.iterdir()) if mdir.is_dir() else []
        broken = [e.name for e in ents if not e.exists()]
        need(None, ents and not broken, f"ClinFusion model links: {len(ents)} resolve ({mdir})",
             f"ClinFusion model links under {mdir}: {len(ents)} entries, broken {broken}")
    if "reg2rg" in groups:
        try:
            m = json.load(open(EB / "_work/data/reg2rg/manifest.json"))
            miss = [k for k in ("llama_dir", "ckpt", "vit3d", "perceiver", "mask_dir", "region_csv")
                    if not Path(m.get(k, "/nonexistent")).exists()]
            need(None, not miss, "Reg2RG weights/masks of _work/data/reg2rg/manifest.json resolve",
                 f"Reg2RG manifest paths missing: {miss}")
        except (OSError, ValueError) as e:
            add("FAIL", f"Reg2RG manifest unreadable: {e}")
    if "vista_zfix" in groups:
        vr = Path("/workspace/code/evaluation/vendored/NV-Segment-CTMR/NV-Segment-CT")
        need(None, vr.is_dir(), f"VISTA bundle dir {vr}", f"VISTA bundle dir missing: {vr}")
        vz = Path("/workspace/data/vista_multilabels")
        need(None, os.access(vz, os.W_OK), f"VISTA label root writable: {vz}", f"VISTA label root not writable: {vz}")
    if "adaragct" in groups:
        b = EB / "_work/hf_adaragct"
        if (b / ".download_ok").exists():
            add("ok", f"AdaRAG-CT weights downloaded ({b})")
        elif "adaragct.download" in sel:
            add("info", "AdaRAG-CT weights not downloaded yet: adaragct.download (net, ~25.6 GB) runs first")
        else:
            add("FAIL", f"AdaRAG-CT weights missing ({b}/.download_ok) and adaragct.download is not selected")
    if "scoring" in groups:
        q = Path("/workspace/data/hf_cache/hub/models--Qwen--Qwen3-30B-A3B-FP8")
        try:
            snap = q / "snapshots" / (q / "refs/main").read_text().strip()
            okq = (snap / "config.json").exists() and any(snap.glob("*.safetensors"))
        except OSError:
            snap, okq = q, False
        need(None, okq, f"judge / RATE model cached: {snap}", f"judge model snapshot missing / incomplete: {snap}")
        # read by the exclusive RATE / CT-FineBench stages ~20 h into the run (score.sh, run_german_f1.sh, judged.sh)
        rd = Path(cfg["rate_dir"])
        exp = Path("/workspace/code/evaluation/results/experiment_inhouse")
        inputs = [exp / "gt_labels.csv", exp / "inhouse_hospital_chest_ct.yaml",
                  exp / "inhouse_hospital_chest_ct_question_to_label.json", rd / "run_german_f1.sh", rd / "rate_src/cli.py",
                  rd / "score_arm_f1.py", rd / "results_table.py",
                  Path("/workspace/data/other_works/rate/config/default_config.yaml"), EB / "rerun_fix/judged.sh",
                  EB / "ctfb_judge/score_ctfb.py", EB / "ctrate_val_1564.txt", RUNS / "ci/scores/score_inhouse_arms.py",
                  RUNS / "ci/scores/score_csv_arms.py", RUNS / "ci/scores/loc/score_loc.py",
                  RUNS / "ci/ctfb_null_fix1012/per_scan/control__chance_ctfb.json",
                  REPO / "runs/symbolic_ofix/inhouse/records_test_v2"]
        miss = [str(p) for p in inputs if not os.access(p, os.R_OK)]
        need(None, not miss, f"scoring inputs readable ({len(inputs)}: RATE GT/config/scripts, judged.sh, score scripts, "
             "CTFB control, measurement records)", f"scoring inputs missing / unreadable: {miss}")
        rw = [rd / "arms", rd / "rate_out", rd / "results", rd / "rate_work", Path("/workspace/data"),
              Path("/dev/shm")]
        bad = [str(p) for p in rw if not os.access(p, os.W_OK | os.X_OK)]
        need(None, not bad, f"RATE dirs writable ({rd}/{{arms,rate_out,results,rate_work}}, the .cache, /dev/shm)",
             f"RATE dirs not writable: {bad}")
    # writable dirs + disk
    for k in ("work", "inhouse_out", "ct_out"):
        p = Path(cfg[k])
        q = p if p.exists() else p.parent
        need(None, os.access(q, os.W_OK), f"writable: {p}", f"not writable: {p}")
    d = Path(cfg["derived"])
    if d.exists():
        okw = os.access(d, os.W_OK | os.X_OK)
        mode = d.stat().st_mode & 0o777
        need(None, okw, f"derived dir writable: {d} (mode {mode:o})", f"derived dir not writable: {d}",
             lvl="FAIL" if inh else "WARN")
        if okw and mode & 0o007:
            add("WARN", f"derived dir {d} is world-accessible (mode {mode:o}); expected 0770")
    else:
        okp = os.access(d.parent, os.W_OK | os.X_OK)
        need(None, okp, f"derived dir will be created (mode 0770): {d}",
             f"cannot create derived dir {d} (parent not writable/visible from this shell)", lvl="FAIL" if inh else "WARN")
    disks = [(Path(cfg["runs"]), 30, 60, "runs/external_baselines + _work (outputs, AdaRAG download ~26 GB)"),
             (Path(cfg["work"]), 1, 5, "launcher state + logs"),
             (Path("/"), 0.5, 2, "root fs (/tmp, /dev/shm spill)")]
    if inh:
        disks.insert(1, (d if d.exists() else d.parent, 100 if "reg2rg" in groups else 5, 200,
                         "derived in-house image data (Reg2RG grid ~100 GB)"))
    for p, lim_fail, lim_warn, what in disks:
        try:
            free = shutil.disk_usage(p).free / 2 ** 30
        except OSError:
            add("WARN", f"disk: {what}: {p} not visible")
            continue
        lvl = "FAIL" if free < lim_fail else ("WARN" if free < lim_warn else "ok")
        add(lvl, f"disk free {free:.0f} GiB on {p} ({what}; fail < {lim_fail}, warn < {lim_warn})")
    # GPUs
    gpus, apps, err = gpu_snapshot()
    if err:
        add("FAIL" if strict_gpu else "WARN", f"GPUs: {err}")
    else:
        miss = [g for g in cfg["gpus"] if g not in gpus]
        if miss:
            add("FAIL" if strict_gpu else "WARN", f"GPUs {miss} not reported by nvidia-smi")
        busy = [f"GPU {g}: {gpus[g]['used'] / 1024:.0f} GiB used" for g in cfg["gpus"] if g in gpus
                and gpus[g]["used"] > 10 * 1024]
        add("WARN" if busy else "ok", "GPUs: " + ("; ".join(busy) + " by other processes (jobs wait for room)"
                                                  if busy else f"{len(cfg['gpus'])} GPUs visible and idle"))
    return R


def shlex_q(s):
    import shlex
    return shlex.quote(str(s))


# ====================================================================================================================
# dry run: done-state + simulation
# ====================================================================================================================
def eval_done(cfg, J, names, timeout=120):
    env = check_env(cfg)
    res = {}
    with cf.ThreadPoolExecutor(max_workers=16) as ex:
        fut = {n: ex.submit(run_cmd, J[n].done, env, cfg["repo"], timeout) for n in names if J[n].done}
        for n, fu in fut.items():
            rc, out, err, secs = fu.result()
            res[n] = ("yes" if rc == 0 else "timeout" if rc == 124 else "no", secs,
                      (err.strip().splitlines() or [""])[-1][:100])
    for n in names:
        res.setdefault(n, ("n/a", 0.0, ""))
    return res


def simulate(dag, done_set, ngpu, cap_gib=SIM_GPU_GIB, stagger_s=STAGGER_S, heavy=MAX_CPU_HEAVY, cpu_cap=MAX_CPU):
    """List scheduling with the live rules (memory, stagger, exclusive, caps) and EST_HOURS durations.
    -> (start {name: h}, end {name: h}, makespan h)"""
    J, rd, prio = dag["byname"], dag["rdeps"], dag["prio"]
    sel = sorted(dag["sel"], key=lambda n: (-prio.get(n, 0), natkey(n)))
    cap = cap_gib - GPU_MARGIN_MIB / 1024
    dur = {n: (0.0 if n in done_set else est_hours(J[n])) for n in sel}
    state = {n: "wait" for n in sel}
    start, end, run = {}, {}, {}
    res = [0.0] * ngpu
    last = [-1e9] * ngpu
    t = 0.0
    stag = stagger_s / 3600
    for _ in range(100000):
        changed = True
        while changed:
            changed = False
            for n, (e, g) in list(run.items()):
                if e <= t + 1e-9:
                    state[n] = "done"
                    end[n] = e
                    if isinstance(g, int):
                        res[g] -= J[n].gpu_gb
                    del run[n]
                    changed = True
            ready = [n for n in sel if state[n] == "wait" and all(state[d] == "done" for d in rd[n])]
            gpu_run = [n for n in run if J[n].gpu_gb > 0 and not J[n].exclusive]
            excl_run = any(J[n].exclusive for n in run)
            ready_gpu = [n for n in ready if J[n].gpu_gb > 0 and not J[n].exclusive]
            ncpu = sum(1 for n in run if not J[n].gpu_gb and not J[n].exclusive)
            nh = sum(1 for n in run if J[n].cpu_heavy)
            for n in ready:
                j = J[n]
                if dur[n] == 0:
                    state[n], start[n], end[n] = "done", t, t
                    changed = True
                    continue
                if j.exclusive:
                    if excl_run or gpu_run or ready_gpu:
                        continue
                    run[n] = (t + dur[n], "all")
                    excl_run = True
                elif j.gpu_gb > 0:
                    if excl_run:
                        continue
                    ok = [g for g in range(ngpu) if cap - res[g] >= j.gpu_gb and t - last[g] >= stag - 1e-9]
                    if not ok:
                        continue
                    g = max(ok, key=lambda x: (cap - res[x], -x))
                    res[g] += j.gpu_gb
                    last[g] = t
                    run[n] = (t + dur[n], g)
                    gpu_run.append(n)
                else:
                    if (j.cpu_heavy and nh >= heavy) or ncpu >= cpu_cap:
                        continue
                    run[n] = (t + dur[n], None)
                    ncpu += 1
                    nh += int(j.cpu_heavy)
                state[n] = "run"
                start[n] = t
                changed = True
        if all(state[n] == "done" for n in sel):
            break
        nxt = [e for e, _ in run.values()]
        if any(state[n] == "wait" and J[n].gpu_gb > 0 for n in sel):
            nxt += [lt + stag for lt in last if lt + stag > t + 1e-9]
        nxt = [x for x in nxt if x > t + 1e-9]
        if not nxt:
            break
        t = min(nxt)
    stuck = [n for n in sel if state[n] != "done"]
    return start, end, max(end.values(), default=0.0), stuck


def cmd_dry(cfg, only, skip, flags):
    dag = load_dag(cfg, only, skip)
    J, sel = dag["byname"], dag["sel"]
    print(f"== inhouse_rerun launcher: dry run   ({now_iso()})")
    print(f"arms modules: {', '.join(p.stem for p in arm_modules())}"
          + (f"   [IM_ARMS_DIR={os.environ['IM_ARMS_DIR']}]" if os.environ.get("IM_ARMS_DIR") else ""))
    print(f"cfg: work={cfg['work']} derived={cfg['derived']} zfix={cfg['zfix']} gpus={cfg['gpus']}")
    if dag["errors"]:
        print("DAG ERRORS:")
        for e in dag["errors"]:
            print(f"  - {e}")
        if not sel:
            return 1
    print(f"{len(J)} jobs defined, {len(sel)} selected"
          + (f" (only={only}, skip={skip}; pulled in as deps: {len(dag['pulled'])}, excluded: {len(dag['excluded'])})"
             if only or skip else ""))
    t0 = time.time()
    done = {n: ("-", 0.0, "") for n in sel} if "--no-check" in flags else eval_done(cfg, J, sel)
    if "--no-check" not in flags:
        slow = sorted(((v[1], n) for n, v in done.items()), reverse=True)[:3]
        print(f"done checks evaluated in {time.time() - t0:.0f}s (slowest: "
              + ", ".join(f"{n} {s:.1f}s" for s, n in slow) + ")")
    done_set = {n for n, v in done.items() if v[0] == "yes"}
    start, end, span, stuck = simulate(dag, done_set, len(cfg["gpus"]))
    order = sorted(sel, key=lambda n: (start.get(n, 1e9), -dag["prio"].get(n, 0), natkey(n)))
    print(f"\n{'#':>3s} {'start':>6s} {'est':>5s}  {'job':34s} {'group':10s} {'gpu_gb':>6s} {'kind':6s} {'done':5s} deps")
    for i, n in enumerate(order, 1):
        j = J[n]
        kind = "EXCL" if j.exclusive else ("gpu" if j.gpu_gb else ("net" if j.net else ("cpu+" if j.cpu_heavy else "cpu")))
        deps = ",".join(j.deps) if len(",".join(j.deps)) < 60 else ",".join(j.deps)[:57] + "..."
        st = f"{start[n]:6.2f}" if n in start else "   n/a"
        print(f"{i:3d} {st} {est_hours(j):5.2f}  {n:34s} {j.group:10s} {j.gpu_gb:6g} {kind:6s} {done[n][0]:5s} "
              f"{deps or '-'}")
    gpu_h = sum(est_hours(J[n]) for n in sel if J[n].gpu_gb and not J[n].exclusive and n not in done_set)
    print(f"\nsummary: {len(sel)} jobs, {len(done_set)} done already, "
          f"{sum(1 for n in sel if J[n].gpu_gb and not J[n].exclusive)} GPU jobs ({gpu_h:.0f} est. process-hours left), "
          f"{sum(1 for n in sel if J[n].exclusive)} exclusive, {sum(1 for n in sel if J[n].net)} net")
    groups = {}
    for n in sel:
        groups.setdefault(J[n].group, []).append(n)
    for g, ns in sorted(groups.items()):
        fin = max((end.get(n, 0) for n in ns), default=0)
        print(f"  {g:12s} {len(ns):4d} jobs, {sum(n in done_set for n in ns):4d} done; simulated finish {fin:5.1f} h")
    print(f"simulated wall time on {len(cfg['gpus'])} x {SIM_GPU_GIB} GiB GPUs: {span:.1f} h (EST_HOURS per job, "
          f"stagger {STAGGER_S:.0f}s, cpu_heavy cap {MAX_CPU_HEAVY}; optimistic if in-house runs slower than CT-RATE)")
    if stuck:
        print(f"WARNING: simulation could not schedule {len(stuck)} jobs: {stuck[:6]}")
    if "--no-preflight" not in flags:
        print("\n-- preflight (start refuses on FAIL; dry only reports)")
        for lvl, msg in preflight(cfg, dag, strict_gpu=False):
            print(f"  {lvl:4s} {msg}")
    return 1 if dag["errors"] else 0


def cmd_preflight(cfg, only, skip, flags):
    dag = load_dag(cfg, only, skip)
    J, sel = dag["byname"], dag["sel"]
    strict = os.environ.get("IM_NO_PREFLIGHT_GPU") != "1"
    R = preflight(cfg, dag, strict_gpu=strict)
    print(f"== preflight ({now_iso()}): {len(sel)} jobs selected"
          + (f" (only={only} skip={skip}; {len(dag['pulled'])} pulled in as deps)" if only or skip else ""))
    for lvl, msg in R:
        print(f"  {lvl:4s} {msg}")
    fails = [m for lvl, m in R if lvl == "FAIL"]
    groups = {}
    for n in sel:
        groups.setdefault(J[n].group, [0, 0, 0])
        groups[J[n].group][0] += 1
        groups[J[n].group][1] += int(bool(J[n].gpu_gb) and not J[n].exclusive)
        groups[J[n].group][2] += int(J[n].exclusive)
    print("-- will run (done checks are evaluated as jobs become ready; finished work is skipped):")
    for g, (k, ng, ne) in sorted(groups.items()):
        print(f"  {g:12s} {k:4d} jobs ({ng} GPU, {ne} exclusive)")
    if dag["excluded"]:
        print(f"  excluded: {len(dag['excluded'])} jobs")
    if fails:
        print(f"PREFLIGHT FAILED ({len(fails)} problem(s)); nothing started.")
        return 1
    return 0


# ====================================================================================================================
def main(argv):
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    only, skip, flags = parse_selection(rest) if cmd in ("run", "dry", "preflight") else ([], [], rest)
    cfg = build_cfg(dry=(cmd == "dry"))
    if cmd == "path":
        print(cfg[rest[0]] if rest else cfg["work"])
        return 0
    if cmd == "alive":
        return cmd_alive(cfg, flags)
    if cmd == "status":
        return cmd_status(cfg, flags)
    if cmd == "stop":
        return cmd_stop(cfg)
    if cmd == "dry":
        return cmd_dry(cfg, only, skip, flags)
    if cmd == "preflight":
        return cmd_preflight(cfg, only, skip, flags)
    if cmd == "run":
        Path(cfg["logs"]).mkdir(parents=True, exist_ok=True)
        dag = load_dag(cfg, only, skip)
        if dag["errors"]:
            for e in dag["errors"]:
                log(f"DAG ERROR: {e}")
            return 2
        if not dag["sel"]:
            log("nothing selected")
            return 2
        rc = Orchestrator(cfg, dag, only, skip).run()
        # state + heartbeat are final here. Do not let interpreter shutdown join the check pool: a done check can run
        # up to DONE_TIMEOUT_S, and `run.sh stop` waits for the lock (released at exit) before it SIGKILLs us.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
    print(f"unknown command {cmd!r}\n{__doc__}")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
