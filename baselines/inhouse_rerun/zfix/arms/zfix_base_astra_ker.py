"""zfix phase 1, component base_astra_ker: Astra and Ker-VLJEPA-3B (224 px) re-run on the 2,953 in-house test scans with the
orientation fix (inhouse_rerun/orient.py + runs/external_baselines/inhouse_rerun/orientation/zfix.tsv). Everything
else is each stored row's recipe; README: zfix/base_astra_ker/README.md.

Arms (entries in zfix/registry_base_astra_ker.py, same format as registry.ARMS; out dir = registry.RUNS / "inhouse" / <stem>,
computed here without needing the entry in registry.ARMS):
  astra_zfix           replaces astra                   runner zfix/base_astra_ker/astra_zfix.py (astra/infer.py + official
                                                        infer_one_ct.load_ct unchanged; LoadImaged's reader returns
                                                        orient.load(path, VolumeName), so the official Orientationd(RAS)
                                                        sees the corrected header)
  ker_vljepa_3b_zfix   replaces ker_vljepa_3b_size224   runner zfix/base_astra_ker/ker_zfix.py (infer.py + infer_size.apply()
                                                        unchanged, KER_SIZE=224; volumes reoriented to L,P,S from the
                                                        header of orient.load instead of the raw header; per-volume
                                                        seed 20261010 + crc32(VolumeName) as stored)
MedARC (4B) needs nothing: its stored run reads the raw voxel order (no header reorientation), which is upright for 2,943
of 2,953 scans (audit; at most 10 = 0.34% differ: 1 L,P,I flip_z=0 scan + 9 odd headers).

Jobs (group zfix_base; <a> = astra | ker)
  zfix_base.<a>.dryrun    CPU   runner --pick dryrun --orient-check <work>/zfix_base/<stem>/orient_check.json: on
                                pick.smoke_volumes(extra=True) (one volume per (header code, flip_z) combination; the
                                3 smoke volumes first) the model input through the zfix loader must be EXACTLY the
                                stored (header-only) route's input reversed along the slice axis when flip_z=1 and
                                identical when flip_z=0. Records flip_z, header / used axcodes and the zfix-route
                                sha256 per volume (no pixels). Done = zb_check dryrun-ok (passed, current table sha256,
                                current pick). Gate of the smoke.
  zfix_base.<a>.smoke     GPU   runner --pick smoke (pick.smoke_volumes(): flip_z=1 L,P,I with a '-' name, flip_z=0
                                L,P,S, one odd header code) -> <work>/zfix_base/<stem>/smoke (fresh dir per attempt),
                                then zb_check smoke-check: non-empty reports, recorded flip_z == table, recipe fields,
                                the model-input sha the GPU run recorded == the dry run's zfix-route sha, peak VRAM vs
                                gpu_gb (warning), report vs the stored row for the flip_z=0 volume (info). Gates the
                                shards.
  zfix_base.<a>.gen.s<i>  GPU   --shard i/N -> registry.RUNS/inhouse/<stem>; exit 1 (volumes failed, not yet tolerated)
                                re-runs the runner once right away; a volume failing in 2 completed runs is a recorded
                                failure (parts/<i>of<N>.failed.tsv, inhouse_rerun/shard_failures.py). Done = every
                                shard volume has a row or is a recorded failure (<= max(1, 1%) of the shard) AND no row
                                in the out dir fails the zfix provenance check (else the shard runs and exits 3).
  zfix_base.<a>.merge     CPU   deps: the shards + vista_zfix.sanity (orientation gate, as every in-house merge).
                                zb_check complete (>= 99.5% of the 2,953 written, every row route=zfix with the current
                                flip_z, the stored recipe fields, no row outside the cohort -> merge_check.json,
                                missing.tsv), python3 -m common.cohort --merge inhouse <out> (reports.csv + rate_arm.csv,
                                written volumes only), zb_check merged. Scoring jobs come from registry.ARMS (arms/
                                scoring.py) once the integrator merges zfix/registry_base_astra_ker.py.

Memory (budget per process = the scheduler's gpu_gb) and time
  Astra 22 GiB: 'CUDA allocated 15.8 GiB' after load in all 8 stored shard logs (logs/inhouse/astra/shard*.log), + Merlin
    activations at [1,3,160,224,224] / 720-token KV / CUDA context: PREPROCESSING.md section 5 estimates a 19-20 GB
    peak; 2 per GPU ran in the stored run. Stored: 8 shards x 370 volumes in 22.7-24.8 min (3.9 s/volume, 2 per GPU),
    3.24 process-hours -> 3 shards of ~985 volumes, ~1.1 h at 2 per GPU, ~1.3-1.5 h at 3 per GPU. Host RAM ~35 GB per
    process while loading (PREPROCESSING.md).
  Ker 12 GiB: 'GPU memory 7.8 GiB' after load in every stored shard log (logs/rerun_fix/jmri_s*.log) + LeJEPA slice
    batches of 32 at 224 px + 384-token generation with Llama-3.2-3B; with 18 Ker processes on the 4 GPUs (~4.5 per
    GPU) the CTFB judge found no GPU with 49.9 GB free (driver log 09:58-10:46), i.e. AT LEAST ~9-10 GiB per process
    (a lower bound, no direct peak was logged); rerun_fix launched each at >= 10 GB free. 224-px slices (batch 32
    through ViT-L) and 384-token decoding of a 3B bf16 model add well under 1 GiB to the 7.8 GiB -> 12 GiB leaves
    ~2 GiB headroom; the orchestrator also books max(gpu_gb, measured use / peak) once a job runs. Stored throughput: 22-24 s/volume per process at 2.5 per GPU, 31-35 s at
    ~4.5 per GPU -> 12 shards of ~246 volumes, ~1.6 h at 2-3 per GPU (~20 process-hours).
  The smokes record torch.cuda.max_memory_reserved per volume (raw.jsonl peak_reserved_gib); smoke-check warns when a
  peak leaves < 1 GiB of the budget, and `run.sh status` shows each job's measured peak.

Data governance: every job exports TMPDIR/TEMP/TMP = <derived>/zfix_base_astra_ker/tmp with umask 007 (after the arm's
env.sh); jobs write text only (reports, raw.jsonl with codes + sha256 signatures, JSON checks) under runs/.

cfg extras (optional): zfix_base_astra_shards (3), zfix_base_ker_shards (12), zfix_base_astra_gpu_gb (22),
zfix_base_ker_gpu_gb (12), zfix_job / zfix_deps (the job(s) that rebuild cfg["zfix"], as in arms/medgemma.py).
EST_HOURS below: entries for orchestrate.EST_HOURS (priorities / dry-run simulation; the integrator merges them).
"""
from __future__ import annotations

import shlex
import sys
from pathlib import Path

sys.dont_write_bytecode = True                       # never drop __pycache__ into the shared tree

def _find_eb() -> Path:
    """baselines/ (works from zfix/arms/, a symlink into arms/, or a copy anywhere in the tree)."""
    for d in Path(__file__).resolve().parents:
        if (d / "inhouse_rerun" / "jobspec.py").is_file() and (d / "common" / "cohort.py").is_file():
            return d
    raise ImportError(f"cannot locate baselines/ above {__file__}")


_EB = _find_eb()
if str(_EB) not in sys.path:
    sys.path.insert(0, str(_EB))
from inhouse_rerun import registry  # noqa: E402
from inhouse_rerun.jobspec import Job  # noqa: E402

GROUP = "zfix_base"
COMPONENT = "zfix_base_astra_ker"                # <derived>/zfix_base_astra_ker: the only in-house image-data root of this module
ORIENT_GATE = "vista_zfix.sanity"
HF_HOME_ASTRA = "/workspace/data"     # the stored Astra run's hf_home (logs/inhouse/astra/shard0.log)
ASTRA_COMMIT = "42061d5fe7b7c92a465f123a13f218c194691175"   # astra_lib.REPO_COMMIT, the stored run's repo_commit
ARMS = {
    "astra": dict(stem="astra_zfix", replaces="astra", runner="astra_zfix.py", shards=3, gpu_gb=22.0,
                  est_gen_h=1.2, n_per_shard_note="~985 volumes, ~1.1-1.5 h"),
    "ker": dict(stem="ker_vljepa_3b_zfix", replaces="ker_vljepa_3b_size224", runner="ker_zfix.py", shards=12,
                gpu_gb=12.0, est_gen_h=1.7, n_per_shard_note="~246 volumes, ~1.5-1.8 h"),
}
EST_HOURS = [
    (r"^zfix_base\.\w+\.dryrun$", 0.1), (r"^zfix_base\.\w+\.smoke$", 0.1),
    (r"^zfix_base\.astra\.gen\.", 1.2), (r"^zfix_base\.ker\.gen\.", 1.7), (r"^zfix_base\.", 0.02),
]


def out_dir(stem: str) -> Path:
    return registry.RUNS / "inhouse" / stem


def jobs(cfg):
    q = lambda p: shlex.quote(str(p))  # noqa: E731
    eb = Path(cfg["eb"])
    bb = eb / "inhouse_rerun" / "zfix" / "base_astra_ker"
    zb = bb / "zb_check.py"
    work = Path(cfg["work"]) / GROUP
    tmp = Path(cfg["derived"]) / COMPONENT / "tmp"
    zfix = cfg["zfix"]
    zdeps = list(cfg.get("zfix_deps") or ([cfg["zfix_job"]] if cfg.get("zfix_job") else []))
    # done / progress / merge checks: the launcher's python3 (zb_check.py is stdlib only)
    # (ZFIX_BASE_MANIFEST is the tests' cohort override: never inherited from the shell that ran `start`)
    pre = (f"unset ZFIX_BASE_MANIFEST; cd {q(eb)} && INHOUSE_ZFIX_TABLE={q(zfix)} PYTHONDONTWRITEBYTECODE=1 "
           f"PYTHONUTF8=1 python3 {q(zb)}")
    common_tail = [
        "unset ZFIX_BASE_MANIFEST                        # tests-only cohort override (zb_check.py)",
        f"export TMPDIR={q(tmp)}; export TEMP=\"$TMPDIR\" TMP=\"$TMPDIR\"   # in-house data: restricted tree, not _work/tmp",
        "umask 007",
        'mkdir -p "$TMPDIR"',
        f"export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 INHOUSE_ZFIX_TABLE={q(zfix)} IM_DERIVED={q(cfg['derived'])}",
        'test -s "$INHOUSE_ZFIX_TABLE" || { echo "orientation table $INHOUSE_ZFIX_TABLE missing" >&2; exit 2; }',
    ]
    envs = {
        # = astra/run.sh infer (the stored run) without run.sh: env.sh, offline hub, the HF cache, alloc conf; never
        # setup_env.sh from another account (the venv and the pinned clone must exist)
        "astra": "\n".join([
            "set -euo pipefail",
            "unset PYTHONPATH PYTHONHOME",
            "unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE   # would override HF_HOME",
            f"export HF_HOME={q(HF_HOME_ASTRA)}",
            f"cd {q(eb)}",
            "source astra/env.sh",
            *common_tail,
            'export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"   # astra/run.sh',
            '_n=${GIT_CONFIG_COUNT:-0}; export "GIT_CONFIG_KEY_${_n}=safe.directory" "GIT_CONFIG_VALUE_${_n}=*" '
            'GIT_CONFIG_COUNT=$((_n + 1))',
            '{ [ -x "$PY" ] && [ -f "$REPO_DIR/infer_one_ct.py" ]; } || '
            '{ echo "[astra-zfix] missing venv $PY or clone $REPO_DIR (never run setup_env.sh from another account)" >&2; exit 1; }',
            f'[ "$(git -C "$REPO_DIR" rev-parse HEAD)" = {ASTRA_COMMIT} ] || '
            f'{{ echo "[astra-zfix] official clone $REPO_DIR is not at {ASTRA_COMMIT}" >&2; exit 1; }}',
        ]),
        # = rerun_fix/run_all.sh jmri() (the stored run): env.sh (ClinFusion venv + peft overlay on PYTHONPATH), KER_SIZE
        "ker": "\n".join([
            "set -euo pipefail",
            "unset PYTHONPATH PYTHONHOME                     # env.sh then puts only the peft overlay on PYTHONPATH",
            f"cd {q(eb)}",
            "source ker_vljepa_3b/env.sh",
            *common_tail,
            "export KER_SIZE=224",
            "export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8   # 12+ processes; CPU steps are elementwise / nearest (no effect "
            "on outputs)",
            '[ -x "$PY" ] || { echo "[ker-zfix] missing venv $PY" >&2; exit 1; }',
            '{ [ -f "$KER_DIR/model.py" ] && [ -f "$LEJEPA_DIR/model.safetensors" ] && [ -d "$LLM_DIR" ]; } || '
            '{ echo "[ker-zfix] weights missing under _work/hf_ker" >&2; exit 1; }',
        ]),
    }
    extra = {"astra": " --cpu-threads 16", "ker": ""}      # astra/infer.py's default (= stored); explicit for the dry run
    J = []
    for a, spec in ARMS.items():
        stem = spec["stem"]
        out = out_dir(stem)
        n = int(cfg.get(f"zfix_base_{a}_shards", spec["shards"]))
        gb = float(cfg.get(f"zfix_base_{a}_gpu_gb", spec["gpu_gb"]))
        aw = work / stem
        rec, smoke = aw / "orient_check.json", aw / "smoke"
        runner = f'"$PY" -u {q(bb / spec["runner"])}'
        env = envs[a]
        J.append(Job(
            name=f"{GROUP}.{a}.dryrun", group=GROUP, deps=zdeps, cpu_heavy=True, retries=1,
            cmd="\n".join([env, "export CUDA_VISIBLE_DEVICES=", f"mkdir -p {q(aw)}",
                           f"{runner} --pick dryrun --orient-check {q(rec)}{extra[a]}",
                           f"python3 {q(zb)} dryrun-ok --arm {a} {q(rec)}"]),
            done=f"{pre} dryrun-ok --arm {a} {q(rec)} --quiet",
            note=f"{stem}: CPU orientation dry run (zfix vs stored route on one volume per header code x flip_z)"))
        J.append(Job(
            name=f"{GROUP}.{a}.smoke", group=GROUP, deps=[f"{GROUP}.{a}.dryrun"], gpu_gb=gb, retries=1,
            cmd="\n".join([env,
                           # runs only when smoke-check fails: start from an empty dir (rows of an earlier table / attempt
                           # would trip the runner's stale guard on every retry)
                           f"rm -rf -- {q(str(smoke) + '.prev')}",
                           f"if [ -e {q(smoke)} ]; then mv -- {q(smoke)} {q(str(smoke) + '.prev')}; fi",
                           f"{runner} --pick smoke --out-dir {q(smoke)}",
                           f"python3 {q(zb)} smoke-check --arm {a} {q(smoke)} --orient {q(rec)}"]),
            done=f"{pre} smoke-check --arm {a} {q(smoke)} --orient {q(rec)} --quiet",
            note=f"{stem}: 3 in-house volumes (pick.smoke_volumes) on GPU; separate dir; gates the shards"))
        for i in range(n):
            run = f"{runner} --shard {i}/{n} --out-dir {q(out)} || rc=$?"
            J.append(Job(
                name=f"{GROUP}.{a}.gen.s{i}", group=GROUP, deps=[f"{GROUP}.{a}.smoke"], gpu_gb=gb, retries=2,
                cmd="\n".join([env, "rc=0", run,
                               f'if [ "$rc" = 1 ]; then echo "[{a}-zfix] volumes failed: re-running them once"; rc=0',
                               f"  {run}", "fi",
                               'exit "$rc"']),
                done=f"{pre} done --arm {a} {q(out)} --shard {i}/{n}",
                progress=f"{pre} progress --arm {a} {q(out)} --shard {i}/{n}",
                note=f"{stem} shard {i}/{n} ({spec['n_per_shard_note']}); exit 1 = volumes failed, not yet tolerated "
                     f"(re-run once, then retry resumes), 2 = 5 consecutive failures, 3 = stale out dir"))
        J.append(Job(
            name=f"{GROUP}.{a}.merge", group=GROUP, deps=[f"{GROUP}.{a}.gen.*", ORIENT_GATE], retries=1,
            cmd="\n".join(["set -euo pipefail", "unset ZFIX_BASE_MANIFEST", f"cd {q(eb)}",
                           f"export INHOUSE_ZFIX_TABLE={q(zfix)} PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1",
                           f"python3 {q(zb)} complete --arm {a} {q(out)}",
                           f"python3 -m common.cohort --merge inhouse {q(out)}",
                           f"python3 {q(zb)} merged --arm {a} {q(out)}"]),
            done=f"{pre} merged --arm {a} {q(out)} --quiet",
            progress=f"{pre} progress --arm {a} {q(out)}",
            note=f"{out}/reports.csv + rate_arm.csv (replaces {spec['replaces']}; >= 99.5% of 2,953, zfix provenance, "
                 f"missing.tsv); waits for the orientation gate"))
    return J
