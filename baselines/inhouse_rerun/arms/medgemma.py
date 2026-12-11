"""MedGemma 1.5 4B (google/medgemma-1.5-4b-it @ 91850547) on the in-house test cohort -> registry stem medgemma15_4b.

Recipe = the paper's CT-RATE row unchanged (official HF CT notebook via official_ct.py, 85 slices, greedy,
max_new_tokens=2000, same English prompt); the only in-house change is the input path of medgemma15_4b/infer_inhouse.py
(cohort manifest, orient.load z fix, then infer.py's own reorientation to L,P,S). run.sh is bypassed (its env_ok git
check is replicated here, with safe.directory); weights come from another account's HF cache (the HF_HOME has no MedGemma 1.5).

Jobs
  medgemma.smoke        GPU 22 GB  the 3 volumes of inhouse_rerun/pick.smoke_volumes() (flip_z=1 L,P,I with a '-' name,
                                   flip_z=0 L,P,S, an odd header code) -> <work>/smoke/medgemma15_4b, then
                                   medgemma_check.py smoke-check (non-empty English report, recorded flip_z == table,
                                   22,496 input tokens, 85 slices, hu_ok, for every picked volume). Any error fails the
                                   job. Runs only when smoke-check fails, and then starts from an empty dir (old -> .prev).
  medgemma.visual       CPU        dry-run contact sheets (9 model-input slices + coronal/sagittal of the model's volume)
                                   of pick.smoke_volumes(extra=True) (the smoke cases + one volume per further (header
                                   code, flip_z) combination; >= 3) and a CT-RATE reference -> <derived>/medgemma15_4b/
                                   visual_check (in-house image data stays under cfg["derived"]). Not a gate
                                   (fire-and-forget); look at it with CHECK.txt. Done = stamped with the current zfix
                                   table's sha256 (a new table re-renders the sheets).
  medgemma.gen.s<i>     GPU 22 GB  --shard i/N of the 2,953 volumes (N = 12) -> runs/external_baselines/inhouse/medgemma15_4b
                                   Exit 1 (volumes failed, not yet tolerated) re-runs the runner once right away; a
                                   volume that fails again is a recorded failure (parts/<i>of<N>.failed.tsv,
                                   inhouse_rerun/shard_failures.py). Done = every shard volume has a row or is a recorded
                                   failure (<= max(1, 1%) of the shard) AND no row in the out dir was made with another
                                   flip_z than the current table (else the shard runs, exits 3, and blocks the merge).
  medgemma.merge        CPU        deps: the shards + vista_zfix.sanity (orientation gate; generation does not wait).
                                   Coverage + zfix-consistency check (>= 99.5% of the cohort, i.e. <= max(1, 0.5%)
                                   missing; MEDGEMMA_ALLOW_MISSING=<n> overrides; <out>/merge_check.json, missing.tsv),
                                   python3 -m common.cohort --merge inhouse <out> (reports.csv + rate_arm.csv: the written
                                   volumes only, no padding; scoring pads missing volumes as empty reports)

Memory (CT-RATE run, raw.jsonl): 8.01 GiB weights, peak max_memory_allocated 17.11 GiB at every volume (input is always
85 x 256 image tokens = 22,496 tokens; in-house volumes have >= 117 slices so the same 85 are sampled); reserved + CUDA
context about 19-20 GiB -> 22 GB per process: 4 fit on a 94 GB H100 NVL if nothing else runs there, 3 next to an 8B arm.
Time: CT-RATE mean 24.6 s/volume (32% of volumes loop to 2,000 tokens, ~62 s each) -> ~20 process-hours for 2,953;
12 shards ~1.7 h each when alone on a GPU, ~3-5 h when 3-4 share a GPU with other arms (batch-1 decode is mostly
launch-bound, so packing scales well; unmeasured for in-house).

Data governance: every in-house job (smoke, visual, gen) runs with TMPDIR/TEMP/TMP = <derived>/medgemma15_4b/tmp
(group-only, set after env.sh, whose TMPDIR is under baselines/_work) and MEDGEMMA_DERIVED_ROOT = cfg["derived"]
(infer_inhouse.py refuses an in-house --dump-dir outside it). Generation writes text only (parts/*.csv, *.jsonl).

cfg extras (optional): medgemma_shards (12), medgemma_gpu_gb (22), medgemma_hf_home (the cache),
zfix_job (name of the job that (re)builds cfg["zfix"], as in arms/clinfusion.py) or zfix_deps (list); the smoke /
visual / gen jobs must not start before the table is final.
"""
from __future__ import annotations

import shlex
import sys
from pathlib import Path

_EB = str(Path(__file__).resolve().parents[2])           # baselines/ (same import style as arms/clinfusion.py)
if _EB not in sys.path:
    sys.path.insert(0, _EB)
from inhouse_rerun import registry  # noqa: E402
from inhouse_rerun.jobspec import Job  # noqa: E402

KEY = "medgemma15_4b"
GROUP = "medgemma"
HF_HOME = "/workspace/data"      # holds models--google--medgemma-1.5-4b-it/snapshots/91850547...
N_SHARDS = 12
GPU_GB = 22.0
CTRATE_REF = "valid_1001_a_1.nii.gz"                     # reference sheet for the visual check (CT-RATE, not in-house)
ORIENT_GATE = "vista_zfix.sanity"                        # arms/vista_zfix.py: organ-order gate on corrected labels


def jobs(cfg):
    q = lambda p: shlex.quote(str(p))  # noqa: E731
    eb = Path(cfg["eb"])
    out = registry.out_dir(KEY)
    assert registry.ARMS[KEY]["dataset"] == "inhouse" and registry.ARMS[KEY]["module"] == "medgemma"
    merge_name = registry.ARMS[KEY]["merge_job"]                     # "medgemma.merge"
    n = int(cfg.get("medgemma_shards", N_SHARDS))
    gb = float(cfg.get("medgemma_gpu_gb", GPU_GB))
    hf = cfg.get("medgemma_hf_home", HF_HOME)
    smoke = Path(cfg["work"]) / "smoke" / KEY
    vdir = Path(cfg["derived"]) / KEY / "visual_check"
    tmp = Path(cfg["derived"]) / KEY / "tmp"
    zdeps = list(cfg.get("zfix_deps") or ([cfg["zfix_job"]] if cfg.get("zfix_job") else []))
    py = eb / "_work" / "envs" / KEY / "bin" / "python"
    chk = eb / "inhouse_rerun" / "medgemma_check.py"
    # lightweight checks (done / progress) run outside env.sh
    pre_chk = (f"cd {q(eb)} && INHOUSE_ZFIX_TABLE={q(cfg['zfix'])} PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 "
               f"PYTHONUTF8=1 {q(py)} {q(chk)}")
    zsha = f"\"$(sha256sum {q(cfg['zfix'])} | cut -d' ' -f1)\""     # orientation table fingerprint (visual stamp)
    # env = run.sh infer (run.sh:58-65) without run.sh: env.sh, offline hub, the HF cache, env_ok's clone check
    env = "\n".join([
        "set -euo pipefail",
        "unset PYTHONPATH PYTHONHOME                     # the venv's own packages only (recipe parity)",
        "unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE TRANSFORMERS_CACHE   # would override HF_HOME (the snapshot)",
        "export PYTHONUTF8=1",
        f"export HF_HOME={q(hf)}",
        f"cd {q(eb)}",
        "source medgemma15_4b/env.sh",
        f"export TMPDIR={q(tmp)}; export TEMP=\"$TMPDIR\" TMP=\"$TMPDIR\"   # in-house data: restricted tree, not _work/tmp",
        '(umask 007; mkdir -p "$TMPDIR")',
        f"export MEDGEMMA_DERIVED_ROOT={q(cfg['derived'])}   # infer_inhouse.py: in-house --dump-dir only inside",
        f"export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 INHOUSE_ZFIX_TABLE={q(cfg['zfix'])}",
        "export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8   # 12+ processes on a 384-core host; outputs unchanged (tested)",
        '_n=${GIT_CONFIG_COUNT:-0}; export "GIT_CONFIG_KEY_${_n}=safe.directory" "GIT_CONFIG_VALUE_${_n}=*" '
        'GIT_CONFIG_COUNT=$((_n + 1))   # appended: our-owned clone read from another account\'s account',
        '[ -x "$PY" ] || { echo "[medgemma] missing venv $PY (never run setup_env.sh from another account)" >&2; exit 1; }',
        '[ "$(git -C "$CLONE" rev-parse HEAD)" = "$OFFICIAL_COMMIT" ] '
        '|| { echo "[medgemma] official clone $CLONE is not at $OFFICIAL_COMMIT" >&2; exit 1; }',
    ])
    J = []
    J.append(Job(
        name=f"{GROUP}.smoke", group=GROUP, deps=zdeps, gpu_gb=gb, retries=1,
        cmd="\n".join([env,
                       '"$PY" -c "import torch, torchvision, transformers, accelerate, nibabel, pydicom, PIL"',
                       # this job only runs when smoke-check fails: start from an empty dir, else records made under an
                       # earlier zfix table trip infer_inhouse.py's stale guard (exit 3) on every retry
                       f"rm -rf -- {q(str(smoke) + '.prev')}",
                       f"if [ -e {q(smoke)} ]; then mv -- {q(smoke)} {q(str(smoke) + '.prev')}; fi",
                       f'"$PY" -u medgemma15_4b/infer_inhouse.py --pick smoke --out-dir {q(smoke)}',
                       f'"$PY" {q(chk)} smoke-check {q(smoke)}']),
        done=f"{pre_chk} smoke-check {q(smoke)} >/dev/null 2>&1",
        note="3 in-house volumes (pick.smoke_volumes) end to end on GPU; separate dir; gates the shards"))
    J.append(Job(
        name=f"{GROUP}.visual", group=GROUP, deps=zdeps, gpu_gb=0.0, retries=1,
        cmd="\n".join([env,
                       "export CUDA_VISIBLE_DEVICES=",
                       "umask 007",
                       f"mkdir -p {q(vdir / 'inhouse')} {q(vdir / 'ctrate_ref')}",
                       f"rm -f {q(vdir / 'inhouse' / 'index.tsv')} {q(vdir / 'ctrate_ref' / 'index.tsv')} "
                       f"{q(vdir / 'zfix.sha256')}",
                       f'"$PY" -u medgemma15_4b/infer_inhouse.py --dry-run --pick visual --dump-dir {q(vdir / "inhouse")}',
                       f'"$PY" -u medgemma15_4b/infer_inhouse.py --dry-run --cohort ctrate --volumes={CTRATE_REF} '
                       f'--dump-dir {q(vdir / "ctrate_ref")}',
                       f"echo {zsha} > {q(vdir / 'zfix.sha256')}     # done only for this orientation table",
                       f'echo "[medgemma.visual] contact sheets: {vdir} (see CHECK.txt)"']),
        done=(f"test -f {q(vdir / 'inhouse' / 'CHECK.txt')} && test -f {q(vdir / 'ctrate_ref' / 'CHECK.txt')} && "
              f"[ \"$(wc -l < {q(vdir / 'inhouse' / 'index.tsv')})\" -ge 3 ] && "
              f"[ \"$(cat {q(vdir / 'zfix.sha256')} 2>/dev/null)\" = {zsha} ]"),
        note=f"CPU contact sheets of the pick.smoke_volumes(extra=True) volumes + CT-RATE ref -> {vdir}"))
    for i in range(n):
        run = f'"$PY" -u medgemma15_4b/infer_inhouse.py --shard {i}/{n} --out-dir {q(out)} || rc=$?'
        J.append(Job(
            name=f"{GROUP}.gen.s{i}", group=GROUP, deps=[f"{GROUP}.smoke"], gpu_gb=gb, retries=2,
            cmd="\n".join([env, "rc=0", run,
                           # exit 1 = volumes failed in this run and are not tolerated yet: re-run them once now, so a
                           # volume that fails again becomes a recorded failure (parts/<i>of<n>.failed.tsv)
                           'if [ "$rc" = 1 ]; then echo "[medgemma] volumes failed: re-running them once"; rc=0',
                           f"  {run}", "fi",
                           'exit "$rc"']),
            done=f"{pre_chk} done {q(out)} --shard {i}/{n}",
            progress=f"{pre_chk} progress {q(out)} --shard {i}/{n}",
            note=f"shard {i}/{n} (~{-(-2953 // n)} volumes); exit 1 = volumes failed, not yet tolerated (re-run "
                 f"once, then retry resumes), 2 = 5 consecutive failures, 3 = out dir made with another zfix table"))
    J.append(Job(
        name=merge_name, group=GROUP, deps=[f"{GROUP}.gen.*", ORIENT_GATE], gpu_gb=0.0, retries=1,
        cmd="\n".join([
            "set -euo pipefail",
            f"cd {q(eb)}",
            f"export INHOUSE_ZFIX_TABLE={q(cfg['zfix'])} PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1",
            f"{q(py)} {q(chk)} complete {q(out)}",
            f"python3 -m common.cohort --merge inhouse {q(out)}",
            f"{q(py)} {q(chk)} merged {q(out)}"]),
        done=f"{pre_chk} merged {q(out)}",
        progress=f"{pre_chk} progress {q(out)}",
        note=f"{out}/reports.csv + rate_arm.csv (written volumes only; fails if > max(1, 0.5%) missing or on a "
             f"changed zfix table; missing.tsv); waits for the orientation gate"))
    return J
