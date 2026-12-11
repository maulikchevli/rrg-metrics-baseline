"""zfix_seg: TotalSegmentator effusion masks + LUNA16 nodule masks for all 2,953 in-house test scans, re-made on
orientation-corrected input (the stored masks in /workspace/data/inhouse saw the 2,449 flip_z=1 scans
upside down). Outputs: zfix/seg/paths.py lung_mask_dir(acc) = cfg["derived"]/zfix_seg/lung_masks/<acc>/ with the old
tree's file names, dtypes and grid conventions, in the corrected world frame. Details: zfix/seg/README.md.

Recipe = the stored runs, unchanged (zfix/seg/recipe.py; the run_effusion_fast.py / run_nodule_fast.py executed from
their pinned original source with one inserted call, orient.fix_affine before the runners' own header reorientation;
zfix/seg/patchrun.py). No stem / table row: these are inputs of the imaging (lesion) and symbolic components, which
depend on zfix_seg.sanity.

Jobs (group zfix_seg)
  zfix_seg.plan           CPU   manifest of the 2,953 volumes (mask_dir -> lung_mask_dir), patched runner sources +
                                diffs for review (<work>/zfix_seg/patched/), pinned to the orientation table's sha256
  zfix_seg.smoke_eff      GPU   pick.smoke_volumes() through the effusion runner -> <derived>/zfix_seg/smoke/eff; gate:
  zfix_seg.smoke_nod      GPU   outputs valid on the corrected grid, per volume flip_z applied == table and the
                                anatomical signature of the MODEL INPUT upright (VISTA label put through the same
                                reorientation: liver below lungs / trachea), and vs the OLD masks (host only): old grid
                                == the raw-header formula, flip_z=0 volume reproduces the old masks (Dice >= 0.90 eff /
                                0.70 nod), LUNA16 JSON knobs equal. Gates its runner's shards.
  zfix_seg.eff.s<i>       GPU   effusion shard i/N_EFF (rows[i::n], the runner's own partition), resumable
  zfix_seg.nod.s<i>       GPU   LUNA16 shard i/N_NOD
  zfix_seg.sanity         CPU   gate for the consumers: coverage (<= max(1, 0.5%) missing, recorded failures), header
                                grids, and anatomical plausibility per flip_z group in the corrected world frame (nodule
                                share inside the VISTA lungs, pleural effusion near the lungs and in the lower half,
                                pericardial effusion near the heart; each vs its z-mirrored control and flip_z=1 vs 0).
                                Deps: every shard + vista_zfix.sanity. Record <work>/zfix_seg/sanity.json.

Memory / time (measured, see zfix/seg/README.md "Memory and time"): Sept 2026 stored runs of the same code on this
cohort, 8 workers = 2 per H100: effusion 3.06 s / volume / worker (logs/efffast_w*.log; 2,953 in 18.9 min),
LUNA16 18.1 s / volume / worker (logs/nodfast_w*.log; 2,953 in 115 min) -> 2.5 + 14.8 GPU process-hours.
Shards: effusion 2 x ~1,477 volumes (~1.3 h each), LUNA16 10 x ~295 (~1.5 h each) at the measured rates.
GPU budgets (GPU peaks of these runners were never logged): EFF_GB / NOD_GB below come from CPU-measured peaks of the
same forward passes on the largest in-house geometry (README); every smoke / shard records torch.cuda.max_memory_reserved
in its record, and the launcher packs by max(gpu_gb, measured use, measured peak).

cfg extras (optional): zfix_seg_eff_shards (2), zfix_seg_nod_shards (10), zfix_seg_eff_gpu_gb, zfix_seg_nod_gpu_gb,
zfix_job / zfix_deps (as arms/vista_zfix.py).
"""
from __future__ import annotations

import shlex
import sys
from pathlib import Path

_EB = next(p for p in Path(__file__).resolve().parents if (p / "inhouse_rerun" / "jobspec.py").is_file())
if str(_EB) not in sys.path:
    sys.path.insert(0, str(_EB))
from inhouse_rerun.jobspec import Job  # noqa: E402
from inhouse_rerun.zfix.seg import recipe  # noqa: E402

GROUP = "zfix_seg"
N_EFF, N_NOD = 2, 10
EFF_GB, NOD_GB = 16.0, 24.0
ORIENT_GATE = "vista_zfix.sanity"
SANITY = "zfix_seg.sanity"           # the job the imaging (lesion) and symbolic components depend on
# orchestrate.EST_HOURS entries (load_jobs collects a module's EST_HOURS): priorities + dry-run simulation. Shards at the
# default N_EFF / N_NOD from the Sept rates (README "Memory and time"): effusion 1,477 x 3.06 s, LUNA16 296 x 18.1 s.
EST_HOURS = [(r"^zfix_seg\.plan$", 0.02), (r"^zfix_seg\.smoke_eff$", 0.1), (r"^zfix_seg\.smoke_nod$", 0.15),
             (r"^zfix_seg\.eff\.s\d+$", 1.3), (r"^zfix_seg\.nod\.s\d+$", 1.5), (r"^zfix_seg\.sanity$", 0.4)]


def exports(cfg):
    """Environment shared by the jobs and their done / progress checks (paths only, no data)."""
    q = lambda p: shlex.quote(str(p))  # noqa: E731
    work, derived = Path(cfg["work"]), Path(cfg["derived"])
    vz = work / "vista_zfix"
    return ("unset ZFIX_SEG_TEST ZFIX_SEG_TEST_FAKE ZFIX_SEG_TEST_DEVICE ZFIX_SEG_PY ZFIX_SEG_N ZFIX_SEG_SRC_MANIFEST "
            "ZFIX_SEG_SIGNATURE && "     # test hooks of seg_zfix.py / patchrun.py: never inherited by a real job
            f"export INHOUSE_ZFIX_TABLE={q(cfg['zfix'])} ZFIX_SEG_WORK={q(work / GROUP)} IM_DERIVED={q(derived)} "
            f"ZFIX_SEG_ROOT={q(derived / GROUP)} VISTA_ZFIX_WORK={q(vz)} VISTA_ZFIX_INDEX={q(vz / 'index.tsv')}")


def jobs(cfg):
    q = lambda p: shlex.quote(str(p))  # noqa: E731
    seg = Path(cfg["eb"]) / "inhouse_rerun" / "zfix" / "seg"
    tmp = Path(cfg["derived"]) / GROUP / "tmp"
    n_eff = int(cfg.get("zfix_seg_eff_shards", N_EFF))
    n_nod = int(cfg.get("zfix_seg_nod_shards", N_NOD))
    gb = {"eff": float(cfg.get("zfix_seg_eff_gpu_gb", EFF_GB)), "nod": float(cfg.get("zfix_seg_nod_gpu_gb", NOD_GB))}
    zdeps = list(cfg.get("zfix_deps") or ([cfg["zfix_job"]] if cfg.get("zfix_job") else []))
    env = "\n".join([
        "set -euo pipefail",
        "unset PYTHONPATH PYTHONHOME                     # the runners' venv only (recipe parity)",
        exports(cfg),
        f"export TMPDIR={q(tmp)}; export TEMP=\"$TMPDIR\" TMP=\"$TMPDIR\" MPLCONFIGDIR=\"$TMPDIR/mpl\"   # in-house data: "
        "restricted tree",
        "umask 007",
        'mkdir -p "$MPLCONFIGDIR"',
        " ".join(["export"] + [f"{k}={q(v)}" for k, v in recipe.RECIPE_ENV.items()]) + "   # run_*_fast.sh",
        "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1",
        f'[ -x {q(recipe.VPY)} ] || {{ echo "[zfix_seg] missing interpreter {recipe.VPY}" >&2; exit 1; }}',
        f"cd {q(seg)}",
    ])
    drv = f"{q(recipe.VPY)} -u seg_zfix.py"
    chk = f"cd {q(seg)} && {exports(cfg)} && python3 seg_zfix.py"      # done / progress: launcher python3 (numpy)
    J = [Job(name=f"{GROUP}.plan", group=GROUP, deps=zdeps, retries=1,
             cmd="\n".join([env, f"{drv} plan"]), done=f"{chk} plan --check",
             note="zfix_seg manifest (2,953 -> zfix_seg/lung_masks) + patched runner sources / diffs")]
    for kind, n, what in (("eff", n_eff, "TS effusion"), ("nod", n_nod, "LUNA16 nodules")):
        J.append(Job(name=f"{GROUP}.smoke_{kind}", group=GROUP, deps=[f"{GROUP}.plan", ORIENT_GATE], gpu_gb=gb[kind],
                     retries=1, cmd="\n".join([env, f"{drv} smoke --kind {kind}"]),
                     done=f"{chk} smoke --kind {kind} --check",
                     note=f"{what} on pick.smoke_volumes(): corrected grid, flip_z, model-input signature, vs old masks"))
        for i in range(n):
            J.append(Job(name=f"{GROUP}.{kind}.s{i}", group=GROUP, deps=[f"{GROUP}.plan", f"{GROUP}.smoke_{kind}"],
                         gpu_gb=gb[kind], retries=2,
                         cmd="\n".join([env, f"{drv} shard --kind {kind} --shard {i}/{n}"]),
                         done=f"{chk} shard --kind {kind} --shard {i}/{n} --check",
                         progress=f"{chk} shard --kind {kind} --shard {i}/{n} --status",
                         note=f"{what} on orientation-corrected input, shard {i}/{n} (~{-(-2953 // n)} volumes)"))
    J.append(Job(name=SANITY, group=GROUP, deps=[f"{GROUP}.eff.*", f"{GROUP}.nod.*", ORIENT_GATE], cpu_heavy=True,
                 retries=1, cmd="\n".join([env, f"{drv} sanity --workers 16"]), done=f"{chk} sanity --check",
                 note="gate: coverage, corrected grids, lesion-vs-VISTA anatomy per flip_z group (consumers wait)"))
    return J
