"""zfix2_seg (phase 2, TRAIN cohort): orientation table + orientation-corrected VISTA labels + effusion / nodule masks of
the in-house train cohort, the inputs the imaging (COLIPRI ft12) and symbolic (LoRA) re-trains rebuild from.
Phase 1 (test cohort) did the same with orientation/zfix.tsv, vista_zfix and zfix_seg; this group reuses that code
unchanged through thin wrappers in zfix2/seg/ that export the train env (train_env.TRAIN_ENV) and replace the few
functions that read a test-cohort file with no override. Details: zfix2/seg/README.md.

Jobs (group zfix2_seg)
  zfix2_seg.table           CPU   TABLE_JOB. train_table.py: TRAIN_TABLE (accnr, flip_z, source) for all 3,091 train-cohort
                                  accnrs: vista_content_table.one on the ORIGINAL train VISTA labels + make_zfix.py's rule;
                                  report-only accnrs (no label, no NIfTI) by header-code majority, header code from the NPZ
                                  their tokens came from. Gate (fails the job, table untouched): coverage 100%, L,P,I flip
                                  rate >= 0.95 (test 0.9996), L,P,S <= 0.05, content share >= 0.90, header codes agree.
  zfix2_seg.vista_plan      CPU   vista_zfix.py plan on MANIFEST_TRAIN -> VISTA_TRAIN_INDEX (re-segment flip_z=1 and
                                  missing / off-grid original labels), pinned to TRAIN_TABLE's sha256
  zfix2_seg.vista.s<i>      GPU   VISTA everything-mode on orientation-corrected input, shard i/N_VISTA -> VISTA_TRAIN_ZFIX
  zfix2_seg.vista_sanity    CPU   VISTA_GATE. vista_zfix.py sanity on the 3,038 train labels in use (phase-1 criteria)
  zfix2_seg.plan            CPU   seg_zfix.py plan: 3,038-row manifest (mask_dir -> SEG_ROOT/lung_masks/<acc>), patched
                                  runner sources, pinned to TRAIN_TABLE + runner shas
  zfix2_seg.smoke_eff/_nod  GPU   pick.smoke_volumes() of the train table/codes through each runner; corrected grid, flip_z,
                                  model-input anatomy (train VISTA label), flip_z=0 volume reproduces the stored train
                                  masks (/workspace/data/inhouse). Gates that runner's shards.
  zfix2_seg.eff.s<i>        GPU   TotalSegmentator effusion shard i/N_EFF (rows[i::n]), resumable
  zfix2_seg.nod.s<i>        GPU   LUNA16 shard i/N_NOD
  zfix2_seg.sanity          CPU   SEG_GATE. seg_zfix.py sanity (coverage <= max(1, 0.5%) missing, grids, lesion-vs-VISTA
                                  anatomy per flip_z group; phase-1 criteria) -> SEG_WORK/sanity.json
The 53 report-only accnrs get table rows only: no VISTA label (not in VISTA_TRAIN_INDEX) and no lung_masks dir, exactly as
in the stored train data (they never had a NIfTI); consumers must treat them as phase 1's stored pipeline did.

Memory / time (phase 1, test cohort, 2026-11-22/23, same code): VISTA 306 volumes / shard in ~30 min (8 shards, up to 3
per GPU; nvidia-smi peaks 37-76 GiB per process with VISTA_NO_EMPTY_CACHE, budget 28 GiB as phase 1 ran it); vista sanity
2,953 labels in 33 min (16 workers); effusion 1,477 / shard in ~2.2 h (peak 2.5-3.1 GiB), LUNA16 296 / shard in ~1.1 h
(peak 14-16 GiB), smokes 1.5 / 16 min, seg sanity 13 min. Train: ~2,500 flip_z=1 + bad labels to re-segment, 3,038 for
eff / nod -> 8 x ~315 VISTA, 6 x ~507 eff, 12 x ~254 nod.
cfg extras (optional): zfix2_seg_vista_shards (8), zfix2_seg_eff_shards (6), zfix2_seg_nod_shards (12),
zfix2_seg_vista_gpu_gb (28), zfix2_seg_eff_gpu_gb (16), zfix2_seg_nod_gpu_gb (24), zfix2_seg_table_workers (48).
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
from inhouse_rerun.zfix2 import train_env as T  # noqa: E402
from inhouse_rerun.zfix2.seg import common as C  # noqa: E402

GROUP = "zfix2_seg"
VISTA_PY = "/workspace/code/evaluation/.venv_vista/bin/python"   # = arms/vista_zfix.VISTA_PY
N_VISTA, N_EFF, N_NOD = 8, 6, 12
VISTA_GB, EFF_GB, NOD_GB = 28.0, 16.0, 24.0
TABLE_WORKERS = 48
TABLE_JOB, VISTA_GATE, SEG_GATE = T.TABLE_JOB, T.VISTA_GATE, T.SEG_GATE
# orchestrate.EST_HOURS entries (load_jobs collects them): phase-1 measurements scaled to the train shard sizes
EST_HOURS = [(r"^zfix2_seg\.table$", 0.3), (r"^zfix2_seg\.vista_plan$", 0.05), (r"^zfix2_seg\.vista\.s\d+$", 0.6),
             (r"^zfix2_seg\.vista_sanity$", 0.6), (r"^zfix2_seg\.plan$", 0.02), (r"^zfix2_seg\.smoke_eff$", 0.05),
             (r"^zfix2_seg\.smoke_nod$", 0.3), (r"^zfix2_seg\.eff\.s\d+$", 0.8), (r"^zfix2_seg\.nod\.s\d+$", 1.0),
             (r"^zfix2_seg\.sanity$", 0.25)]
_TEST_HOOKS = ("ZFIX_SEG_TEST ZFIX_SEG_TEST_FAKE ZFIX_SEG_TEST_DEVICE ZFIX_SEG_PY ZFIX_SEG_SIGNATURE ZFIX2_SEG_TEST "
               "VISTA_PY VISTA_REPO")


def _q(p):
    return shlex.quote(str(p))


def _exports(env):
    """unset the phase-1 test hooks, export the train env (values have no spaces / quotes: train_env.export_line)"""
    return f"unset {_TEST_HOOKS} && export " + " ".join(f"{k}={_q(v)}" for k, v in env.items())


def jobs(cfg):
    zd = Path(cfg["eb"]) / "inhouse_rerun" / "zfix2" / "seg"
    n_vista = int(cfg.get("zfix2_seg_vista_shards", N_VISTA))
    n_eff = int(cfg.get("zfix2_seg_eff_shards", N_EFF))
    n_nod = int(cfg.get("zfix2_seg_nod_shards", N_NOD))
    gb = {"vista": float(cfg.get("zfix2_seg_vista_gpu_gb", VISTA_GB)),
          "eff": float(cfg.get("zfix2_seg_eff_gpu_gb", EFF_GB)), "nod": float(cfg.get("zfix2_seg_nod_gpu_gb", NOD_GB))}
    workers = int(cfg.get("zfix2_seg_table_workers", TABLE_WORKERS))
    J = []

    # ---------------------------------------------------------------------------------------------------- table
    ttmp = T.SEG_ROOT / "tmp" / "table"
    J.append(Job(name=TABLE_JOB, group=GROUP, deps=[], retries=1, cpu_heavy=True,
                 cmd="\n".join(["set -euo pipefail", "unset PYTHONPATH PYTHONHOME", "umask 007",
                                f"export TMPDIR={_q(ttmp)}; export TEMP=\"$TMPDIR\" TMP=\"$TMPDIR\"",
                                'mkdir -p "$TMPDIR"', f"cd {_q(zd)}",
                                f"{_q(VISTA_PY)} -u train_table.py build --workers {workers}"]),
                 done=f"cd {_q(zd)} && python3 train_table.py check",
                 note="TRAIN_TABLE for 3,091 train accnrs (orig VISTA content vote + make_zfix rule; NPZ header codes for "
                      "report-only); gate: coverage, L,P,I flip rate vs test"))

    # ---------------------------------------------------------------------------------------------------- VISTA
    vpre = f"{_exports(C.VISTA_ENV)} && cd {_q(zd)} && "
    vz = f"{_q(VISTA_PY)} vista_train.py"
    J.append(Job(name=f"{GROUP}.vista_plan", group=GROUP, deps=[TABLE_JOB], retries=1,
                 cmd="set -euo pipefail\n" + vpre + f"{vz} plan --workers 16", done=vpre + f"{vz} plan --check",
                 note="which VISTA label each train volume uses (re-segment flip_z=1 / bad orig labels) -> VISTA_TRAIN_INDEX"))
    for i in range(n_vista):
        J.append(Job(name=f"{GROUP}.vista.s{i}", group=GROUP, deps=[f"{GROUP}.vista_plan"], gpu_gb=gb["vista"],
                     retries=2, cmd="set -euo pipefail\n" + vpre + f"{vz} seg --shard {i}/{n_vista}",
                     done=vpre + f"{vz} seg --shard {i}/{n_vista} --check",
                     progress=vpre + f"{vz} seg --shard {i}/{n_vista} --status",
                     note=f"VISTA everything-mode on orientation-corrected train input, shard {i}/{n_vista}"))
    J.append(Job(name=VISTA_GATE, group=GROUP, deps=[f"{GROUP}.vista.*"], cpu_heavy=True, retries=1,
                 cmd="set -euo pipefail\n" + vpre + f"{vz} sanity --workers 16", done=vpre + f"{vz} sanity --check",
                 note="gate: train lobes agree with tissue organs + heart volume on >= 95% of labels in use"))

    # ---------------------------------------------------------------------------------------------------- eff / nod
    tmp = T.SEG_ROOT / "tmp"
    env = "\n".join([
        "set -euo pipefail",
        "unset PYTHONPATH PYTHONHOME                     # the runners' venv only (recipe parity)",
        _exports(C.SEG_ENV),
        f"export TMPDIR={_q(tmp)}; export TEMP=\"$TMPDIR\" TMP=\"$TMPDIR\" MPLCONFIGDIR=\"$TMPDIR/mpl\"   # in-house data: "
        "restricted tree",
        "umask 007",
        'mkdir -p "$MPLCONFIGDIR"',
        " ".join(["export"] + [f"{k}={_q(v)}" for k, v in recipe.RECIPE_ENV.items()]) + "   # run_*_fast.sh",
        "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1",
        f'[ -x {_q(recipe.VPY)} ] || {{ echo "[zfix2_seg] missing interpreter {recipe.VPY}" >&2; exit 1; }}',
        f"cd {_q(zd)}",
    ])
    drv = f"{_q(recipe.VPY)} -u seg_train.py"
    chk = f"{_exports(C.SEG_ENV)} && cd {_q(zd)} && python3 seg_train.py"      # done / progress: launcher python3
    J.append(Job(name=f"{GROUP}.plan", group=GROUP, deps=[TABLE_JOB], retries=1,
                 cmd="\n".join([env, f"{drv} plan"]), done=f"{chk} plan --check",
                 note="train seg manifest (3,038 -> SEG_ROOT/lung_masks) + patched runner sources / diffs"))
    for kind, n, what in (("eff", n_eff, "TS effusion"), ("nod", n_nod, "LUNA16 nodules")):
        J.append(Job(name=f"{GROUP}.smoke_{kind}", group=GROUP, deps=[f"{GROUP}.plan", VISTA_GATE], gpu_gb=gb[kind],
                     retries=1, cmd="\n".join([env, f"{drv} smoke --kind {kind}"]),
                     done=f"{chk} smoke --kind {kind} --check",
                     note=f"{what} on the train smoke volumes: corrected grid, flip_z, model-input anatomy, vs stored masks"))
        for i in range(n):
            J.append(Job(name=f"{GROUP}.{kind}.s{i}", group=GROUP, deps=[f"{GROUP}.plan", f"{GROUP}.smoke_{kind}"],
                         gpu_gb=gb[kind], retries=2,
                         cmd="\n".join([env, f"{drv} shard --kind {kind} --shard {i}/{n}"]),
                         done=f"{chk} shard --kind {kind} --shard {i}/{n} --check",
                         progress=f"{chk} shard --kind {kind} --shard {i}/{n} --status",
                         note=f"{what} on orientation-corrected train input, shard {i}/{n} "
                              f"(~{-(-C.N_TRAIN_MANIFEST // n)} volumes)"))
    J.append(Job(name=SEG_GATE, group=GROUP, deps=[f"{GROUP}.eff.*", f"{GROUP}.nod.*", VISTA_GATE], cpu_heavy=True,
                 retries=1, cmd="\n".join([env, f"{drv} sanity --workers 16"]), done=f"{chk} sanity --check",
                 note="gate: train eff/nod coverage, corrected grids, lesion-vs-VISTA anatomy per flip_z group"))
    return J
