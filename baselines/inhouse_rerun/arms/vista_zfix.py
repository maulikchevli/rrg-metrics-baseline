"""VISTA-3D re-run on orientation-corrected in-house test volumes ("vista_zfix"; shared by Reg2RG and AdaRAG-CT).

Why: the original in-house labels (/workspace/data/vista_multilabels/inhouse_test) were made on header-oriented input; for the
flip_z == 1 volumes of the orientation table (~83%) VISTA saw the scans upside down (lobes swapped, heart median 140 vs
564 mL). Consumers get the right label per volume from inhouse_rerun/vista_labels.py:label_path().

Jobs (group vista_zfix)
  vista_zfix.plan        CPU   index.tsv: which label each volume uses (re-segment: flip_z == 1, or orig label missing /
                               not on the NIfTI grid); pinned to the orientation table's sha256 (a new table -> re-plan).
  vista_zfix.seg.s<i>    GPU   N_SEG single-GPU workers, static partition of the re-segment list. Same bundle / configs /
                               weights / venv as the original labels (the NV-Segment-CT, everything mode, uint8, 255 =
                               NaN fill); input = staged symlinks read through vista_shim/sitecustomize.py (orient.load:
                               corrected affine, no image copies); output verified (shape, affine == corrected, uint8) and
                               moved to vista_labels.ZFIX_DIR/<accnr>/<accnr>_trans.nii.gz. A volume VISTA cannot do is
                               retried alone, then listed (<= max(1, 1%) per shard tolerated).
  vista_zfix.sanity      CPU   organ-order gate on every label in use (2,953): lobes must agree with the tissue-following
                               organs (trachea/lungs above liver) in the label's world frame, heart >= 100 mL; passes only
                               if >= 95% overall and >= 95% of re-segmented volumes pass, re-segmented median heart
                               >= 350 mL, liver right of spleen >= 95%. Downstream (Reg2RG prep_inhouse / smoke_inhouse,
                               AdaRAG smoke_inhouse / feat_inhouse) waits. Record <work>/vista_zfix/sanity.json: passed + reasons,
                               per criterion value / threshold / pass / margin, pass rates by source and by (NIfTI header
                               code, flip_z); the log ends with a one-line verdict.

GPU memory: VISTA keeps the native volume + 117-class logits at 1.5 mm on the GPU; the original in-house runs used
2 workers per H100; budget 28 GB per worker (the plan's ~28 GB worst case on huge native volumes). Original in-house run
speed ~3.5-4 s/volume per worker (inhouse_train logs) -> ~2,450 volumes / 8 workers ~ 20-40 min.
cfg extras (optional): zfix_job / zfix_deps (job(s) that (re)build cfg["zfix"]), vista_seg_shards (8), vista_gpu_gb (28).
"""
from __future__ import annotations

import shlex
import sys
from pathlib import Path

_EB = str(Path(__file__).resolve().parents[2])
if _EB not in sys.path:
    sys.path.insert(0, _EB)
from inhouse_rerun.jobspec import Job  # noqa: E402

GROUP = "vista_zfix"
VISTA_PY = "/workspace/code/evaluation/.venv_vista/bin/python"
N_SEG = 8
GPU_GB = 28.0


def env_prefix(cfg):
    """Exports shared by every job that reads the VISTA label index (Reg2RG, AdaRAG may reuse it)."""
    q = lambda p: shlex.quote(str(p))  # noqa: E731
    w = Path(cfg["work"]) / "vista_zfix"
    return (f"export INHOUSE_ZFIX_TABLE={q(cfg['zfix'])} VISTA_ZFIX_WORK={q(w)} VISTA_ZFIX_INDEX={q(w / 'index.tsv')}; ")


def jobs(cfg):
    q = lambda p: shlex.quote(str(p))  # noqa: E731
    im = Path(cfg["eb"]) / "inhouse_rerun"
    n = int(cfg.get("vista_seg_shards", N_SEG))
    gb = float(cfg.get("vista_gpu_gb", GPU_GB))
    zdeps = list(cfg.get("zfix_deps") or ([cfg["zfix_job"]] if cfg.get("zfix_job") else []))
    pre = env_prefix(cfg) + f"cd {q(im)} && "
    vz = f"{VISTA_PY} vista_zfix.py"
    J = [Job(name="vista_zfix.plan", group=GROUP, deps=zdeps, cmd=pre + f"{vz} plan --workers 16",
             done=pre + f"{vz} plan --check", retries=1,
             note="which VISTA label each in-house volume uses (re-segment flip_z=1 / bad orig labels)")]
    for i in range(n):
        J.append(Job(name=f"vista_zfix.seg.s{i}", group=GROUP, deps=["vista_zfix.plan"], gpu_gb=gb, retries=1,
                     cmd=pre + f"{vz} seg --shard {i}/{n}", done=pre + f"{vz} seg --shard {i}/{n} --check",
                     progress=pre + f"{vz} seg --shard {i}/{n} --status",
                     note=f"VISTA everything-mode on orientation-corrected input, shard {i}/{n}"))
    J.append(Job(name="vista_zfix.sanity", group=GROUP, deps=["vista_zfix.seg.*"], cpu_heavy=True, retries=1,
                 cmd=pre + f"{vz} sanity --workers 16", done=pre + f"{vz} sanity --check",
                 note="gate: lobes agree with tissue organs + heart volume on >=95% of labels in use"))
    return J
