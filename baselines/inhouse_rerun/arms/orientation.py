"""Orientation check of the in-house NIfTIs (group orientation): one CPU job, NOT a gate.

  orientation.check   CPU   orientation_check.py with the lexpert venv (nibabel, pydicom, pandas, matplotlib): header
                            axcodes of all 2,953 volumes, a sample's VISTA organ order and coronal sheet, and a DICOM
                            pixel match of a few volumes against orientation/zfix.tsv (dicom_agrees_with_zfix per volume,
                            one verdict line). Text -> <work>/orientation/summary.{json,txt,tsv}, axcodes.json; the
                            coronal sheet shows CT pixels -> <derived>/orientation/coronal_sheet.png (restricted tree);
                            TMPDIR and MPLCONFIGDIR under <derived>/tmp. DICOM read problems are recorded, never fatal.
                            Done = summary.json complete and newer than the zfix table (a new table re-runs it).
                            Nobody waits on it (the orientation gate is vista_zfix.sanity); `run.sh status` prints its
                            verdict, RESULTS.md shows it under Gates, and scoring.summary takes it as an "after" dep.
cfg extras (optional): zfix_job / zfix_deps (job(s) that (re)build cfg["zfix"], as in the other arms).
"""
from __future__ import annotations

import shlex
import sys
from pathlib import Path

_EB = str(Path(__file__).resolve().parents[2])
if _EB not in sys.path:
    sys.path.insert(0, _EB)
from inhouse_rerun.jobspec import Job  # noqa: E402

GROUP = "orientation"
PY = "/workspace/.venvs/lexpert/bin/python"
# done: a complete summary written after the current table (stdlib, launcher python3)
DONE = ("import json, os, sys; p, z = sys.argv[1:3]; d = json.load(open(p)); "
        "sys.exit(0 if d.get('complete') is True and os.path.getmtime(p) > os.path.getmtime(z) else 1)")


def summary_path(cfg):
    return Path(cfg["work"]) / "orientation" / "summary.json"


def jobs(cfg):
    q = lambda p: shlex.quote(str(p))  # noqa: E731
    im = Path(cfg["eb"]) / "inhouse_rerun"
    der = Path(cfg["derived"])
    tmp, png = der / "tmp" / "orientation", der / "orientation"
    summ = summary_path(cfg)
    zdeps = list(cfg.get("zfix_deps") or ([cfg["zfix_job"]] if cfg.get("zfix_job") else []))
    cmd = "\n".join([
        "set -euo pipefail",
        "umask 007                                       # coronal sheet + temp files: group-only, restricted tree",
        f"export TMPDIR={q(tmp)} TEMP={q(tmp)} TMP={q(tmp)} MPLCONFIGDIR={q(tmp / 'mpl')} PYTHONNOUSERSITE=1",
        f"mkdir -p {q(tmp / 'mpl')} {q(png)}",
        f"{q(PY)} -u {q(im / 'orientation_check.py')} --zfix {q(cfg['zfix'])} --out-dir {q(summ.parent)} "
        f"--png-dir {q(png)} --derived-root {q(der)}",
    ])
    return [Job(name="orientation.check", group=GROUP, deps=zdeps, cmd=cmd, retries=1,
                done=f"python3 -c {q(DONE)} {q(summ)} {q(cfg['zfix'])} 2>/dev/null",
                note="NOT a gate: header codes, VISTA organ order and DICOM pixels vs zfix.tsv -> orientation/summary.json "
                     "(verdict in status / RESULTS.md); coronal sheet under derived")]
