"""Lobe-F1 location scoring of one zfix2_mirror arm (jobs zfix2_mirror.loc_<arm>): the launcher's scoring path for an
in-house arm (scoring/score.sh ih_stage + ih_loc), with every output inside W_m (never rate_de/arms or ci/scores):

  1 stage   scoring/tools.py stage (unchanged): W_m/out/<stem>/rate_arm.csv + one empty-report row per cohort volume
            the arm lacks -> W_m/scoring/<stem>/staged.csv (+ staged.json); the arm needs >= 99% of the 2,953 manifest
            volumes (SCORING_MIN_COVERAGE), foreign accnrs fail. --rate-out points at a path that never exists (no RATE).
  2 loc     evaluation/scores/loc/score_loc.py --datasets inhouse --only-extra --workers 16
            --out W_m/scoring/loc_<stem> --extra inhouse:<stem>=<staged.csv>   (same script, args and env as ih_loc;
            reference = the in-house reports through loc_extract, per-study study_counts records + bootstrap CIs)
  3 n-gate  loc_ci.json inhouse.<stem>.n_missing_pred == 0 (no reference study without a staged row)
  4 stamp   W_m/scoring/loc_<stem>/.stamp.json: sha256 of rate_arm.csv, staged.csv, the per-study records and
            loc_ci.json (zm.py done-loc also wants the merge current)

    <.venv python> loc.py --work W --derived D --arm global|lesion [--workers 16]
Test hooks (env): ZMIRROR_SCORE_LOC (a stand-in score_loc.py), ZMIRROR_MANIFEST (zm.MANIFEST).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zm  # noqa: E402

TOOLS = zm.IM / "scoring" / "tools.py"
SCORE_LOC = Path(os.environ.get("ZMIRROR_SCORE_LOC", str(zm.SCORES / "loc" / "score_loc.py")))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--derived", required=True)
    ap.add_argument("--arm", required=True, choices=list(zm.ARMS))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv)
    stem = zm.ARMS[a.arm]["stem"]
    tag = f"[zfix2_mirror.loc {a.arm}]"
    if not zm.done_merge(a.work, a.derived, a.arm):
        print(f"{tag} merge of {stem} not current (zm.py done-merge): re-run zfix2_mirror.merge_{a.arm}", flush=True)
        return 1
    src = zm.out_dir(a.work, a.arm) / "rate_arm.csv"
    sdir, ldir = zm.stage_dir(a.work, a.arm), zm.loc_dir(a.work, a.arm)
    (ldir / ".stamp.json").unlink(missing_ok=True)
    sdir.mkdir(parents=True, exist_ok=True)
    dst = sdir / "staged.csv"
    dst.unlink(missing_ok=True)                    # own copy: re-staged from the current rate_arm.csv every run
    rc = subprocess.run([sys.executable, str(TOOLS), "stage", "--src", str(src), "--dst", str(dst),
                         "--rate-out", str(sdir / "no_rate_out"), "--manifest", str(zm.MANIFEST),
                         "--record", str(sdir / "staged.json"),
                         "--min-frac", os.environ.get("SCORING_MIN_COVERAGE", "0.99")]).returncode
    if rc:
        print(f"{tag} staging failed (rc {rc})", flush=True)
        return 1
    for p in (ldir / "per_scan", ldir / "bootstrap"):
        shutil.rmtree(p, ignore_errors=True)
    tmp = zm.wdir(a.work) / "scoring" / "tmp"
    (tmp / "mpl").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, HF_HOME=zm.HF_HOME, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONUTF8="1", LANG="C.UTF-8", LC_ALL="C.UTF-8", MPLCONFIGDIR=str(tmp / "mpl"), TMPDIR=str(tmp),
               TOKENIZERS_PARALLELISM="false")
    env.pop("PYTHONPATH", None)
    cmd = [sys.executable, "-u", str(SCORE_LOC), "--datasets", "inhouse", "--only-extra", "--workers", str(a.workers),
           "--out", str(ldir), "--extra", f"inhouse:{stem}={dst}"]
    print(f"{tag} {' '.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, env=env).returncode
    if rc:
        print(f"{tag} score_loc.py failed (rc {rc})", flush=True)
        return 1
    ci = zm.read_json(ldir / "bootstrap" / "loc_ci.json") or {}
    res = (ci.get("inhouse") or {}).get(stem)
    recs = zm.loc_records(a.work, a.arm)
    if not res or not recs.is_file():
        print(f"{tag} no inhouse.{stem} in {ldir / 'bootstrap/loc_ci.json'} or no {recs}", flush=True)
        return 1
    if res.get("n_missing_pred") != 0:
        print(f"{tag} n-gate: {res.get('n_missing_pred')} reference studies without a staged row (expected 0)", flush=True)
        return 1
    zm.write_json(ldir / ".stamp.json", {
        "ok": True, "time": time.strftime("%F %T"), "stem": stem, "n_studies": res.get("n_studies"),
        "lobe_F1": (res.get("aware_lobe_F") or {}).get("point"), "score_loc": str(SCORE_LOC),
        "inputs": {str(src): zm.sha256(src), str(dst): zm.sha256(dst)},
        "outputs": {str(recs): zm.sha256(recs), str(ldir / "bootstrap" / "loc_ci.json"):
                    zm.sha256(ldir / "bootstrap" / "loc_ci.json")}})
    print(f"{tag} OK: {res.get('n_studies')} studies, lobe F1 {(res.get('aware_lobe_F') or {}).get('point')} -> {recs}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
