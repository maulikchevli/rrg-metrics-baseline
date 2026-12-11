"""Scoring jobs for every arm in registry.ARMS (all stages implemented in scoring/score.sh; see its header).

In-house arm (dataset "inhouse", stem s, after its merge job):
  scoring.ih_<s>.stage    CPU    rate_arm.csv + one empty-report row per cohort volume the arm lacks -> rate_de/arms/<s>.csv
                                 (written once; FAILS if a different file is there or rate_out/rate_<s> exists without it);
                                 the arm needs >= 99% of the 2,953 volumes (env SCORING_MIN_COVERAGE), foreign accnrs fail;
                                 staged.json: n_generated, n_padded_missing, n_empty, the padded list (tools.py docstring:
                                 how RATE / CTFB / location treat a padded row)
  scoring.ih_<s>.rate87   excl.  German RATE-87: run_german_f1.sh (imaging_ofix batch-8192 shim if it still equals the script plus that flag), under runs/external_baselines/judge.lock, after any other RATE run,
                                 once every GPU has 60 GiB free, after scoring.canary_ih passed; gate: every staged study
                                 answered (SCORING_RATE_MIN_FRAC, default 1.0 as in every stored run; RATE itself accepts
                                 90%), else rate_out/rate_<s> is removed so the retry re-runs it.  ~20-35 min
  scoring.ih_<s>.labels   CPU    score_inhouse_arms.py meas,rate87,crg (INHOUSE_RECORDS_DIR=records_test_v2) -> ci/scores/
                                 inhouse_missing_<s>; n-gates: RATE-87 and measurement over the 2,953 cohort studies.  ~2 min
  scoring.ih_<s>.ctfb     excl.  score_inhouse_arms.py ctfb under rerun_fix/judged.sh (SERVED= ; 4 vLLM judges at
                                 SCORING_JUDGE_UTIL) -> same dir (needs only the staged CSV, not RATE).  ~10-30 min
  scoring.ih_<s>.loc      CPU    score_loc.py --datasets inhouse --only-extra -> ci/scores/loc_inhouse_missing_<s>; n-gate: no
                                 reference study without a prediction row.  ~2 min
  scoring.ih_<s>.paper    CPU    paper_metrics.py ih: A2 macro-F1/CRG, A3 side/lobe/seg, B1 sizes/bin, A3 measurement, all
                                 with chance and gain; BLEU/ROUGE only for German writers; collapse; flip_z strata ->
                                 inhouse_rerun/paper_metrics/ih_<s>.  ~1 min
CT-RATE arm (dataset "ctrate"):
  scoring.ct_<s>.stage    CPU    reports.csv + one empty-report row per missing volume -> scoring/ct_<s>/reports.csv (>= 99%
                                 of the 1,564 volumes); the stages below read this copy
  scoring.ct_<s>.cpu      CPU    score_csv_arms.py -> ci/scores/ci_ctrate_missing_<s> (RadBERT on CPU); n-gate 1,564.  ~3 min
  scoring.ct_<s>.loc      CPU    score_loc.py --datasets ctrate --only-extra -> ci/scores/loc_ctrate_missing_<s>; n-gate
  scoring.ct_<s>.ctfb     excl.  paper row only (calibration arms: cfg scoring_ctfb_calib / env SCORING_CTFB_CALIB=1):
                                 CT-FineBench + its chance input (paper C3 derangement) via score_ctfb.py under judged.sh
                                 (SERVED=qwen) -> ci/ctfb_missing_<s>, then c3.json (score, null, gain).  ~5-10 min
  scoring.ct_<s>.paper    CPU    paper_metrics.py ct (t2 columns with gains) -> paper_metrics/ct_<s>
Global:
  scoring.canary_ih             excl., no deps, retries 0: judge canary (scoring/canary.py, as runs/nvreason_ct_inhouse/
                                canary.py): the first 200 stored reports of anat_noft_imgfix through the same RATE script
                                under a fresh dated stem; per-label agreement with the stored answers >= 0.97 on >= 180
                                reports. Every ih_<s>.rate87 depends on it; a failure blocks all in-house RATE scoring and
                                RESULTS.md prints why.  ~10 min
  scoring.check_ih / check_ct   CPU, no deps: stored rows (in-house Astra/MedARC/Ker-VLJEPA-3B; CT-RATE ClinFusion/Reg2RG/
                                AdaRAG-CT + C3 entry + null input) re-scored through the same path; exit 1 if any value
                                differs (measured 2026-11-22 in the sandbox: 8,235 and 7,573 values, 0 differ)
  scoring.strata_stored         CPU, no deps: flip_z-stratified Side / Lobe / macro-F1 of the stored in-house rows (strata.py
                                --stored-only) -> inhouse_rerun/strata_stored.{md,json}.  ~1 min
  scoring.summary               RESULTS.md (runs/external_baselines/inhouse_rerun/RESULTS.md) and RESULTS_rows.tex (paste-
                                ready t3 / t2 rows). Every stage also rewrites them when it ends, so arms that fail or never
                                finish show as missing (with the gate that blocked them) and block nobody; the summary
                                job's deps are "after" deps (orchestrate.AFTER_DEP_JOBS), orientation.check and the soft
                                reg2rg.gate_ct among them.

Every job: done = `score.sh done <stage> <stem>` (stamp of the inputs' sha256 + outputs present), progress = `score.sh
progress ...`. Exclusive jobs need all GPUs (no other job of this launcher); gpu_gb is per GPU (RATE: sglang takes 0.85 x free
memory, ~81 GB when idle, needs >= 60; judges: GPU_MEM_UTIL x total, judged.sh wants util x total + 2 GiB free and the
orchestrator adds the 2 GiB). cfg extras (optional): scoring_rate_batch (8192), scoring_ctfb_calib (False),
scoring_judge_util (0.5); env SCORING_RATE_BATCH / SCORING_JUDGE_UTIL override them.
"""
from __future__ import annotations

import math
import os
import shlex
import sys
from pathlib import Path

_EB = str(Path(__file__).resolve().parents[2])           # baselines/
if _EB not in sys.path:
    sys.path.insert(0, _EB)
from inhouse_rerun import registry  # noqa: E402
from inhouse_rerun.jobspec import Job  # noqa: E402

GROUP = "scoring"
RATE_GB = 60.0          # sglang --mem-fraction-static 0.85 of the FREE memory at start (~81 GB on an idle H100 NVL);
                        # >= 60 GiB free leaves ~20 GB KV (score.sh gpus_free waits for the same on every GPU)
GPU_TOTAL_MIB = 95830   # H100 NVL memory.total (nvidia-smi); judged.sh: memory.free >= util x total + 2048 MiB


def judge_gb(util: float) -> float:
    """GiB per GPU a judge stage needs (orchestrate adds EXCL_MARGIN_MIB = the 2 GiB of judged.sh's check)"""
    return math.ceil(util * GPU_TOTAL_MIB / 1024 * 10) / 10


def jobs(cfg):
    q = lambda p: shlex.quote(str(p))  # noqa: E731
    sh = Path(cfg["eb"]) / "inhouse_rerun/scoring/score.sh"
    calib_ctfb = bool(cfg.get("scoring_ctfb_calib")) or os.environ.get("SCORING_CTFB_CALIB") == "1"
    util = float(os.environ.get("SCORING_JUDGE_UTIL") or cfg.get("scoring_judge_util", 0.5))
    jgb = judge_gb(util)
    base = {"RATE_DIR": cfg["rate_dir"], "GPUS": ",".join(str(g) for g in cfg["gpus"]), "SCORING_RUNS": cfg["runs"],
            "SCORING_WORK": cfg["work"],
            "SCORING_RATE_BATCH": str(os.environ.get("SCORING_RATE_BATCH") or cfg.get("scoring_rate_batch", 8192)),
            "SCORING_JUDGE_UTIL": f"{util:g}"}
    if calib_ctfb:
        base["SCORING_CTFB_CALIB"] = "1"

    def env(extra=None):
        return " ".join(f"{k}={q(v)}" for k, v in {**base, **(extra or {})}.items())

    def job(name, stage, stem, deps, extra=None, **kw):
        e = env(extra)
        s = f" {q(stem)}" if stem else ""
        return Job(name=name, group=GROUP, deps=deps, cmd=f"{e} bash {q(sh)} run {stage}{s}",
                   done=None if stage in ("check_ih", "check_ct", "summary") else f"{e} bash {q(sh)} done {stage}{s}",
                   progress=f"{e} bash {q(sh)} progress {stage}{s}", **kw)

    # summary "after" deps: every terminal scoring job + the orientation check (arms/orientation.py; its verdict goes into
    # RESULTS.md) + the soft Reg2RG reproduction gate (no scoring job waits for it and it is no score.sh stage, so nothing
    # else refreshes RESULTS.md with its flag; every other gate record summary.py reads is upstream of a scoring job)
    J, final = [], ["scoring.canary_ih", "scoring.strata_stored", "orientation.check", "reg2rg.gate_ct"]
    for key, a in registry.ARMS.items():
        st = registry.stem(key)
        src = {"SCORING_SRC": str(registry.out_dir(key)), "SCORING_DISPLAY": a["display"]}
        merge = a["merge_job"]
        if a["dataset"] == "inhouse":
            t = f"scoring.ih_{st}"
            J += [job(f"{t}.stage", "ih_stage", st, [merge], src, note=f"{a['display']}: stage rate_arm.csv into rate_de/arms"),
                  job(f"{t}.rate87", "ih_rate87", st, [f"{t}.stage", "scoring.canary_ih"], src, exclusive=True,
                      gpu_gb=RATE_GB, note=f"{a['display']}: German RATE-87 (sglang dp=4), ~20-35 min"),
                  job(f"{t}.labels", "ih_labels", st, [f"{t}.rate87"], src, note="RATE-87 / CRG / measurement CIs"),
                  job(f"{t}.ctfb", "ih_ctfb", st, [f"{t}.stage"], src, exclusive=True, gpu_gb=jgb,
                      note=f"{a['display']}: German CT-FineBench, 4 judges, ~10-30 min"),
                  job(f"{t}.loc", "ih_loc", st, [f"{t}.stage"], src, cpu_heavy=True, note="localization CIs"),
                  job(f"{t}.paper", "ih_paper", st, [f"{t}.labels"], src, cpu_heavy=True,
                      note="paper scorers (t3 columns with gains)")]
            final += [f"{t}.paper", f"{t}.ctfb", f"{t}.loc"]
        else:
            t = f"scoring.ct_{st}"
            J += [job(f"{t}.stage", "ct_stage", st, [merge], src, note=f"{a['display']}: reports.csv padded to 1,564"),
                  job(f"{t}.cpu", "ct_cpu", st, [f"{t}.stage"], src, cpu_heavy=True,
                      note=f"{a['display']}: RadBERT / CRG / lexical / measurement (CPU)"),
                  job(f"{t}.loc", "ct_loc", st, [f"{t}.stage"], src, cpu_heavy=True, note="localization CIs"),
                  job(f"{t}.paper", "ct_paper", st, [f"{t}.cpu"], src, cpu_heavy=True,
                      note="paper scorers (t2 columns with gains)")]
            final += [f"{t}.paper", f"{t}.loc"]
            if a.get("paper_row") or calib_ctfb:
                J.append(job(f"{t}.ctfb", "ct_ctfb", st, [f"{t}.stage"], src, exclusive=True, gpu_gb=jgb,
                             note=f"{a['display']}: CT-FineBench + chance input, 4 judges, ~5-10 min"))
                final.append(f"{t}.ctfb")
    J += [job("scoring.canary_ih", "canary_ih", None, [], exclusive=True, gpu_gb=RATE_GB, retries=0,
              note="judge canary: 200 stored in-house reports through the arms' RATE script must reproduce the stored "
                   "answers (blocks every RATE-87 stage)"),
          job("scoring.strata_stored", "strata_stored", None, [], cpu_heavy=True,
              note="flip_z-stratified Side / Lobe / macro-F1 of the stored in-house rows (strata_stored.md)"),
          job("scoring.check_ih", "check_ih", None, [], cpu_heavy=True,
              note="stored in-house rows through the paper-metric path (must give 0 differing values)"),
          job("scoring.check_ct", "check_ct", None, [], cpu_heavy=True,
              note="stored CT-RATE rows + CTFB chance through the same path (0 differing values)"),
          job("scoring.summary", "summary", None, final, retries=2,
              note="RESULTS.md; run after all scoring jobs settle (deps are 'after' deps: also when some failed)")]
    return J
