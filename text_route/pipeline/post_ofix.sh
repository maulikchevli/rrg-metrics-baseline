#!/usr/bin/env bash
# One-shot fix-ups at the end of orchestrate_ofix.py: its final "summary" job runs summarize_ofix.py, which calls this
# first (all other jobs finished, GPUs idle). Idempotent: every step has a done-marker in runs/symbolic_ofix/.post_ofix.
#  1. in-house raw-fixed arm re-made with (a) the pericardial-effusion sentence re-rendered too (its thickness moved ~6%:
#     the TS mask is now resampled onto the CT grid) and (b) all 2953 studies (export_reports.py used to drop the 49
#     accnrs starting with "_") -> RATE-87, measurement, German CTFB and localization re-scored.
#  2. CT-RATE old raw (+thr-fix) CT-FineBench on the reports its label F1 was scored on (the old table's CTFB for this
#     arm was scored on the pre-threshold-fix report dir), so the before/after CTFB is like-for-like.
#   bash post_ofix.sh        log: runs/symbolic_ofix/logs/post_ofix.log
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/ofix_lib.sh"
exec >> "$LOG/post_ofix.log" 2>&1
trap stop_judges EXIT
DONE=$ROOT/.post_ofix; STALE=$ROOT/stale; mkdir -p "$DONE" "$STALE"

free_gpus() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 3000 {print $1}' | paste -sd, -; }
G=""
for t in $(seq 1 240); do G=$(free_gpus); [ -n "$G" ] && break; sleep 30; done
[ -n "$G" ] || { say "no free GPU after 2 h, giving up"; exit 1; }
N=$(echo "$G" | tr ',' '\n' | wc -l)
say "post_ofix start, GPUs $G"

A=symbolic_raw_fixed_ofix; DISP='raw-fixed (template) [ofix]'
# 2. CT-RATE old raw CTFB (reports CSV: old_ref/sym_raw_old.csv = value_dump/reports_fixed_raw_full). Only for the
#    old-vs-fixed comparison, which the deck no longer shows (user, 2026-10-11): runs only with OFIX_OLD_CTFB=1.
if [ -n "${OFIX_OLD_CTFB:-}" ] && [ ! -f "$DONE/ct_old_ctfb" ]; then
  start_judges "$G" 8800 qwen &&
    "$RPY" -u "$REPO/evaluation/ctfinebench_judge/score_ctfb.py" "$ROOT/ctfb/sym_raw_old" "$JUDGE_URLS" \
      "sym_raw_old=$ROOT/old_ref/sym_raw_old.csv" && touch "$DONE/ct_old_ctfb"
  stop_judges; say "ct_old_ctfb: $([ -f "$DONE/ct_old_ctfb" ] && echo ok || echo FAILED)"
fi
# 1a. re-make the in-house raw arm
if [ ! -f "$DONE/ih_raw" ]; then
  n=0
  "$PY" "$CODE/ih_prep_ofix.py" raw "$IH/records_test_fixed" "$REP/inhouse/$A" "$ARMDIR/$A.csv" &&
    export_arm inhouse $A "$REP/inhouse/$A" writer='raw-fixed template (worksheet sentences re-rendered)' \
      worksheets="$IH/records_test_fixed" && cp "$REP/inhouse/$A.csv" "$ARMDIR/$A.csv" &&
    n=$(python3 -c "import csv,sys;csv.field_size_limit(10**9);print(sum(1 for _ in csv.DictReader(open(sys.argv[1]))))" "$ARMDIR/$A.csv")
  [ "$n" -eq 2953 ] && touch "$DONE/ih_raw"; say "ih_raw: $n reports"
fi
# 1b. RATE-87 (move the 2904-study run aside: RATE skips an arm whose questions.csv covers >= 90%)
if [ -f "$DONE/ih_raw" ] && [ ! -f "$DONE/ih_rate" ]; then
  r=/workspace/code/evaluation/inhouse_rate/rate_out/rate_$A
  [ -d "$r" ] && rm -rf "$STALE/rate_$A" && mv "$r" "$STALE/rate_$A"
  ARMS=$A GPUS=$G DP=$N PORT=8600 bash "/workspace/code/evaluation/inhouse_rate/run_german_f1.sh" && [ -f "$r/final_results.json" ] && touch "$DONE/ih_rate"
  say "ih_rate: $([ -f "$DONE/ih_rate" ] && echo ok || echo FAILED)"
fi
# 1c. measurement + RATE-87 CIs + German CTFB (judge cache kept: keyed on question + report text)
if [ -f "$DONE/ih_rate" ] && [ ! -f "$DONE/ih_inhouse" ]; then
  d=$ROOT/ci_inhouse/$A; rm -rf "$STALE/ci_inhouse_$A"; mkdir -p "$STALE/ci_inhouse_$A"
  for s in per_scan bootstrap normalized; do [ -d "$d/$s" ] && mv "$d/$s" "$STALE/ci_inhouse_$A/"; done
  start_judges "$G" 8700 - &&
    CTFB_JUDGES=$JUDGE_URLS "$RPY" -u "$REPO/evaluation/scores/score_inhouse_arms.py" "$d" meas,rate87,ctfb,crg \
      "$A=$DISP" && [ -f "$d/bootstrap/inhouse_ctfb_ci.json" ] && touch "$DONE/ih_inhouse"
  stop_judges; say "ih_inhouse: $([ -f "$DONE/ih_inhouse" ] && echo ok || echo FAILED)"
fi
# 1d. localization
if [ -f "$DONE/ih_raw" ] && [ ! -f "$DONE/ih_loc" ]; then
  "$RPY" "$REPO/evaluation/scores/loc/score_loc.py" --datasets inhouse --only-extra \
    --extra "inhouse:$A=$REP/inhouse/$A.csv" --workers 4 && touch "$DONE/ih_loc"
  say "ih_loc: $([ -f "$DONE/ih_loc" ] && echo ok || echo FAILED)"
fi
# 3. in-house CRG (CPU, from the per-scan RATE-87 labels) for every re-run arm that has them
for arm in symbolic_prompt_fixed_s_ofix symbolic_prompt_fixed_s_ck_ofix symbolic_lora_fixed_ofix symbolic_ctrate_noft_full_ofix; do
  d=$ROOT/ci_inhouse/$arm
  [ -f "$d/per_scan/inhouse_${arm}_rate87.json" ] && [ ! -f "$DONE/crg_$arm" ] &&
    "$RPY" -u "$REPO/evaluation/scores/score_inhouse_arms.py" "$d" crg "$arm=$arm" && touch "$DONE/crg_$arm"
done
say "post_ofix end: $(ls "$DONE" | tr '\n' ' ')"
