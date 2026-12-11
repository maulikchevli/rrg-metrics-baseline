#!/usr/bin/env bash
# Scoring stages of the inhouse_rerun arms: one call = one stage of one arm (jobs in arms/scoring.py). Each stage writes only
# its own new outputs, records its inputs' sha256 in a stamp when it succeeds (done = stamp current + outputs present), and
# refreshes RESULTS.md at the end (summary.py, best effort), so an arm that never finishes blocks nobody.
#
#   bash score.sh run      <stage> [stem]     run it
#   bash score.sh done     <stage> [stem]     exit 0 = complete for the current inputs (resume skip)
#   bash score.sh progress <stage> [stem]     prints <done>/<total>
#
# In-house (stem = rate_de arm name; SCORING_SRC = runs/external_baselines/inhouse/<stem>, SCORING_DISPLAY = table name):
#   ih_stage   rate_arm.csv + an empty-report row per missing cohort volume -> rate_de/arms/<stem>.csv (write once;
#              FAIL if a different file is there; the arm needs >= 99% of the 2,953 volumes, SCORING_MIN_COVERAGE)  CPU
#   ih_rate87  German RATE-87 (run_german_f1.sh, batch-8192 shim), judge.lock, all GPUs; every staged study answered
#              (SCORING_RATE_MIN_FRAC, default 1.0); needs the judge canary passed                     exclusive GPU
#   ih_labels  score_inhouse_arms.py meas,rate87,crg -> ci/scores/inhouse_missing_<stem>; n-gate: 2,953 studies        CPU
#   ih_ctfb    score_inhouse_arms.py ctfb under judged.sh (SERVED= ) -> same dir                                  exclusive GPU
#   ih_loc     score_loc.py --datasets inhouse --only-extra -> ci/scores/loc_inhouse_missing_<stem>; n-gate: no study
#              without a prediction                                                                              CPU
#   ih_paper   paper_metrics.py ih (A2/A3/B1/A1/spread with chance gains, flip_z strata) -> paper_metrics/ih_<stem>
# CT-RATE (SCORING_SRC = runs/external_baselines/ctrate/<stem>):
#   ct_stage   reports.csv + an empty-report row per missing volume -> scoring/ct_<stem>/reports.csv (>= 99% of the
#              1,564 volumes); every CT stage below reads this copy                                              CPU
#   ct_cpu     score_csv_arms.py -> ci/scores/ci_ctrate_missing_<stem>; n-gate: 1,564 studies                    CPU
#   ct_loc     score_loc.py --datasets ctrate --only-extra -> ci/scores/loc_ctrate_missing_<stem>; n-gate      CPU
#   ct_ctfb    CT-FineBench + its chance input (score_ctfb.py, judged.sh SERVED=qwen) -> ci/ctfb_missing_<stem>  exclusive GPU
#   ct_paper   paper_metrics.py ct -> paper_metrics/ct_<stem>                                                CPU
# Global: canary_ih (exclusive: 200 stored in-house reports of anat_noft_imgfix through the same RATE script under a fresh
# dated stem, must reproduce the stored answers; canary.py), check_ih, check_ct (stored rows through the same path, exit 1
# if any value differs), strata_stored (strata.py --stored-only), summary (RESULTS.md + RESULTS_rows.tex).
#
# Never: --arms to the ci_* scripts, default/shared out dirs, writes under runs/symbolic_*, ci/scores/collapsed,
# combine_out/tables*.tex, or an existing rate_de file.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; IM="$(dirname "$HERE")"; EB="$(dirname "$IM")"; R="$(dirname "$EB")"
RUNS=${SCORING_RUNS:-$R/runs/external_baselines}
WORK=${SCORING_WORK:-$RUNS/inhouse_rerun}
SC=${SCORING_SC:-$RUNS/ci/scores}                        # new per-arm score dirs only
CIR=${SCORING_CI:-$RUNS/ci}                              # new per-arm CT-FineBench dirs only
PM=${SCORING_PAPER:-$WORK/paper_metrics}
SW=$WORK/scoring                                         # gates, stamps, judge logs, hook log
SCRIPTS=$R/evaluation/scores             # score_inhouse_arms.py, score_csv_arms.py, loc/score_loc.py (read-only)
EBCI=$R/runs/external_baselines/ci                       # stored CT-FineBench control (read-only)
RATE_DIR=${RATE_DIR:-/workspace/code/shared/segmentation_inhouse/rate_de}
RATE_ARMS=${SCORING_RATE_ARMS:-$RATE_DIR/arms}
RATE_OUT=$RATE_DIR/rate_out
EXP=/workspace/code/evaluation/results/experiment_inhouse
MANIFEST=/workspace/code/text_route/report_writer/data/cohorts/inhouse_seg_manifest.csv
VOLS=$EB/ctrate_val_1564.txt
RECORDS=$R/runs/symbolic_ofix/inhouse/records_test_v2   # measurement GT of every table arm (read-only)
PYV=${PYV:-$R/.venv/bin/python}
GPUS=${GPUS:-0,1,2,3}; NG=$(awk -F, '{print NF}' <<<"$GPUS")
LOCK=$RUNS/judge.lock
JUDGED=${SCORING_JUDGED:-$EB/rerun_fix/judged.sh}          # override only in tests (fake judges)
SRC=${SCORING_SRC:-}; DISPLAY_NAME=${SCORING_DISPLAY:-}
N_IH=2953; N_CT=1564
MIN_COV=${SCORING_MIN_COVERAGE:-0.99}                    # share of the cohort the arm must have produced itself
RATE_MIN=${SCORING_RATE_MIN_FRAC:-1.0}                   # share of the staged studies RATE must answer (stored runs: 100%)
export HF_HOME=/workspace/data/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 \
       LANG=C.UTF-8 LC_ALL=C.UTF-8 GIT_OPTIONAL_LOCKS=0 MPLCONFIGDIR="$SW/mpl" TOKENIZERS_PARALLELISM=false \
       NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
unset ALL_PROXY all_proxy HTTP_PROXY HTTPS_PROXY http_proxy https_proxy   # the OpenAI/httpx judge clients die on SOCKS
mkdir -p "$SW/mpl" "$SW/tmp" 2>/dev/null; export TMPDIR="$SW/tmp"        # root fs is nearly full
T(){ "$PYV" "$HERE/tools.py" "$@"; }
say(){ echo "[$(date '+%F %T')] [scoring] $*"; }
die(){ say "FAILED: $*"; exit 1; }

# ------------------------------------------------------------------ helpers
hook(){   # refresh RESULTS.md; never fails the stage
  ( flock -w 300 9 || exit 0
    timeout 600 env OMP_NUM_THREADS=4 PYTHONPATH="$R" "$PYV" "$HERE/summary.py" --quiet ) 9>>"$SW/summary.lock" \
    >>"$SW/summary_hook.log" 2>&1 || true
}
staged_ok(){   # the staged rate_de CSV is still what ih_stage wrote from the arm's current rate_arm.csv
  local s=$1
  T staged-ok --src "$SRC/rate_arm.csv" --dst "$RATE_ARMS/$s.csv" --record "$SW/ih_$s/staged.json" ||
    die "$RATE_ARMS/$s.csv is not what ih_stage staged from $SRC/rate_arm.csv (re-merged after staging? use a new stem)"
}
cts(){ echo "$SW/ct_$1/reports.csv"; }                   # the CT-RATE stage's padded copy of reports.csv
ct_staged_ok(){
  T staged-ok --src "$SRC/reports.csv" --dst "$(cts "$1")" --record "$SW/ct_$1/staged.json" ||
    die "$(cts "$1") is not current for $SRC/reports.csv (ct_stage not run since the merge?)"
}
lock_wait(){   # wait until judge.lock is free (holder printed every 10 min); $1 = fd to keep it on, or "probe"
  local fd=$1 max=${2:-43200} t=0
  mkdir -p "$(dirname "$LOCK")"; exec 7>>"$LOCK"
  until flock -w 600 7; do
    t=$((t + 600)); say "waiting for $LOCK (holders: $(fuser "$LOCK" 2>&1 | tr -s ' ' | cut -c1-120))"
    [ "$t" -ge "$max" ] && { exec 7>&-; return 1; }
  done
  if [ "$fd" = probe ]; then flock -u 7; exec 7>&-; fi    # judged.sh takes the lock itself: never nest
  return 0
}
other_rate(){ pgrep -fa 'run_german_f1\.sh' 2>/dev/null | grep -v "^$$ " | head -3; }
gpus_free(){   # all GPUs of $GPUS with >= $1 MiB free (foreign processes count); wait up to $2 s
  local need=$1 max=${2:-21600} t=0 have
  while :; do
    have=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null |
      awk -F', *' -v w=",$GPUS," -v n="$need" 'index(w, "," $1 ",") && $2 >= n {c++} END {print c + 0}')
    [ "$have" -ge "$NG" ] && return 0
    [ "$t" -ge "$max" ] && { say "GPUs $GPUS never had ${need} MiB free each: $(nvidia-smi --query-gpu=index,memory.used \
      --format=csv,noheader 2>/dev/null | tr '\n' ' ')"; return 1; }
    [ $((t % 600)) -eq 0 ] && say "waiting for ${need} MiB free on each of GPUs $GPUS ($have ready)"
    sleep 60; t=$((t + 60))
  done
}
pick_port(){   # first base whose $1 consecutive ports are not listening (other users' judges); else the first base
  local n=$1 b i ok; shift
  for b in "$@"; do
    ok=1
    for ((i = 0; i < n; i++)); do ss -Hltn "sport = :$((b + i))" 2>/dev/null | grep -q . && { ok=0; break; }; done
    [ "$ok" = 1 ] && { echo "$b"; return; }
  done
  echo "$1"
}
rate_script(){   # the script with --batch-size 8192 (imaging_ofix shim) if the shim differs from it by exactly that
  local shim=$R/image_route/inhouse/rate_shim/rate_de/run_german_f1.sh orig=$RATE_DIR/run_german_f1.sh
  if [ "${SCORING_RATE_SHIM:-1}" = 1 ] && [ -f "$shim" ] &&
     diff -q <(sed 's/ --batch-size \${RATE_BATCH:-8192}//' "$shim") "$orig" >/dev/null 2>&1; then echo "$shim"
  else echo "$orig"; fi
}
long_reports(){   # warn when a report may not fit the judges' 16k context (score_inhouse_arms aborts on a persistent error)
  "$PYV" - "$1" "$2" <<'EOF'
import csv, sys
csv.field_size_limit(10 ** 9)
rows = list(csv.DictReader(open(sys.argv[1], newline="", encoding="utf-8")))
m = max((len(r["generated_report"] or "") for r in rows), default=0)
print(f"[scoring] longest report {m} chars (~{m // 3} tokens)" + ("  WARNING: may exceed the 16k judge context" if m > 36000 else ""))
EOF
}
stamp(){ local out=$1; shift; T stamp --out "$out" --inputs "$@"; }
rate_prepare(){   # judge.lock on fd 7 (held until the stage exits), no other RATE run, every GPU with room for sglang
  lock_wait keep 43200 || die "judge.lock held for 12 h"
  local t=0
  while [ -n "$(other_rate)" ]; do                                   # the NV copy of the script takes no lock
    [ $((t % 600)) -eq 0 ] && say "another RATE run is active: $(other_rate | tr '\n' ';' | cut -c1-200)"
    sleep 60; t=$((t + 60)); [ "$t" -ge 43200 ] && die "other RATE run still active after 12 h"
  done
  # sglang 0.4.7 sizes its KV pool from the memory free at start (model_runner.py:834-838: 0.85 x free - weights ~31 GB;
  # tp=1 per dp replica, so no imbalance check): 60 GiB free leaves ~20 GB of KV; on idle GPUs it takes ~81 GB as before.
  # Waiting for 81.5 GB on every GPU would fail the stage twice (2 x 6 h) whenever a foreign job holds > 14 GB anywhere.
  gpus_free "${SCORING_RATE_MIB:-61440}" 21600 || die "GPUs not free for RATE (need ${SCORING_RATE_MIB:-61440} MiB on each)"
}
rate_run(){   # $1 = rate_de arm stem, $2 = record dir: run_german_f1.sh (rate_script) for that one arm on all GPUs
  local s=$1 d=$2 port script rc
  port=$(pick_port 4 8700 8740 8780 8820); script=$(rate_script)
  mkdir -p "$d"
  case "$script" in *rate_shim*) echo "batch ${SCORING_RATE_BATCH:-8192} (imaging_ofix shim)" ;;
                    *) echo "batch 1024 (the run_german_f1.sh)" ;; esac >"$d/rate_run.txt"
  say "RATE-87 $s: $script ($(cat "$d/rate_run.txt")), GPUs $GPUS dp $NG port $port"
  ( unset CUDA_VISIBLE_DEVICES MODEL MEM_FRAC RATE_CFG GPU   # run_german_f1.sh:45,50,54-55 honour these: keep the recipe
    ARMS="$s" GPUS="$GPUS" DP="$NG" PORT="$port" RATE_BATCH="${SCORING_RATE_BATCH:-8192}" exec bash "$script" ) 7>&-
  rc=$?; say "run_german_f1.sh exit $rc"
  grep -h '\[X\]' "$RATE_DIR/results/rate_$s.log" 2>/dev/null | tail -3
  return 0
}

# ------------------------------------------------------------------ in-house
ih_stage(){
  local s=$1
  T stage --src "$SRC/rate_arm.csv" --dst "$RATE_ARMS/$s.csv" --rate-out "$RATE_OUT/rate_$s" --manifest "$MANIFEST" \
    --record "$SW/ih_$s/staged.json" --min-frac "$MIN_COV" || return 1
  stamp "$SW/ih_$s/.stamp_stage.json" "$SRC/rate_arm.csv"
}
done_ih_stage(){ local s=$1
  T staged-ok --src "$SRC/rate_arm.csv" --dst "$RATE_ARMS/$s.csv" --record "$SW/ih_$s/staged.json" &&
  T stamp-ok --out "$SW/ih_$s/.stamp_stage.json" --inputs "$SRC/rate_arm.csv" --need "$RATE_ARMS/$s.csv"; }
prog_ih_stage(){ T rows --csv "$SRC/rate_arm.csv" --total "$N_IH"; }

ih_rate87(){
  local s=$1 csv=$RATE_ARMS/$1.csv out=$RATE_OUT/rate_$1
  staged_ok "$s"
  T json-has --file "$SW/ih_$s/staged.json" --path ok || die "not staged"
  [ "${SCORING_SKIP_CANARY:-0}" = 1 ] || done_canary_ih >/dev/null 2>&1 ||
    die "judge canary not passed for $(rate_script) ($SW/canary/result.json; job scoring.canary_ih)"
  rate_prepare
  rate_run "$s" "$SW/ih_$s"
  if ! T rate-gate --csv "$csv" --final "$out/final_results.json" --gt "$EXP/gt_labels.csv" \
       --q2l "$EXP/inhouse_hospital_chest_ct_question_to_label.json" --record "$SW/ih_$s/rate_gate.json" \
       --min-frac "$RATE_MIN"; then
    if [ -n "$s" ] && [ -d "$out" ]; then say "removing incomplete $out so a retry re-runs RATE"; rm -rf -- "$out"; fi
    return 1
  fi
  stamp "$SW/ih_$s/.stamp_rate.json" "$csv" "$out/final_results.json"
}
done_ih_rate87(){ T stamp-ok --out "$SW/ih_$1/.stamp_rate.json" --inputs "$RATE_ARMS/$1.csv" "$RATE_OUT/rate_$1/final_results.json"; }
prog_ih_rate87(){ T rate-progress --dir "$RATE_OUT/rate_$1"; }

ih_labels(){
  local s=$1 out=$SC/inhouse_missing_$1
  staged_ok "$s"
  T json-has --file "$SW/ih_$s/rate_gate.json" --path ok || die "RATE gate not passed"
  CTFB_JUDGES= INHOUSE_RECORDS_DIR="$RECORDS" "$PYV" -u "$SCRIPTS/score_inhouse_arms.py" "$out" meas,rate87,crg "$s=$DISPLAY_NAME" || return 1
  # every column scores the cohort: padded staging + all staged studies answered -> RATE-87 / measurement over 2,953
  local n=$N_IH
  [ "$RATE_MIN" = 1.0 ] || [ "$RATE_MIN" = 1 ] ||
    n=$("$PYV" -c 'import json, sys; print(json.load(open(sys.argv[1]))["answered"])' "$SW/ih_$s/rate_gate.json")
  T n-gate --file "$out/bootstrap/inhouse_rate87_ci.json" --path "inhouse_$s.macro_f1.n_studies" --expect "$n" \
    --label "RATE-87 studies" || return 1
  T n-gate --file "$out/bootstrap/inhouse_measurement_ci.json" --path "inhouse_$s.mask_rec.n_studies" --expect "$N_IH" \
    --label "measurement studies" || return 1
  stamp "$out/.stamp_labels.json" "$RATE_ARMS/$s.csv" "$RATE_OUT/rate_$s/final_results.json"
}
done_ih_labels(){ local o=$SC/inhouse_missing_$1; T stamp-ok --out "$o/.stamp_labels.json" --inputs "$RATE_ARMS/$1.csv" \
  "$RATE_OUT/rate_$1/final_results.json" --need "$o/bootstrap/inhouse_measurement_ci.json" "$o/bootstrap/inhouse_rate87_ci.json" \
  "$o/bootstrap/inhouse_crg_ci.json" "$o/per_scan/inhouse_$1_rate87.json"; }

ih_ctfb(){
  local s=$1 out=$SC/inhouse_missing_$1 p0 rc
  staged_ok "$s"
  long_reports "$RATE_ARMS/$s.csv" ihctfb
  lock_wait probe 43200 || die "judge.lock held for 12 h"
  p0=$(pick_port 4 8710 8730 8750 8770)
  say "German CT-FineBench $s: judges on GPUs $GPUS from port $p0 (util ${SCORING_JUDGE_UTIL:-0.5})"
  ( unset CUDA_VISIBLE_DEVICES
    GPUS="$GPUS" PORT0="$p0" SERVED= GPU_MEM_UTIL="${SCORING_JUDGE_UTIL:-0.5}" LOGDIR="$SW/judges/ih_$s" \
      exec bash "$JUDGED" bash -c 'CTFB_JUDGES="$JUDGE_URLS" INHOUSE_RECORDS_DIR="$1" exec "$2" -u "$3" "$4" ctfb "$5"' \
      _ "$RECORDS" "$PYV" "$SCRIPTS/score_inhouse_arms.py" "$out" "$s=$DISPLAY_NAME" )
  rc=$?; [ "$rc" -eq 0 ] || { say "judged CT-FineBench exit $rc (logs $SW/judges/ih_$s)"; return 1; }
  T json-has --file "$out/bootstrap/inhouse_ctfb_ci.json" --path "inhouse_$s" || die "no CT-FineBench result for inhouse_$s"
  stamp "$out/.stamp_ctfb.json" "$RATE_ARMS/$s.csv"
}
done_ih_ctfb(){ local o=$SC/inhouse_missing_$1; T stamp-ok --out "$o/.stamp_ctfb.json" --inputs "$RATE_ARMS/$1.csv" \
  --need "$o/bootstrap/inhouse_ctfb_ci.json" "$o/bootstrap/inhouse_ctfb_perattr_ci.json" "$o/per_scan/inhouse_$1_inhouse_ctfb.json"; }

ih_loc(){
  local s=$1 out=$SC/loc_inhouse_missing_$1
  staged_ok "$s"
  "$PYV" -u "$SCRIPTS/loc/score_loc.py" --datasets inhouse --only-extra --workers 16 --out "$out" --extra "inhouse:$s=$RATE_ARMS/$s.csv" ||
    return 1
  T json-has --file "$out/bootstrap/loc_ci.json" --path "inhouse.$s" || die "no inhouse.$s in $out/bootstrap/loc_ci.json"
  T n-gate --file "$out/bootstrap/loc_ci.json" --path "inhouse.$s.n_missing_pred" --expect 0 \
    --label "reference studies without a prediction row" || return 1
  stamp "$out/.stamp_loc.json" "$RATE_ARMS/$s.csv"
}
done_ih_loc(){ local o=$SC/loc_inhouse_missing_$1; T stamp-ok --out "$o/.stamp_loc.json" --inputs "$RATE_ARMS/$1.csv" \
  --need "$o/bootstrap/loc_ci.json" && T json-has --file "$o/bootstrap/loc_ci.json" --path "inhouse.$1"; }

ih_paper(){
  local s=$1 out=$PM/ih_$1 lab=$SC/inhouse_missing_$1/per_scan/inhouse_$1_rate87.json
  staged_ok "$s"
  OMP_NUM_THREADS=1 PYTHONPATH="$R" "$PYV" -u "$HERE/paper_metrics.py" ih --stem "$s" --arm-csv "$RATE_ARMS/$s.csv" \
    --labels "$lab" --out "$out" || return 1
  stamp "$out/.stamp.json" "$RATE_ARMS/$s.csv" "$lab"
}
done_ih_paper(){ T stamp-ok --out "$PM/ih_$1/.stamp.json" --inputs "$RATE_ARMS/$1.csv" \
  "$SC/inhouse_missing_$1/per_scan/inhouse_$1_rate87.json" --need "$PM/ih_$1/results.json"; }

# ------------------------------------------------------------------ CT-RATE
ct_stage(){
  local s=$1
  T ct-stage --reports "$SRC/reports.csv" --vols "$VOLS" --out "$(cts "$s")" --record "$SW/ct_$s/staged.json" \
    --min-frac "$MIN_COV"
}
done_ct_stage(){ T staged-ok --src "$SRC/reports.csv" --dst "$(cts "$1")" --record "$SW/ct_$1/staged.json"; }
prog_ct_stage(){ T rows --csv "$SRC/reports.csv" --total "$N_CT"; }

ct_cpu(){
  local s=$1 rep out=$SC/ci_ctrate_missing_$1
  ct_staged_ok "$s"; rep=$(cts "$s")
  # the ci_rescore.py:102 / ci_lexical.py:138 keep an existing per_scan file (no --force): after reports.csv changed (the
  # stage only runs when the stamp is not current), the old RadBERT / measurement / lexical results would be reused silently
  # under a fresh stamp. The dir belongs to this stage only: start it empty (RadBERT on CPU, ~3 min).
  rm -rf -- "$out"
  OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 CUDA_VISIBLE_DEVICES= "$PYV" -u "$SCRIPTS/score_csv_arms.py" "$out" "$s=$rep" || return 1
  T json-has --file "$out/bootstrap/classification_ci.json" --path "$s" || die "no $s in classification_ci.json"
  T n-gate --file "$out/bootstrap/classification_ci.json" --path "$s.macro_f1.n_studies" --expect "$N_CT" \
    --label "RadBERT studies" || return 1
  T n-gate --file "$out/bootstrap/crg_ci.json" --path "$s.n_studies" --expect "$N_CT" --label "CRG studies" || return 1
  stamp "$out/.stamp_cpu.json" "$rep"
}
done_ct_cpu(){ local o=$SC/ci_ctrate_missing_$1; done_ct_stage "$1" && T stamp-ok --out "$o/.stamp_cpu.json" \
  --inputs "$(cts "$1")" --need "$o/bootstrap/classification_ci.json" "$o/bootstrap/crg_ci.json" "$o/bootstrap/lexical_ci.json" \
  "$o/per_scan/$1_radbert.json"; }

ct_loc(){
  local s=$1 rep out=$SC/loc_ctrate_missing_$1
  ct_staged_ok "$s"; rep=$(cts "$s")
  "$PYV" -u "$SCRIPTS/loc/score_loc.py" --datasets ctrate --only-extra --workers 16 --out "$out" --extra "ctrate:$s=$rep" || return 1
  T json-has --file "$out/bootstrap/loc_ci.json" --path "ctrate.$s" || die "no ctrate.$s in $out/bootstrap/loc_ci.json"
  T n-gate --file "$out/bootstrap/loc_ci.json" --path "ctrate.$s.n_studies" --expect "$N_CT" --label "location studies" &&
    T n-gate --file "$out/bootstrap/loc_ci.json" --path "ctrate.$s.n_missing_pred" --expect 0 \
      --label "studies without a prediction row" || return 1
  stamp "$out/.stamp_loc.json" "$rep"
}
done_ct_loc(){ local o=$SC/loc_ctrate_missing_$1; done_ct_stage "$1" && T stamp-ok --out "$o/.stamp_loc.json" \
  --inputs "$(cts "$1")" --need "$o/bootstrap/loc_ci.json" && T json-has --file "$o/bootstrap/loc_ci.json" --path "ctrate.$1"; }

ct_ctfb(){
  local s=$1 rep out=$CIR/ctfb_missing_$1 p0 rc
  ct_staged_ok "$s"; rep=$(cts "$s")
  # ci_ctfb.py:231 reuses an existing per_scan/<arm>_ctfb.json ("cache hit"): drop everything a previous run derived from
  # older reports. Keep only cache/ (judge answers keyed by report text + question, ctfinebench_eval.py:315,332).
  rm -rf -- "$out/per_scan" "$out/normalized" "$out/bootstrap" "$out/inputs" "$out/c3.json" "$out/.stamp_ctfb.json"
  T null-csv --reports "$rep" --vols "$VOLS" --out "$out/inputs/${s}__null.csv" || return 1
  long_reports "$rep" ctctfb
  lock_wait probe 43200 || die "judge.lock held for 12 h"
  p0=$(pick_port 4 8720 8740 8760 8780)
  say "CT-FineBench $s (+ chance input): judges on GPUs $GPUS from port $p0"
  ( unset CUDA_VISIBLE_DEVICES
    GPUS="$GPUS" PORT0="$p0" SERVED=qwen GPU_MEM_UTIL="${SCORING_JUDGE_UTIL:-0.5}" LOGDIR="$SW/judges/ct_$s" \
      exec bash "$JUDGED" bash -c 'exec "$0" -u "$1" "$2" "$JUDGE_URLS" "${@:3}"' \
      "$PYV" "$EB/ctfb_judge/score_ctfb.py" "$out" "$s=$rep" "${s}__null=$out/inputs/${s}__null.csv" )
  rc=$?; [ "$rc" -eq 0 ] || { say "judged CT-FineBench exit $rc (logs $SW/judges/ct_$s)"; return 1; }
  T c3 --obs "$out/per_scan/${s}_ctfb.json" --null "$out/per_scan/${s}__null_ctfb.json" \
    --control "$EBCI/ctfb_null_fix1012/per_scan/control__chance_ctfb.json" --out "$out/c3.json" || return 1
  stamp "$out/.stamp_ctfb.json" "$rep"
}
done_ct_ctfb(){ local o=$CIR/ctfb_missing_$1; done_ct_stage "$1" && T stamp-ok --out "$o/.stamp_ctfb.json" \
  --inputs "$(cts "$1")" --need "$o/bootstrap/ctfb_ci.json" "$o/c3.json"; }

ct_paper(){
  local s=$1 rep out=$PM/ct_$1 lab=$SC/ci_ctrate_missing_$1/per_scan/$1_radbert.json
  ct_staged_ok "$s"; rep=$(cts "$s")
  OMP_NUM_THREADS=1 PYTHONPATH="$R" "$PYV" -u "$HERE/paper_metrics.py" ct --stem "$s" --reports "$rep" --labels "$lab" \
    --out "$out" || return 1
  stamp "$out/.stamp.json" "$rep" "$lab"
}
done_ct_paper(){ done_ct_stage "$1" && T stamp-ok --out "$PM/ct_$1/.stamp.json" --inputs "$(cts "$1")" \
  "$SC/ci_ctrate_missing_$1/per_scan/$1_radbert.json" --need "$PM/ct_$1/results.json"; }

# ------------------------------------------------------------------ global
canary_ih(){   # judge canary: stored reports through the arms' RATE script under a fresh dated stem (canary.py)
  local d=$SW/canary stem rc
  mkdir -p "$d"
  rate_prepare
  stem="ih_canary_$(date +%Y%m%d_%H%M%S)"
  "$PYV" "$HERE/canary.py" make --stem "$stem" --arms "$RATE_ARMS" --rate-out "$RATE_OUT" --record "$d/canary.json" ||
    return 1
  rate_run "$stem" "$d"
  "$PYV" "$HERE/canary.py" check --record "$d/canary.json" --script "$(rate_script)" --out "$d/result.json"
}
done_canary_ih(){ "$PYV" "$HERE/canary.py" ok --out "$SW/canary/result.json" --script "$(rate_script)"; }
check_ih(){ OMP_NUM_THREADS=1 PYTHONPATH="$R" "$PYV" -u "$HERE/paper_metrics.py" check-ih --out "$PM/_check_ih"; }
check_ct(){ OMP_NUM_THREADS=1 PYTHONPATH="$R" "$PYV" -u "$HERE/paper_metrics.py" check-ct --out "$PM/_check_ct"; }
strata_stored(){ OMP_NUM_THREADS=1 SCORING_WORK="$WORK" PYTHONPATH="$R" "$PYV" -u "$HERE/strata.py" --stored-only; }
done_strata_stored(){ SCORING_WORK="$WORK" PYTHONPATH="$R" "$PYV" "$HERE/strata.py" --check; }
summary(){ OMP_NUM_THREADS=4 PYTHONPATH="$R" "$PYV" -u "$HERE/summary.py"; }

# ------------------------------------------------------------------ dispatch
mode=${1:-}; stage=${2:-}; stem=${3:-}
case "$stage" in
  ih_stage|ih_rate87|ih_labels|ih_ctfb|ih_loc|ih_paper|ct_stage|ct_cpu|ct_loc|ct_ctfb|ct_paper)
    [ -n "$stem" ] || { echo "usage: $0 $mode $stage <stem>" >&2; exit 2; }
    [ -n "$SRC" ] || { echo "SCORING_SRC (the arm's output dir) is not set" >&2; exit 2; } ;;
  canary_ih|check_ih|check_ct|strata_stored|summary) ;;
  *) sed -n 2,32p "$0"; exit 2 ;;
esac
case "$mode" in
  run)
    mkdir -p "$SW"
    say "start $stage ${stem:+$stem }(pid $$)"
    ( "$stage" ${stem:+"$stem"} ); rc=$?          # subshell: die() ends the stage, the hook still runs
    say "end $stage ${stem:+$stem }exit $rc"
    [ "$stage" = summary ] || hook
    exit "$rc" ;;
  done)
    declare -F "done_$stage" >/dev/null || exit 1
    if "done_$stage" "$stem" >/dev/null 2>&1; then exit 0; else exit 1; fi ;;
  progress)
    if declare -F "prog_$stage" >/dev/null; then "prog_$stage" "$stem" 2>/dev/null || echo "0/1"
    elif declare -F "done_$stage" >/dev/null && "done_$stage" "$stem" >/dev/null 2>&1; then echo "1/1"
    else echo "0/1"; fi ;;
  *) sed -n 2,32p "$0"; exit 2 ;;
esac
