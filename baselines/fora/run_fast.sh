#!/usr/bin/env bash
# FORA with measurements ON (FORA's default, arm fora_meas) and OFF (the paper's CT-RATE rows, arm fora) in one pass
# (run_fora_fast.py). Same model code and inputs as run.sh. CADS, the encoder, the classifier, the plan and the evidence
# extent are computed once per study. Each setting then gets its own measurement/evidence step and writer call.
# Faster scheduling: 3 workers per GPU behind a GPU-memory ledger, parallel CADS, writer alone on its card, and the
# vectorised (bit-identical) ban check.
#   bash baselines/fora/run_fast.sh start [all|ctrate|inhouse]   detaches; resumes from finished reports
#   bash baselines/fora/run_fast.sh status
#   bash baselines/fora/run_fast.sh stop
# Uses run.sh's state dir (`run.sh status|stop` work too). Stop a running run.sh launch first.
# Steps:
#   1 envcheck   setup_env.sh --check; a passed run.sh smoke is required
#   2 fastcheck  (once) on 3 GPUs at the same time: the ban check bit-exactness test on CUDA, then the smoke studies
#                through the fast dual-mode path (GPU 1: two CT-RATE studies, GPU 2: the 6-reconstruction CT-RATE
#                study, GPU 3: the 3 in-house scans). check_fast.py: measurements-off results match the smoke run,
#                measurements-on reports carry CADS measurements, no OOM cap, writer ms/token. Stops on failure.
#   3 workers    FORA_WORKERS_PER_GPU per GPU, CT-RATE then in-house, both settings
#   4 merge      reports.csv for fora and fora_meas
# Settings: FORA_GPUS ("0 1 2 3"), FORA_MODES ("on,off"), FORA_WORKERS_PER_GPU (3), FORA_CADS_PROCS (2),
# FORA_CADS_GROUP (3), FORA_CHUNK (16), FORA_OOM_CAPS ("131072,65536"), FORA_MIN_FREE_MIB (86000).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
export FORA_REPO FORA_WEIGHTS CADS_PY CADS_REPO
STATE="$REPO/runs/external_baselines/fora_launch"
OUT_CT="$REPO/runs/external_baselines/ctrate/fora"
OUT_CT_MEAS="$REPO/runs/external_baselines/ctrate/fora_meas"
OUT_IH="$REPO/runs/external_baselines/inhouse/fora"
OUT_IH_MEAS="$REPO/runs/external_baselines/inhouse/fora_meas"
DERIVED="${IM_DERIVED:-/workspace/data/inhouse/derived_inhouse_rerun}/fora"
WORK_CT="$WORK/cache/fora/ctrate_work"
FC="$STATE/fastcheck"
GPUS="${FORA_GPUS:-0 1 2 3}"
MODES="${FORA_MODES:-on,off}"
WPG="${FORA_WORKERS_PER_GPU:-3}"
CADS_PROCS="${FORA_CADS_PROCS:-2}"
CADS_GROUP="${FORA_CADS_GROUP:-3}"
CHUNK="${FORA_CHUNK:-16}"
OOM_CAPS="${FORA_OOM_CAPS-131072,65536}"
MIN_FREE_MIB="${FORA_MIN_FREE_MIB:-86000}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUTF8=1
mkdir -p "$STATE/logs" "$STATE/budget"

say() { echo "$(date '+%F %T') $*"; }
step() { echo "$*" > "$STATE/step"; say "== step: $*"; }
alive() { [ -f "$STATE/main.pid" ] && kill -0 "$(cat "$STATE/main.pid")" 2>/dev/null; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null | tr -d ' '; }

fast() {  # cohort gpu tag [extra args...]: one run_fora_fast.py process
  local c=$1 g=$2 tag=$3; shift 3
  local common=(--tag "$tag" --modes "$MODES" --chunk "$CHUNK" --oom-token-caps "$OOM_CAPS"
                --cads-procs "$CADS_PROCS" --cads-group "$CADS_GROUP")
  if [ "$c" = ctrate ]; then
    CUDA_VISIBLE_DEVICES=$g "$PY" "$HERE/run_fora_fast.py" --cohort ctrate "${common[@]}" "$@"
  else
    ( umask 007; mkdir -p "$DERIVED/tmp/$tag"; export TMPDIR="$DERIVED/tmp/$tag"
      CUDA_VISIBLE_DEVICES=$g "$PY" "$HERE/run_fora_fast.py" --cohort inhouse "${common[@]}" "$@" )
  fi
}

run_cohort() {  # cohort gpu k: one worker of the main run
  local c=$1 g=$2 k=$3 tag="gpu${2}w${3}"
  local b=(--budget "$STATE/budget/gpu$g.json" --claim-dir "$STATE/claims/$c")
  if [ "$c" = ctrate ]; then
    fast ctrate "$g" "$tag" "${b[@]}" --out-dir "$OUT_CT" --out-dir-meas "$OUT_CT_MEAS" \
      --results-dir "$OUT_CT/results" --results-dir-meas "$OUT_CT_MEAS/results" --work-root "$WORK_CT/$tag"
  else
    fast inhouse "$g" "$tag" "${b[@]}" --out-dir "$OUT_IH" --out-dir-meas "$OUT_IH_MEAS" \
      --results-dir "$DERIVED/results" --results-dir-meas "$DERIVED/results_meas" --work-root "$DERIVED/work/$tag"
  fi
}

worker() {  # gpu k cohorts...
  local g=$1 k=$2; shift 2
  for c in "$@"; do
    say "GPU $g worker $k: $c"
    run_cohort "$c" "$g" "$k" || say "GPU $g worker $k: $c exited $? (failures recorded)"
  done
  say "GPU $g worker $k: done"
}

fastcheck() {  # gpu_a gpu_b gpu_c
  local ga=$1 gb=$2 gc=$3
  rm -rf "$FC"; mkdir -p "$FC"
  ( umask 007; rm -rf "$DERIVED/fastcheck"; mkdir -p "$DERIVED/fastcheck" )
  vols() { "$PY" -c "import json,sys; e=json.load(open(sys.argv[1])); print(','.join(e[sys.argv[2]][int(a)] for a in sys.argv[3:]))" \
             "$STATE/smoke/expected.json" "$@"; }
  local ct_ab ct_c ih
  ct_ab=$(vols ctrate 0 1); ct_c=$(vols ctrate 2); ih=$(vols inhouse 0 1 2)
  local ctargs=(--out-dir "$FC/ctrate" --out-dir-meas "$FC/ctrate_meas" --results-dir "$FC/ctrate/results"
                --results-dir-meas "$FC/ctrate_meas/results" --claim-dir "$FC/claims_ct" --keep-work)
  ( CUDA_VISIBLE_DEVICES=$ga "$PY" "$HERE/test_fast_bans.py" cuda > "$FC/test_fast_bans_cuda.log" 2>&1
    fast ctrate "$ga" fc_a "${ctargs[@]}" --work-root "$FC/work_ct_a" "--studies=$ct_ab" ) > "$FC/gpu_a.log" 2>&1 &
  ( fast ctrate "$gb" fc_b "${ctargs[@]}" --work-root "$FC/work_ct_b" "--studies=$ct_c" ) > "$FC/gpu_b.log" 2>&1 &
  ( fast inhouse "$gc" fc_c --out-dir "$FC/inhouse" --out-dir-meas "$FC/inhouse_meas" \
      --results-dir "$DERIVED/fastcheck/results" --results-dir-meas "$DERIVED/fastcheck/results_meas" \
      --claim-dir "$FC/claims_ih" --work-root "$DERIVED/fastcheck/work" --keep-work "--studies=$ih" ) > "$FC/gpu_c.log" 2>&1 &
  wait
  grep -q "ALL OK" "$FC/test_fast_bans_cuda.log" || { say "ban check NOT bit-identical on CUDA (see $FC/test_fast_bans_cuda.log)"; return 1; }
  grep -E "ms per decoding step" "$FC/test_fast_bans_cuda.log" | tail -n 2
  "$PY" "$HERE/check_fast.py" "$FC/verdict.json" \
    "$STATE/smoke/ctrate/results" "$FC/ctrate/results" "$FC/ctrate_meas/results" \
    "$DERIVED/smoke/results" "$DERIVED/fastcheck/results" "$DERIVED/fastcheck/results_meas"
}

main() {  # cohorts...
  echo $$ > "$STATE/main.pid"
  step "envcheck (fast, modes $MODES)"
  bash "$HERE/setup_env.sh" --check || { step "FAILED: env check (bash $HERE/setup_env.sh)"; exit 1; }
  grep -q '"passed": true' "$STATE/smoke/verdict.json" 2>/dev/null \
    || { step "FAILED: no passed smoke; run bash $HERE/run.sh start first"; exit 1; }
  local g gl=()
  for g in $GPUS; do
    local f; f=$(free_mib "$g"); f=${f:-0}
    while [ "$f" -lt "$MIN_FREE_MIB" ]; do
      say "GPU $g: ${f} MiB free < ${MIN_FREE_MIB}; waiting"; sleep 300; f=$(free_mib "$g"); f=${f:-0}
    done
    "$PY" "$HERE/gpu_budget.py" init "$STATE/budget/gpu$g.json" "$(awk -v f="$f" 'BEGIN{printf "%.1f", f/1024 - 1.5}')"
    gl+=("$g")
  done
  if ! grep -q '"passed": true' "$FC/verdict.json" 2>/dev/null && grep -q "ALL OK" "$FC/test_fast_bans_cuda.log" 2>/dev/null \
     && [ -d "$FC/ctrate_meas/results" ] && [ -d "$DERIVED/fastcheck/results_meas" ]; then
    step "fastcheck re-evaluation (existing outputs, current check_fast.py)"
    "$PY" "$HERE/check_fast.py" "$FC/verdict.json" \
      "$STATE/smoke/ctrate/results" "$FC/ctrate/results" "$FC/ctrate_meas/results" \
      "$DERIVED/smoke/results" "$DERIVED/fastcheck/results" "$DERIVED/fastcheck/results_meas" && rm -f "$FC/FALLBACK"
  fi
  if ! grep -q '"passed": true' "$FC/verdict.json" 2>/dev/null; then
    step "fastcheck (smoke studies through the dual-mode fast path on GPUs ${gl[0]} ${gl[1]:-${gl[0]}} ${gl[2]:-${gl[0]}})"
    if ! fastcheck "${gl[0]}" "${gl[1]:-${gl[0]}}" "${gl[2]:-${gl[0]}}"; then
      if [ "${FORA_FALLBACK:-1}" = 1 ]; then          # keep the GPUs busy with the proven run.sh (measurements off)
        say "fastcheck FAILED (see $FC/*.log, $FC/verdict.json); falling back to run.sh (measurements off)"
        echo "FAILED: fastcheck; fell back to run.sh (measurements off) at $(date '+%F %T')" > "$FC/FALLBACK"
        exec bash "$HERE/run.sh" _main "$@"
      fi
      step "FAILED: fastcheck (see $FC/*.log, $FC/verdict.json)"; exit 1
    fi
  fi
  step "workers (fast: $WPG per GPU, $CADS_PROCS CADS processes each, modes $MODES)"
  rm -rf "$STATE/claims"; : > "$STATE/worker.pids"
  mkdir -p "$STATE/logs/run_sh" && mv "$STATE"/logs/worker_gpu[0-9].log "$STATE/logs/run_sh/" 2>/dev/null
  rm -rf "$WORK_CT"/gpu[0-9]                                     # run.sh's per-GPU work roots (interrupted chunks)
  [[ " $* " == *" inhouse "* ]] && ( rm -rf "$DERIVED"/work/gpu[0-9] "$DERIVED"/tmp/gpu[0-9] )
  for g in $GPUS; do
    for k in $(seq 0 $((WPG - 1))); do
      setsid bash "$HERE/run_fast.sh" _worker "$g" "$k" "$@" > "$STATE/logs/worker_gpu${g}w${k}.log" 2>&1 < /dev/null &
      sleep 5
    done
  done
  wait
  step merge
  local o
  for o in "$OUT_CT" "$OUT_CT_MEAS"; do
    (cd "$BASE" && [ -d "$o/parts" ] && "$PY" -c "from common import ctrate; print('$o rows/missing:', ctrate.merge_parts('$o'))")
  done
  for o in "$OUT_IH" "$OUT_IH_MEAS"; do
    (cd "$BASE" && [ -d "$o/parts" ] && "$PY" -m common.cohort --merge inhouse "$o")
  done
  step "done ($(date '+%F %T'))"
}

case "${1:-}" in
  start)
    shift; [ $# -eq 0 ] || [ "$1" = all ] && set -- ctrate inhouse
    for c in "$@"; do [ "$c" = ctrate ] || [ "$c" = inhouse ] || { echo "unknown cohort $c" >&2; exit 2; }; done
    if alive; then echo "a launch is running (pid $(cat "$STATE/main.pid")): bash $HERE/run.sh stop first" >&2; exit 1; fi
    command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1 || { echo "no GPU visible (run on the GPU host)" >&2; exit 1; }
    if [ -s "$STATE/worker.pids" ]; then
      while read -r p; do
        [ -n "$p" ] && kill -0 "$p" 2>/dev/null && { echo "worker $p still alive: bash $HERE/run.sh stop first" >&2; exit 1; }
      done < "$STATE/worker.pids"
    fi
    ( umask 007; mkdir -p "$DERIVED" ) || { echo "cannot create $DERIVED" >&2; exit 1; }
    setsid nohup bash "$HERE/run_fast.sh" _main "$@" > "$STATE/logs/main.log" 2>&1 < /dev/null &
    echo "started (pid $!): cohorts $*, measurements $MODES, $WPG workers per GPU. Progress: bash $0 status"
    ;;
  _main) shift; cd "$BASE" && main "$@" ;;
  _worker) shift; echo $$ >> "$STATE/worker.pids"; cd "$BASE" && worker "$@" ;;
  status)
    bash "$HERE/run.sh" status
    echo "--- measurements on (fora_meas):"
    "$PY" "$HERE/status.py" "$STATE" "$OUT_CT_MEAS" "$OUT_IH_MEAS" 2>/dev/null | grep -E "^(ctrate|inhouse|  failed)"
    [ -f "$FC/FALLBACK" ] && cat "$FC/FALLBACK"
    [ -f "$FC/verdict.json" ] && "$PY" -c "import json; v=json.load(open('$FC/verdict.json')); print('fastcheck:', 'PASSED' if v['passed'] else 'FAILED', *v['problems'][:5], sep='\n  ')"
    for f in "$STATE"/budget/gpu*.json; do [ -f "$f" ] && "$PY" "$HERE/gpu_budget.py" show "$f"; done
    grep -h "CADS reservation" "$STATE"/logs/worker_gpu*w*.log 2>/dev/null | tail -n 2
    ;;
  stop) bash "$HERE/run.sh" stop ;;
  *) sed -n '2,22p' "$0"; exit 2 ;;
esac
