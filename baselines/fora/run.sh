#!/usr/bin/env bash
# FORA (arXiv 2611.32823) on CT-RATE validation (1,564 studies) and the in-house test cohort (2,953 scans).
# One fire-and-forget launcher on all 4 GPUs. Run from another account in a normal shell on the GPU host:
#   bash baselines/fora/run.sh start [all|ctrate|inhouse]   preflight, then detaches (setsid nohup), returns
#   bash baselines/fora/run.sh status                       any time (reads files only)
#   bash baselines/fora/run.sh stop                         kills exactly this launcher's process groups
# `start` again resumes: finished reports are kept, studies that failed (fewer than 2 times) are retried.
#
# Detached steps:
#   1 envcheck      setup_env.sh --check (both envs, pinned clones)
#   2 cads_weights  one-time download of the CADS "reference" weights (tasks 551-559) to /workspace/checkpoints/cads
#   3 smoke         one GPU: 3 CT-RATE studies (2 / 1 / 6 reconstructions; the 6-reconstruction bag is the memory
#                   stress case) + the 3 in-house orientation smoke scans (inhouse_rerun/pick.py). Gate:
#                   check_smoke.py (reports present, Findings opener, CADS orientation checks, no OOM fallback).
#                   Skipped when an earlier smoke passed. Stops the launch if it fails.
#   4 workers       one process per GPU; each claims studies (atomic mkdir), CT-RATE first, then in-house; waits
#                   until its GPU has FORA_MIN_FREE_MIB free (default 86,000 MiB: the writer alone is ~64 GB).
#   5 merge         reports.csv (CT-RATE: eval order; in-house: manifest order + rate_arm.csv)
# Outputs: runs/external_baselines/ctrate/fora (reports, results/*.json), runs/external_baselines/inhouse/fora (reports
# only). In-house image-derived data (work dirs, CADS masks, per-study result JSON, temp files) stays group-only under
# $IM_DERIVED/fora (default /workspace/data/inhouse/derived_inhouse_rerun/fora).
# Settings: FORA_GPUS ("0 1 2 3"), FORA_MIN_FREE_MIB (86000), FORA_CHUNK (12), FORA_OOM_CAPS ("131072,65536": writer
# visual-token caps tried after an OOM; changes that study's output and is recorded per study; "" = fail instead).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/env.sh"
export FORA_REPO FORA_WEIGHTS CADS_PY CADS_REPO
STATE="$REPO/runs/external_baselines/fora_launch"
OUT_CT="$REPO/runs/external_baselines/ctrate/fora"
OUT_IH="$REPO/runs/external_baselines/inhouse/fora"
DERIVED="${IM_DERIVED:-/workspace/data/inhouse/derived_inhouse_rerun}/fora"
WORK_CT="$WORK/cache/fora/ctrate_work"
GPUS="${FORA_GPUS:-0 1 2 3}"
MIN_FREE_MIB="${FORA_MIN_FREE_MIB:-86000}"
CHUNK="${FORA_CHUNK:-12}"
OOM_CAPS="${FORA_OOM_CAPS-131072,65536}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUTF8=1
mkdir -p "$STATE/logs"

say() { echo "$(date '+%F %T') $*"; }
step() { echo "$*" > "$STATE/step"; say "== step: $*"; }
alive() { [ -f "$STATE/main.pid" ] && kill -0 "$(cat "$STATE/main.pid")" 2>/dev/null; }

free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null | tr -d ' '; }
wait_gpu() {  # gpu
  local n=0
  while true; do
    local f; f=$(free_mib "$1"); f=${f:-0}
    [ "$f" -ge "$MIN_FREE_MIB" ] && return 0
    [ $((n % 12)) -eq 0 ] && say "GPU $1: ${f} MiB free < ${MIN_FREE_MIB}; waiting"
    n=$((n + 1)); sleep 300
  done
}

run_cohort() {  # cohort gpu tag out-root-for-smoke(optional) extra args...
  local c=$1 g=$2 tag=$3 smoke=$4; shift 4
  if [ "$c" = ctrate ]; then
    local out="${smoke:+$smoke/ctrate}"; out="${out:-$OUT_CT}"
    local work="${smoke:+$smoke/work_ct}"; work="${work:-$WORK_CT}"
    CUDA_VISIBLE_DEVICES=$g "$PY" "$HERE/run_fora.py" --cohort ctrate --tag "$tag" --out-dir "$out" \
      --work-root "$work/gpu$g" --results-dir "$out/results" --chunk "$CHUNK" --oom-token-caps "$OOM_CAPS" "$@"
  else
    local d="$DERIVED${smoke:+/smoke}"
    local out="${smoke:+$smoke/inhouse}"; out="${out:-$OUT_IH}"
    ( umask 007; mkdir -p "$d/tmp/gpu$g"; export TMPDIR="$d/tmp/gpu$g"
      CUDA_VISIBLE_DEVICES=$g "$PY" "$HERE/run_fora.py" --cohort inhouse --tag "$tag" --out-dir "$out" \
        --work-root "$d/work/gpu$g" --results-dir "$d/results" --chunk "$CHUNK" --oom-token-caps "$OOM_CAPS" "$@" )
  fi
}

worker() {  # gpu cohorts...
  local g=$1; shift
  wait_gpu "$g"
  for c in "$@"; do
    say "GPU $g: $c"
    run_cohort "$c" "$g" "gpu$g" "" --claim-dir "$STATE/claims/$c" || say "GPU $g: $c exited $? (failures recorded)"
  done
  say "GPU $g: done"
}

main() {  # cohorts...
  echo $$ > "$STATE/main.pid"
  step envcheck
  bash "$HERE/setup_env.sh" --check || { step "FAILED: env check (bash $HERE/setup_env.sh)"; exit 1; }
  step cads_weights
  mkdir -p "$CADS_WEIGHTS_PATH"
  HF_HUB_OFFLINE=0 "$CADS_PY" - <<'EOF' || { step "FAILED: CADS weight download"; exit 1; }
from cads.utils.libs import check_or_download_model_weights, get_model_weights_dir
for t in range(551, 560):
    check_or_download_model_weights(t, "reference")
print("CADS weights ready:", get_model_weights_dir("reference"))
EOF
  if ! { [ -f "$STATE/smoke/verdict.json" ] && grep -q '"passed": true' "$STATE/smoke/verdict.json"; }; then
    step smoke
    local g best=-1 bf=0
    while [ "$best" -lt 0 ]; do
      for g in $GPUS; do local f; f=$(free_mib "$g"); f=${f:-0}; [ "$f" -gt "$bf" ] && { bf=$f; best=$g; }; done
      [ "$bf" -ge "$MIN_FREE_MIB" ] || { say "no GPU with ${MIN_FREE_MIB} MiB free (best $bf); waiting"; best=-1; bf=0; sleep 300; }
    done
    say "smoke on GPU $best"
    rm -rf "$STATE/smoke"; mkdir -p "$STATE/smoke"
    "$PY" - "$STATE/smoke/expected.json" "$@" <<'EOF'
import json, sys
sys.path.insert(0, "fora")
from common import ctrate
from inhouse_rerun import pick
import run_fora
units = run_fora.ctrate_units()
by_n = {}
for u in units:
    by_n.setdefault(len(u["series"]), u)
ct = [by_n[2]["volume"], by_n[1]["volume"], by_n[max(by_n)]["volume"]]
exp = {}
if "ctrate" in sys.argv[2:]:
    exp["ctrate"] = ct
    exp["allow_cap"] = [ct[2]]
if "inhouse" in sys.argv[2:]:
    exp["inhouse"] = pick.smoke_volumes()
open(sys.argv[1], "w").write(json.dumps(exp, indent=1))
print(exp)
EOF
    for c in "$@"; do
      local vols; vols=$("$PY" -c "import json,sys; print(','.join(json.load(open(sys.argv[1]))[sys.argv[2]]))" \
        "$STATE/smoke/expected.json" "$c")
      run_cohort "$c" "$best" smoke "$STATE/smoke" "--studies=$vols" --keep-work || say "smoke $c exited $?"
    done
    "$PY" "$HERE/check_smoke.py" "$STATE/smoke" || { step "FAILED: smoke (bash $HERE/run.sh status)"; exit 1; }
    rm -rf "$STATE/smoke/work_ct"
  fi
  step workers
  rm -rf "$STATE/claims"; : > "$STATE/worker.pids"
  for g in $GPUS; do
    setsid bash "$HERE/run.sh" _worker "$g" "$@" > "$STATE/logs/worker_gpu$g.log" 2>&1 < /dev/null &
  done
  wait
  step merge
  (cd "$BASE" && [ -d "$OUT_CT/parts" ] && "$PY" -c "from common import ctrate; print('CT-RATE reports.csv rows/missing:', ctrate.merge_parts('$OUT_CT'))")
  (cd "$BASE" && [ -d "$OUT_IH/parts" ] && "$PY" -m common.cohort --merge inhouse "$OUT_IH")
  step "done ($(date '+%F %T'))"
}

case "${1:-}" in
  start)
    shift; [ $# -eq 0 ] || [ "$1" = all ] && set -- ctrate inhouse
    for c in "$@"; do [ "$c" = ctrate ] || [ "$c" = inhouse ] || { echo "unknown cohort $c" >&2; exit 2; }; done
    if alive; then echo "already running (pid $(cat "$STATE/main.pid")); bash $0 status" >&2; exit 1; fi
    command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1 || { echo "no GPU visible (run on the GPU host)" >&2; exit 1; }
    [ -f "$FORA_WEIGHTS/ct/writer.pt" ] && [ -f "$FORA_WEIGHTS/gemma-4-31B-it/model-00001-of-00002.safetensors" ] \
      || { echo "weights missing under $FORA_WEIGHTS" >&2; exit 1; }
    bash "$HERE/setup_env.sh" --check >/dev/null 2>&1 || { echo "env check failed: bash $HERE/setup_env.sh" >&2; exit 1; }
    if [[ " $* " == *" inhouse "* ]]; then
      ( umask 007; mkdir -p "$DERIVED" ) || { echo "cannot create $DERIVED" >&2; exit 1; }
      "$PY" -c "import sys; sys.path.insert(0, '$BASE'); from common import cohort; from inhouse_rerun import orient; \
v = list(cohort._load('inhouse')); [orient.flip_z(x) for x in v]; import os; assert os.path.exists(cohort.path('inhouse', v[0])); \
print('in-house:', len(v), 'scans, all in the zfix table')" || { echo "in-house preflight failed" >&2; exit 1; }
    fi
    setsid nohup bash "$HERE/run.sh" _main "$@" > "$STATE/logs/main.log" 2>&1 < /dev/null &
    echo "started (pid $!): cohorts $*. Progress: bash $0 status   (log: $STATE/logs/main.log)"
    ;;
  _main) shift; cd "$BASE" && main "$@" ;;
  _worker) shift; echo $$ >> "$STATE/worker.pids"; cd "$BASE" && worker "$@" ;;
  status)
    if alive; then echo "launcher: running (pid $(cat "$STATE/main.pid"))"; else echo "launcher: not running"; fi
    "$PY" "$HERE/status.py" "$STATE" "$OUT_CT" "$OUT_IH"
    command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
      --format=csv,noheader 2>/dev/null | sed 's/^/GPU /'
    tail -n 3 "$STATE/logs/main.log" 2>/dev/null
    ;;
  stop)
    for f in "$STATE/worker.pids" "$STATE/main.pid"; do
      [ -f "$f" ] || continue
      while read -r p; do [ -n "$p" ] && kill -TERM -- "-$p" 2>/dev/null && echo "stopped group $p"; done < "$f"
    done
    rm -f "$STATE/main.pid"; echo "stopped. 'bash $0 start' resumes."
    ;;
  *) sed -n '2,25p' "$0"; exit 2 ;;
esac
