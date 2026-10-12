#!/usr/bin/env bash
# =============================================================================
# Fire-and-forget: run the external-baseline GPU jobs that the live scheduler skipped or has
# not reached yet, NOW, on all 4 GPUs next to its ClinFusion shards (~23 GB of each H100
# NVL's 94 GB). Detaches itself; safe to close the terminal.
#
#   bash /workspace/code/baselines/launch_alongside.sh          # start
#   bash /workspace/code/baselines/launch_alongside.sh status   # progress
#   bash /workspace/code/baselines/launch_alongside.sh stop     # stop these jobs
# Run status/stop as the account that launched, from a normal shell on the host (not a sandbox).
#
# Jobs (one process group each, logged; failed shards are retried once and resume per volume):
#   btb3d_diag  GPU $DIAG_GPU  btb3d/run.sh diagnose (~10-20 min, ~22 GB, 2 h limit) ->
#               _work/cache/btb3d/diagnose.json; skipped if that is newer than diagnose.py
#   reg2rg_<i>  GPU i          reg2rg shard i/4 (~3-4 h)
#   astra_<i>   GPU i          astra shard i/4 (~0.5-1 h); on $DIAG_GPU it starts after the diagnostic
# Each arm is merged into runs/external_baselines/ctrate/<arm>/reports.csv once its 4 shards end.
# A job starts only when its GPU has enough free memory (checked every 60 s). If The scheduler
# is already running that arm, the job is skipped and the scheduler does the shard and the merge.
# The scheduler is otherwise left alone: it waits for a GPU while one of these jobs holds it
# (>4 GB rule), and when it reaches Astra its shards find every volume done and exit at once.
#
# Overrides (env): GPUS=0,1,2,3  JOBS=btb3d_diag,reg2rg,astra  DIAG_GPU=2  DIAG_FORCE=1 (rerun)
#                  DRY_RUN=1 (print the plan)  ALONGSIDE_STATE=<dir> (independent second instance)
# Logs: runs/external_baselines/logs/alongside/{launcher.log,summary.tsv}
#       runs/external_baselines/logs/<arm>/alongside_*.log
# =============================================================================
set -uo pipefail
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SELF="$BASE/$(basename "${BASH_SOURCE[0]}")"
REPO="$(dirname "$BASE")"
RES="$REPO/runs/external_baselines/ctrate"
LOGS="$REPO/runs/external_baselines/logs"
ST="${ALONGSIDE_STATE:-$LOGS/alongside}"     # launcher.pid, pidns, run/<job>.pid, summary.tsv
GPUS=${GPUS:-0,1,2,3}
JOBS=${JOBS:-btb3d_diag,reg2rg,astra}
DIAG_GPU=${DIAG_GPU:-2}
DIAG_FORCE=${DIAG_FORCE:-}
DRY_RUN=${DRY_RUN:-}
STAGGER=${STAGGER:-$([ -n "$DRY_RUN" ] && echo 0 || echo 20)}         # s between job starts
REPEAT_DELAY=$([ -n "$DRY_RUN" ] && echo 0 || echo 180)                # 2nd shard on one GPU
SHARDS=4                                     # the scheduler's i/4 split: same parts/<i>of4.csv files
DIAG_JSON="$BASE/_work/cache/btb3d/diagnose.json"
mkdir -p "$ST/run"

say() { echo "[$(date '+%F %T')] $*"; }
has() { [[ ",$JOBS," == *",$1,"* ]]; }
# pgrep reads /proc, so it also sees process groups owned by other accounts (kill -0 cannot)
alive_group() { [ -n "${1:-}" ] && pgrep -g "$1" > /dev/null 2>&1; }
# pid files only mean something in the PID namespace that launched (not from a sandbox)
same_ns() {
  local ns; ns=$(cat "$ST/pidns" 2>/dev/null)
  [ -z "$ns" ] || [ "$ns" = "$(readlink /proc/self/ns/pid 2>/dev/null)" ]
}
smi() { timeout -k 5 30 nvidia-smi "$@" 2>/dev/null 9>&-; }
sched_runs() {   # The scheduler is running a job of arm $1 (running.pids: "<pgid>\t<arm>:<kind>...")
  awk -F'\t' -v a="$1:" 'index($2, a) == 1 { f = 1 } END { exit !f }' "$LOGS/running.pids" 2>/dev/null
}
IFS=, read -ra GPU_LIST <<< "$GPUS"
gpu_for() { echo "${GPU_LIST[$(( $1 % ${#GPU_LIST[@]} ))]}"; }

count_done() {   # distinct volumes with a report in <arm>/parts/*.csv (smoke parts included)
  python3 - "$RES/$1" <<'PY'
import csv, glob, sys
done = set()
for p in glob.glob(sys.argv[1] + "/parts/*.csv"):
    with open(p, newline="", encoding="utf-8") as f:
        done |= {r["VolumeName"] for r in csv.DictReader(f)}
print(len(done))
PY
}

status() {
  local lp f pg n=0 age
  lp=$(cat "$ST/launcher.pid" 2>/dev/null)
  if alive_group "$lp"; then
    echo "launcher: running (pid $lp, user $(ps -o user= -p "$lp" 2>/dev/null | tr -d ' '))"
  else
    echo "launcher: not running"
  fi
  echo "jobs running:"
  for f in "$ST"/run/*.pid; do
    [ -e "$f" ] || continue
    pg=$(cat "$f" 2>/dev/null)
    if alive_group "$pg"; then echo "  $(basename "$f" .pid) (pgid $pg)"; n=$((n + 1)); fi
  done
  [ "$n" -eq 0 ] && echo "  none"
  echo
  printf "%-14s %s\n" arm reports
  for a in reg2rg astra clinfusion_8b; do printf "%-14s %4s/1564\n" "$a" "$(count_done "$a")"; done
  if [ -f "$DIAG_JSON" ]; then echo "btb3d diagnose.json: written $(date -r "$DIAG_JSON" '+%F %T')"
  else echo "btb3d diagnose.json: not yet"; fi
  if [ -f "$ST/summary.tsv" ]; then echo; column -t -s $'\t' "$ST/summary.tsv"; fi
  if [ -f "$ST/launcher.log" ]; then echo; echo "launcher.log (last 5 lines):"; tail -n 5 "$ST/launcher.log"; fi
  echo
  age=$(( $(date +%s) - $(date -r "$LOGS/running.pids" +%s 2>/dev/null || echo 0) ))
  if [ "$age" -lt 120 ]; then
    echo "The scheduler: alive, running $(cut -f2 "$LOGS/running.pids" | paste -sd' ')"
  else
    echo "The scheduler: no update for ${age}s (finished or stopped)"
  fi
  smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader | sed 's/^/GPU /'
  return 0
}

stop() {
  local lp owner f pg sig
  lp=$(cat "$ST/launcher.pid" 2>/dev/null)
  owner=$(ps -o user= -p "$lp" 2>/dev/null | tr -d ' ')
  if [ -n "$owner" ] && [ "$owner" != "$(id -un)" ]; then
    echo "the launcher runs as $owner: run stop as $owner"; return 1
  fi
  # TERM the launcher first (no retries or new jobs), then the jobs; then KILL whatever is left
  for sig in TERM KILL; do
    for f in "$ST/launcher.pid" "$ST"/run/*.pid; do
      [ -e "$f" ] || continue
      pg=$(cat "$f" 2>/dev/null)
      if alive_group "$pg"; then kill -"$sig" -- "-$pg" 2>/dev/null && echo "$sig $(basename "$f" .pid) (pgid $pg)"; fi
    done
    if [ "$sig" = TERM ]; then sleep 10; fi
  done
  for f in "$ST/launcher.pid" "$ST"/run/*.pid; do
    [ -e "$f" ] || continue
    pg=$(cat "$f" 2>/dev/null)
    if alive_group "$pg"; then echo "WARNING: $(basename "$f" .pid) (pgid $pg) is still alive; pid file kept"
    else rm -f "$f"; fi
  done
  echo "stopped. Launching again resumes every shard (finished volumes are skipped)."
}

free_mib() {   # free MiB on GPU $1 (nvidia-smi index = PCI order); empty if nvidia-smi fails
  smi -i "$1" --query-gpu=memory.used,memory.total --format=csv,noheader,nounits \
    | awk -F', *' 'NR == 1 && $2 > 0 { print $2 - $1 }'
}

wait_mem() {   # gpu need_mib name: block until the GPU has need_mib free
  local f noted=""
  while :; do
    f=$(free_mib "$1")
    if [ -z "$f" ]; then say "WARNING: nvidia-smi failed; starting $3 without a memory check"; return 0; fi
    if [ "$f" -ge "$2" ]; then return 0; fi
    if [ -z "$noted" ]; then say "$3 waits: GPU $1 has $f MiB free, needs $2"; noted=1; fi
    sleep 60
  done
}

run_job() {   # name gpu need_mib retries log -- cmd...
  local name=$1 gpu=$2 need=$3 retries=$4 log=$5 arm=${1%_*} try=0 rc t0 spid
  shift 6
  if [ -n "$DRY_RUN" ]; then
    say "DRY $name on GPU $gpu (needs $need MiB free, retries $retries) -> $log"
    say "    \$ $*"
    return 0
  fi
  mkdir -p "$(dirname "$log")"
  while :; do
    wait_mem "$gpu" "$need" "$name"
    if [ "$name" != btb3d_diag ] && sched_runs "$arm"; then
      say "SKIP   $name: The scheduler is running $arm (it does this shard)"; return 0
    fi
    try=$((try + 1)); t0=$(date +%s)
    printf '\n===== [%s] START %s on GPU %s (attempt %d) =====\n$ %s\n' \
      "$(date '+%F %T')" "$name" "$gpu" "$try" "$*" >> "$log"
    # Own session and process group; the job records its pgid for status/stop. fd 9 (the
    # launcher lock) is not inherited.
    setsid -w bash -c 'echo $$ > "$0"; exec "$@"' "$ST/run/$name.pid" "$@" >> "$log" 2>&1 < /dev/null 9>&- &
    spid=$!
    say "START  $name on GPU $gpu (attempt $try)  log: $log"
    wait "$spid"; rc=$?
    rm -f "$ST/run/$name.pid"
    printf '===== [%s] END %s exit=%d =====\n' "$(date '+%F %T')" "$name" "$rc" >> "$log"
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$gpu" "$(date -d "@$t0" '+%F %T')" "$(date '+%F %T')" \
      "$(awk -v s=$(( $(date +%s) - t0 )) 'BEGIN { printf "%.2f", s / 3600 }')" "$rc" >> "$ST/summary.tsv"
    if [ "$rc" -eq 0 ]; then say "DONE   $name on GPU $gpu"; return 0; fi
    say "FAILED $name on GPU $gpu exit=$rc"
    if [ "$try" -gt "$retries" ]; then return "$rc"; fi
    say "RETRY  $name"
    sleep 30
  done
}

diag_chain() {
  if [ -z "$DIAG_FORCE" ] && [ "$DIAG_JSON" -nt "$BASE/btb3d/diagnose.py" ]; then
    say "SKIP   btb3d_diag: diagnose.json already written $(date -r "$DIAG_JSON" '+%F %T') (DIAG_FORCE=1 reruns it)"
    touch "$ST/diag.done"; return 0
  fi
  if ! run_job btb3d_diag "$DIAG_GPU" 26000 0 "$LOGS/btb3d/diagnose.log" -- \
      timeout -k 60 2h bash "$BASE/btb3d/run.sh" diagnose "$DIAG_GPU"; then
    say "btb3d_diag failed (see $LOGS/btb3d/diagnose.log). Rerun it alone, next to this launcher:"
    say "    ALONGSIDE_STATE=$LOGS/alongside_diag JOBS=btb3d_diag DIAG_FORCE=1 bash $SELF"
  fi
  touch "$ST/diag.done"
  if [ -f "$DIAG_JSON" ]; then say "btb3d diagnose.json (written $(date -r "$DIAG_JSON" '+%F %T')): $DIAG_JSON"; fi
}

shard_chain() {   # arm i need_mib
  local arm=$1 i=$2 need=$3 g
  g=$(gpu_for "$i")
  if [ "$arm" = astra ] && [ "$g" = "$DIAG_GPU" ] && has btb3d_diag; then
    say "WAIT   astra_$i on GPU $g: starts after btb3d_diag"
    while [ ! -e "$ST/diag.done" ]; do sleep 30; done   # one big job at a time next to ClinFusion
  fi
  run_job "${arm}_$i" "$g" "$need" 1 "$LOGS/$arm/alongside_full_${i}of${SHARDS}.log" -- \
    bash "$BASE/$arm/run.sh" infer "$g" --shard "$i/$SHARDS"
}

arm_chain() {   # arm need_mib: all shards in parallel (staggered), then merge into reports.csv
  local arm=$1 need=$2 i pids=()
  for ((i = 0; i < SHARDS; i++)); do
    # a second shard on the same GPU (GPUS with < 4 entries) starts later, once the first has
    # loaded, so its free-memory check sees real usage
    ( sleep $(( i / ${#GPU_LIST[@]} * REPEAT_DELAY )); shard_chain "$arm" "$i" "$need" ) &
    pids+=($!)
    sleep "$STAGGER"   # staggered model loads; also keeps reg2rg's /tmp/r2r-<uid> symlink setup serial
  done
  wait "${pids[@]}"
  if [ -n "$DRY_RUN" ]; then say "DRY merge $arm"; return 0; fi
  if sched_runs "$arm"; then
    say "SKIP   merge $arm: The scheduler runs $arm and merges after each of its jobs"; return 0
  fi
  if bash "$BASE/$arm/run.sh" merge >> "$LOGS/$arm/alongside_merge.log" 2>&1; then
    say "MERGED $arm: $(count_done "$arm")/1564 -> $RES/$arm/reports.csv"
  else
    say "merge FAILED for $arm (see $LOGS/$arm/alongside_merge.log)"
  fi
}

case "${1:-}" in
  status|stop)
    same_ns || { echo "ERROR: launched in another PID namespace (a sandbox?); run '$1' from the shell that launched it"; exit 1; }
    "$1"; exit $? ;;
  --foreground) ;;
  "")
    lp=$(cat "$ST/launcher.pid" 2>/dev/null)
    if alive_group "$lp"; then echo "already running (launcher pid $lp). Progress: bash $SELF status"; exit 1; fi
    for f in "$ST"/run/*.pid; do
      [ -e "$f" ] || continue
      pg=$(cat "$f" 2>/dev/null)
      if alive_group "$pg"; then
        echo "$(basename "$f" .pid) from an earlier launch is still running (pgid $pg). First: bash $SELF stop"; exit 1
      fi
    done
    if [ -n "$DRY_RUN" ]; then exec bash "$SELF" --foreground; fi
    setsid nohup bash "$SELF" --foreground >> "$ST/launcher.log" 2>&1 < /dev/null &
    lpid=$!
    sleep 3
    if ! kill -0 "$lpid" 2>/dev/null; then echo "launcher exited at once:"; tail -n 3 "$ST/launcher.log"; exit 1; fi
    echo "launched (pid $lpid): jobs=[$JOBS] gpus=[$GPUS], BTB3D diagnostic on GPU $DIAG_GPU"
    echo "  progress: bash $SELF status"
    echo "  log:      tail -f $ST/launcher.log"
    echo "  stop:     bash $SELF stop"
    exit 0 ;;
  *) sed -n '2,27p' "$SELF"; exit 2 ;;
esac

{   # ---- detached launcher. Braced, so bash parses it whole: editing this file mid-run is safe ----
exec 9> "$ST/launcher.lock"
flock -n 9 || { say "another launcher holds $ST/launcher.lock; exiting"; exit 1; }
echo $$ > "$ST/launcher.pid"
readlink /proc/self/ns/pid > "$ST/pidns" 2>/dev/null
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1
# The official clones under _work/third_party belong to main. From any other account git refuses
# them ("dubious ownership"), which made btb3d/run.sh report "env/clone missing". safe.directory
# may be set at command scope (these env vars, appended to any existing ones); nothing on disk changes.
n=${GIT_CONFIG_COUNT:-0}
export "GIT_CONFIG_KEY_$n=safe.directory" "GIT_CONFIG_VALUE_$n=*" GIT_CONFIG_COUNT=$((n + 1))
[ -f "$ST/summary.tsv" ] || printf 'job\tgpu\tstart\tend\thours\texit\n' > "$ST/summary.tsv"
rm -f "$ST/diag.done"

say "=== launch as $(id -un): jobs=[$JOBS] gpus=[$GPUS] diag_gpu=$DIAG_GPU${DRY_RUN:+ (dry run)}"
smi --query-gpu=index,memory.used,memory.total,compute_mode --format=csv,noheader | sed 's/^/  GPU /'
pids=()
if has btb3d_diag; then diag_chain & pids+=($!); sleep "$STAGGER"; fi
if has reg2rg; then arm_chain reg2rg 20000 & pids+=($!); sleep "$(( STAGGER / 2 ))"; fi
if has astra; then arm_chain astra 22000 & pids+=($!); fi
wait "${pids[@]}"
say "=== all jobs finished"
rm -f "$ST/launcher.pid"
status
exit 0
}
