#!/usr/bin/env bash
# Score FORA's two CT-RATE arms (ctrate/fora_meas = measurements on, ctrate/fora = measurements off) with the same
# scoring stages as every other CT-RATE re-run row (inhouse_rerun/scoring/score.sh). Safe to start before the
# generation run ends: it waits until run_fast.sh has written step "done", then checks both merged reports.csv files.
# Detaches; log: runs/external_baselines/fora_launch/logs/score_ctrate.log
#   bash baselines/fora/score_ctrate.sh          wait for the merge, then score (about 30 min after it)
#   bash baselines/fora/score_ctrate.sh status
#   bash baselines/fora/score_ctrate.sh stop
# Stages per arm (score.sh): ct_stage (copy of reports.csv, >= 99% of the 1,564 volumes) -> ct_cpu (labels, CRG,
# overlap; CPU) -> ct_loc (location; CPU) -> ct_ctfb (CT-FineBench judge, all GPUs) -> ct_paper (A2/A3/B1 with chance
# gains; CPU). Already-complete stages are skipped, so a re-run resumes.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R="$(cd "$HERE/../.." && pwd)"
STATE="$R/runs/external_baselines/fora_launch"
LOG="$STATE/logs/score_ctrate.log"
PIDF="$STATE/score_ctrate.pid"
SC="$R/baselines/inhouse_rerun/scoring/score.sh"
CT="$R/runs/external_baselines/ctrate"
mkdir -p "$STATE/logs"

say() { echo "$(date '+%F %T') $*"; }

main() {
  echo $$ > "$PIDF"
  say "waiting for the generation run to finish (step: $(cat "$STATE/step" 2>/dev/null))"
  until grep -q '^done' "$STATE/step" 2>/dev/null; do
    case "$(cat "$STATE/step" 2>/dev/null)" in FAILED*) say "generation run FAILED: $(cat "$STATE/step"); not scoring"; rm -f "$PIDF"; exit 1;; esac
    sleep 60
  done
  say "generation done: $(cat "$STATE/step")"
  for stem in fora_meas fora; do
    f="$CT/$stem/reports.csv"
    n=$(python3 -c "import csv,sys; r=list(csv.DictReader(open(sys.argv[1]))); print(len(r), sum(1 for x in r if not (x.get('generated_report') or x.get('report') or '').strip()))" "$f" 2>/dev/null)
    say "$stem reports.csv: rows/empty = ${n:-unreadable}"
    [ -n "$n" ] || { say "$stem: no readable reports.csv; stopping"; rm -f "$PIDF"; exit 1; }
  done
  for i in $(seq 1 120); do   # every GPU must be (nearly) free for the exclusive judge
    low=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '$1 < 80000' | wc -l)
    [ "$low" -eq 0 ] && break
    sleep 10
  done
  say "GPUs free; scoring"
  export GPUS=0,1,2,3 SCORING_RUNS="$R/runs/external_baselines" SCORING_WORK="$R/runs/external_baselines/inhouse_rerun" \
         SCORING_JUDGE_UTIL=0.5
  for spec in "fora_meas|FORA (meas. on)" "fora|FORA (meas. off)"; do
    stem=${spec%%|*}
    export SCORING_SRC="$CT/$stem" SCORING_DISPLAY="${spec#*|}"
    for st in ct_stage ct_cpu ct_loc ct_ctfb ct_paper; do
      if bash "$SC" done "$st" "$stem" >/dev/null 2>&1; then say "$stem $st: already complete"; continue; fi
      say "$stem $st: start"
      if bash "$SC" run "$st" "$stem"; then
        say "$stem $st: OK"
      else
        say "$stem $st: FAILED (rc $?); skipping the remaining stages of $stem"
        break
      fi
    done
  done
  rm -f "$PIDF"
  say "done"
}

case "${1:-start}" in
  start)
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
      echo "already running (pid $(cat "$PIDF")); log: $LOG"; exit 1
    fi
    command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1 || { echo "no GPU visible (run on the GPU host)" >&2; exit 1; }
    setsid nohup bash "$HERE/score_ctrate.sh" _main >> "$LOG" 2>&1 < /dev/null &
    echo "started (pid $!): waits for the CT-RATE merge, then scores fora_meas and fora (about 30 min). Log: $LOG"
    ;;
  _main) main ;;
  status) grep -E "waiting|generation|reports.csv|start|OK|FAILED|complete|GPUs free|done" "$LOG" 2>/dev/null | tail -n 20 ;;
  stop)
    if [ -f "$PIDF" ]; then kill -- -"$(ps -o pgid= -p "$(cat "$PIDF")" | tr -d ' ')" 2>/dev/null; rm -f "$PIDF"; echo "stopped"; else echo "not running"; fi ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac
