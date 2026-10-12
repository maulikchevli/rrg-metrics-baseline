#!/usr/bin/env bash
# Scoring of the in-house Ker-VLJEPA-3B reports. run_inhouse.sh calls it after the merge; it can be re-run by hand.
#   1. rate_arm.csv -> evaluation/inhouse_rate/arms/ker_vljepa_3b.csv (an existing, different file is never overwritten)
#   2. German RATE-87 (run_german_f1.sh, judge on GPU $JUDGE_GPU, default 0) once no other RATE run is active (all
#      share rate_de/rate_work/); skipped if rate_out/rate_ker_vljepa_3b/ already exists, since RATE would reuse it
#   3. inhouse_extra.sh, if present (further in-house metrics)
# Log: runs/external_baselines/logs/inhouse/ker_vljepa_3b/post.log
set -uo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; R="$(cd "$D/../.." && pwd)"
ARM=${ARM:-ker_vljepa_3b}; export ARM; OUT="$R/runs/external_baselines/inhouse/$ARM"; SL="$R/runs/external_baselines/logs/inhouse/$ARM"
RATE_DIR=/workspace/code/evaluation/inhouse_rate; JUDGE_GPU=${JUDGE_GPU:-0}
say(){ echo "[$(date '+%F %T')] $*"; }
mkdir -p "$SL"; exec >>"$SL/post.log" 2>&1
src="$OUT/rate_arm.csv"; dst="$RATE_DIR/arms/$ARM.csv"
[ -s "$src" ] || { say "no $src: nothing to score"; exit 1; }
rate=1
if [ -e "$dst" ] && ! cmp -s "$src" "$dst"; then
  say "$dst exists and differs from $src: not overwritten, RATE skipped"; rate=0
elif [ -e "$RATE_DIR/rate_out/rate_$ARM" ] && ! [ -e "$dst" ]; then
  say "$RATE_DIR/rate_out/rate_$ARM exists without an arm CSV: RATE would reuse it, skipped"; rate=0
else
  [ -e "$dst" ] || { cp "$src" "$dst" && say "copied -> $dst ($(($(wc -l <"$src") - 1)) reports)"; }
fi
if [ "$rate" = 1 ]; then
  while pgrep -f run_german_f1.sh >/dev/null; do say "another RATE run is active; waiting"; sleep 300; done
  say "German RATE-87 for $ARM (judge GPU $JUDGE_GPU)"
  ARMS="$ARM" GPU="$JUDGE_GPU" bash "$RATE_DIR/run_german_f1.sh" >>"$SL/rate.log" 2>&1
  say "RATE exit $? (log $SL/rate.log; table $RATE_DIR/results/f1_table.md)"
fi
if [ -f "$D/inhouse_extra.sh" ]; then
  say "inhouse_extra.sh"; bash "$D/inhouse_extra.sh"; say "inhouse_extra.sh exit $?"
fi
say "post done"
