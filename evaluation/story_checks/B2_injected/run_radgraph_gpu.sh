#!/usr/bin/env bash
# F1-RadGraph on the saved B2 edits, fire-and-forget on one GPU (default GPU 3).
#   bash run_radgraph_gpu.sh start [gpu]   |   bash run_radgraph_gpu.sh status   |   bash run_radgraph_gpu.sh stop
set -u
HERE=/workspace/code/evaluation/story_checks/B2_injected
REPO=/workspace/code
LOG=$HERE/b2_radgraph.log; PID=$HERE/b2_radgraph.pid
case "${1:-status}" in
  start)
    GPU=${2:-3}
    if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then echo "already running (pid $(cat "$PID"))"; exit 0; fi
    cd "$REPO" && CUDA_VISIBLE_DEVICES=$GPU HF_HOME=/workspace/data/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=$REPO \
      setsid nohup "$REPO/.venv/bin/python" -u "$HERE/b2_radgraph.py" > "$LOG" 2>&1 < /dev/null &
    echo $! > "$PID"; echo "started on GPU $GPU (pid $!), log: $LOG";;
  status)
    if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then echo "running (pid $(cat "$PID"))"; else echo "not running"; fi
    grep -v -i warn "$LOG" 2>/dev/null | tail -12;;
  stop)
    [ -f "$PID" ] && kill "$(cat "$PID")" 2>/dev/null && echo "stopped" || echo "not running";;
esac
