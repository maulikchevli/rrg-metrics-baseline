#!/usr/bin/env bash
# One in-house imaging arm on the orientation-fixed tokens (emb/inhouse_ofix); recipe of inhouse_image/run_inhouse_arm.sh except
# FT epochs (configs/*_ofix.yaml, see make_configs.py), generation batch size (INFER_BS, default 32; falls back to 8)
# and no English report metrics (the in-house tables use RATE-87 / CTFB / measurement / CRG / localization only).
#   bash run_arm_ofix.sh <gpu> <global|lesion|anat|hybrid> <noft|ft|ftev|all>     finished stages are skipped
#   FT_TAG=ft12: fine-tune/eval with the original 12-epoch recipe (configs/*_ofix_ft12*.yaml) into <arm>_inhouse_ft12 / <arm>_ft12.jsonl
#   gen_shard.on (file next to this script): generation is split over this GPU + idle GPUs (idle_gpus.py, infer_shard.py),
#   same batches as one GPU, outputs merged in order; any problem -> the single-GPU generation below
set -uo pipefail
GPU="${1:?usage: run_arm_ofix.sh <gpu> <arm> <noft|ft|ftev|all>}"; ARM="${2:?arm}"; STAGE="${3:-all}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; source "$HERE/ofix_env.sh"
export CUDA_VISIBLE_DEVICES="$GPU" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
STEM="${ARM_STEM[$ARM]:?unknown arm $ARM}"; CKPT="${ARM_CKPT[$ARM]}"; TAG="${FT_TAG:-ft}"   # ft = 4-epoch run, ft12 = 12 epochs
CFG="$HERE/configs/${STEM}_inhouse_ofix$([ "$TAG" = ft ] || echo "_$TAG").yaml"; CFG_EVAL="$HERE/configs/${STEM}_inhouse_eval_ofix.yaml"
FT_OUT="$OUT_NEW/${ARM}_inhouse_${TAG}"; LOG="$LOGD/arm_${ARM}.log"
mkdir -p "$OUT_NEW/partial" "$LOGD"; cd "$INHOUSE_REPO"
say(){ echo "[arm:$ARM gpu:$GPU $(date +%F' '%T)] $*" | tee -a "$LOG"; }
run(){ echo "[$(date +%T)] + $*" >>"$LOG"; "$@" >>"$LOG" 2>&1; }
gen(){  # <checkpoint> <final jsonl>: generate into partial/ (batch INFER_BS, retry at 8), move into place on success
  local tmp="$OUT_NEW/partial/$(basename "$2")" bs
  [ -f "$HERE/gen_shard.on" ] && gen_sharded "$@" && return 0
  for bs in "${INFER_BS:-32}" 8; do
    rm -f "$tmp"
    run "$PY" -m vlm_rrg.models.vlm_3d.infer --config "$CFG_EVAL" --checkpoint "$1" --output "$tmp" \
        --n 999999 --split validation --max-new-tokens 512 --batch-size "$bs" && { mv "$tmp" "$2"; return 0; }
    say "generation failed at batch $bs"
  done
  return 1
}
gen_sharded(){  # <checkpoint> <final jsonl>: shard k of n on GPU k of (this GPU + idle GPUs), checked and merged in order
  local tmp="$OUT_NEW/partial/$(basename "$2")" bs="${INFER_BS:-32}" g k n rows want tot=0 fail=0 gpus pids=()
  gpus=("$GPU" $("$PY" "$HERE/idle_gpus.py" "$GPU" 4)); n=${#gpus[@]}
  [ "$n" -gt 1 ] || return 1
  say "sharded generation on GPUs ${gpus[*]} -> $(basename "$2")"
  for ((k = 0; k < n; k++)); do
    rm -f "$tmp.s$k" "$tmp.s$k.expect"
    echo "[$(date +%T)] + SHARD=$k/$n gpu ${gpus[$k]} infer_shard.py -> $tmp.s$k" >>"$LOG"
    CUDA_VISIBLE_DEVICES="${gpus[$k]}" SHARD="$k/$n" "$PY" "$HERE/infer_shard.py" --config "$CFG_EVAL" --checkpoint "$1" \
      --output "$tmp.s$k" --n 999999 --split validation --max-new-tokens 512 --batch-size "$bs" >>"${LOG%.log}_s$k.log" 2>&1 &
    pids+=($!)
  done
  for g in "${pids[@]}"; do wait "$g" || fail=1; done
  read -r _ want < "$tmp.s0.expect" 2>/dev/null || fail=1
  for ((k = 0; k < n; k++)); do
    read -r rows _ < "$tmp.s$k.expect" 2>/dev/null && [ -s "$tmp.s$k" ] && [ "$(wc -l < "$tmp.s$k")" -eq "$rows" ] || fail=1
    tot=$((tot + ${rows:-0}))
  done
  if [ "$fail" = 0 ] && [ "$tot" -eq "${want:--1}" ]; then
    for ((k = 0; k < n; k++)); do cat "$tmp.s$k"; done > "$tmp"
    if "$PY" -c "import json,sys; v=[json.loads(l)['volume_name'] for l in open(sys.argv[1])]; sys.exit(len(v) != len(set(v)) or len(v) != int(sys.argv[2]))" "$tmp" "$want"; then
      mv "$tmp" "$2"; rm -f "$tmp".s*; say "sharded generation done ($want reports on $n GPUs)"; return 0
    fi
  fi
  say "sharded generation failed or incomplete (see ${LOG%.log}_s*.log) -> single-GPU generation"; rm -f "$tmp" "$tmp".s*
  return 1
}
noft(){ [ -s "$OUT_NEW/${ARM}_noft.jsonl" ] && return 0
  say "no-FT eval -> ${ARM}_noft.jsonl"; gen "$CKPT" "$OUT_NEW/${ARM}_noft.jsonl" || return 1
  say "no-FT done"; }
ft(){ [ -f "$FT_OUT/.ft_done" ] && return 0
  exec 9>"$OUT_NEW/.${TAG}_${ARM}.lock"; flock 9      # one fine-tune per arm at a time, however it was started
  [ -f "$FT_OUT/.ft_done" ] && return 0
  local c
  for c in "$CFG" "${CFG%.yaml}_bs2.yaml"; do        # micro-batch 8 x 3, else the original 2 x 12 (same effective 24)
    say "fine-tune -> $FT_OUT ($(basename "$c"))"
    run "$PY" -m vlm_rrg.models.vlm_3d.train --config "$c" --output-dir "$FT_OUT" --run-name "${ARM}_inhouse_${TAG}_ofix" --no-wandb \
      && { touch "$FT_OUT/.ft_done"; say "fine-tune done"; return 0; }
    say "fine-tune FAILED with $(basename "$c")"; [ -d "$FT_OUT" ] && mv "$FT_OUT" "$FT_OUT.failed_$(date +%s)"
  done
  return 1; }
ftev(){ [ -s "$OUT_NEW/${ARM}_${TAG}.jsonl" ] && return 0
  say "FT eval -> ${ARM}_${TAG}.jsonl"; gen "$FT_OUT" "$OUT_NEW/${ARM}_${TAG}.jsonl" || return 1
  say "FT eval done"; }
case "$STAGE" in
  noft|ft|ftev) "$STAGE" ;;
  all) noft && ft && ftev ;;
  *) echo "unknown stage $STAGE"; exit 1 ;;
esac
