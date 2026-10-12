# shared paths for the in-house imaging-arm orientation-fix re-run (sourced)
INHOUSE_REPO=/workspace/code/image_route/inhouse
PY=python
export PYTHONPATH="$INHOUSE_REPO" HF_HOME="${HF_HOME:-/workspace/data/hf_cache}"
REP="$INHOUSE_REPO/reports"
EMB_OLD="$INHOUSE_REPO/emb/inhouse"            # mirrored tokens (kept for the before/after)
EMB_NEW="$INHOUSE_REPO/emb/inhouse_ofix"       # orientation-fixed tokens
W3="$INHOUSE_REPO/emb/inhouse_weights_v3"      # mask sidecars are correct and reused unchanged
OUT_NEW="$INHOUSE_REPO/out_ofix"           # <arm>_noft.jsonl, <arm>_ft.jsonl, <arm>_inhouse_ft/
LOGD="$HERE/logs"; PIDF="$LOGD/orchestrator.pid"
GPUS=(${GPUS:-0 1 2 3})
declare -A ARM_GPU=( [global]=${GPUS[0]} [lesion]=${GPUS[1]} [anat]=${GPUS[2]} [hybrid]=${GPUS[3]} )
ARMS="${ARMS:-global lesion anat}"
declare -A ARM_STEM=( [global]=perceiver_qwen3vl_2b [lesion]=anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion
                      [anat]=anatomical_medarc_selectmerge_qwen3_5_2b [hybrid]=anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion_hybrid )
declare -A ARM_CKPT=( [global]=/workspace/checkpoints/perceiver_qwen3vl_2b_ddp4
                      [lesion]=/workspace/checkpoints/anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion
                      [anat]=/workspace/checkpoints/anatomical_medarc_selectmerge_qwen3_5_2b
                      [hybrid]=/workspace/checkpoints/anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion_hybrid )
SYM_STATE=/workspace/code/runs/symbolic_ofix/orchestrator_state.json
