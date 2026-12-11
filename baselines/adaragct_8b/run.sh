#!/usr/bin/env bash
# Manual entry points (the in-house launcher uses inhouse_rerun/arms/adaragct.py, which runs the same scripts):
#   bash run.sh prepare                      env (uv, lock) + hash-checked downloads (network)
#   bash run.sh check                        env + downloads complete?
#   bash run.sh extract <gpu> [extract_features.py args]
#   bash run.sh infer <gpu> [infer.py args]
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ARM_DIR"
case "${1:-}" in
  prepare) bash build_env.sh && python3 download.py ;;
  check)   bash build_env.sh --check && python3 download.py --check ;;
  extract) g=$2; shift 2; CUDA_VISIBLE_DEVICES=$g CUDA_DEVICE_ORDER=PCI_BUS_ID exec "$PY" -u extract_features.py "$@" ;;
  infer)   g=$2; shift 2; CUDA_VISIBLE_DEVICES=$g CUDA_DEVICE_ORDER=PCI_BUS_ID exec "$PY" -u infer.py "$@" ;;
  *) sed -n 2,6p "$0"; exit 2 ;;
esac
