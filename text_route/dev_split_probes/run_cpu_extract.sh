#!/usr/bin/env bash
# CPU extraction of the dev embeddings in the sandbox (4 shards per variant); the GPU launcher skips variants that exist.
set -uo pipefail
cd "$(dirname "$0")"; V=$1; L=/workspace/.venvs/lexpert/bin/python
export MPLCONFIGDIR=$PWD/tmp/mpl TMPDIR=$PWD/tmp HF_HOME=/workspace/data/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DEVPROBE_LOADER_WORKERS=0 OMP_NUM_THREADS=${OMP:-48}
for k in 0 1 2 3; do
  [ -s emb/shards/dev_${V}_s$k.pt ] || $L extract_dev.py --variant $V --ids emb/shards/dev_s$k.csv --out emb/shards/dev_${V}_s$k.pt > logs/cpu_extract_${V}_s$k.log 2>&1 &
done
wait; echo "variant $V shards done"; ls -la emb/shards/dev_${V}_s*.pt
