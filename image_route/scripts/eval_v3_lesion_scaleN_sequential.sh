#!/usr/bin/env bash
# Sequentially eval all four training-sample-scaling points of the v3 lesion
# ablation on the FULL CT-RATE validation set.
#
# Each eval runs on a single GPU (auto-picked). The driver waits for each
# to finish before launching the next so we don't trigger OOM on the shared
# box when multiple inference jobs pile up.
#
# Usage (detached):
#   nohup image_route/scripts/eval_v3_lesion_scaleN_sequential.sh \
#       > runs/eval_v3_lesion_scaleN_sequential.master.log 2>&1 &
#   tail -f runs/eval_v3_lesion_scaleN_sequential.master.log
#
# Env overrides:
#   GPU=3            force one GPU for all four evals
#   NO_WAIT=1        pass through to each eval (skip training-wait loop)

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

export NO_WAIT="${NO_WAIT:-1}"   # training is done; don't wait

for N in 736 2884 6000 12000; do
    echo ""
    echo "============================================================"
    echo "[seq-eval] starting N=$N at $(date -Iseconds)"
    echo "============================================================"
    bash image_route/scripts/eval_v3_lesion_scaleN_fullval.sh "$N"
    echo "[seq-eval] N=$N done at $(date -Iseconds)"
done

echo ""
echo "============================================================"
echo "[seq-eval] all four scaling points evaluated."
echo "============================================================"
echo ""
echo "Next step: run the CI pipeline to add these 4 arms to the scaling table."
echo "  (ci_arms.py has to be edited to register the four scaleN arms;"
echo "   then run: scripts/ci_normalize.py, ci_rescore.py, ci_lexical.py,"
echo "   ci_bootstrap.py, ci_summary.py)"
