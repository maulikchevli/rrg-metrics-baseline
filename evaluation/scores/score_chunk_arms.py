"""Chunk-union RadBERT-18 labels for scored CSV arms -- the deck's labeling of the symbolic prompt / LoRA arms (RadBERT
over <=500-token sentence windows, labels OR'd, so long reports escape the 512-token truncation) -- next to their
canonical (truncated) outputs, which stay untouched:
  <ci_dir>/per_scan_chunk/<arm>_radbert.json, <ci_dir>/bootstrap/classification_ci_chunk.json
Same procedure as evaluation/scoring/make_chunk_perscan.py + bootstrap_chunk_arms.sh (ci_bootstrap, B=1000,
seed 20261007), on CPU.

    python score_chunk_arms.py <ci_dir> [<ci_dir> ...]      # ci_dir = runs/symbolic_ofix/ci/<arm> (score_csv_arms.py)
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", "/workspace/data/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np  # noqa: E402

SRC_SCRIPTS = Path("/workspace/code/evaluation/scoring")
sys.path[:0] = [str(SRC_SCRIPTS), str(Path(__file__).resolve().parents[2])]
from vlm_rrg.eval.radbert_ct import load_classifier, multi_label_f1  # noqa: E402
from rescore_chunked import predict_chunk, WEIGHTS  # noqa: E402
import ci_bootstrap  # noqa: E402

model, tok = load_classifier(WEIGHTS, device="cpu")
for d in map(Path, sys.argv[1:]):
    arm = d.name
    doc = json.loads((d / "per_scan" / f"{arm}_radbert.json").read_text())
    vnames = doc["per_scan"]["volume_names"]
    text = {}
    for ln in (d / "normalized" / f"{arm}.jsonl").read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            text[r.get("volume_name")] = str(r.get("prediction") or r.get("report") or "")
    y_pred = predict_chunk([text.get(v, "") for v in vnames], model, tok)
    doc["per_scan"]["y_pred"] = y_pred.tolist()
    m = multi_label_f1(y_pred, np.array(doc["per_scan"]["y_true"], np.int32))
    doc.update({k: m[k] for k in ("macro_f1", "micro_f1", "micro_precision", "micro_recall", "per_class")})
    out = d / "per_scan_chunk"
    out.mkdir(exist_ok=True)
    (out / f"{arm}_radbert.json").write_text(json.dumps(doc))
    ci_bootstrap.PERSCAN_DIR = out
    cls = ci_bootstrap._bootstrap_classification(arm, 1000, 20261007)
    (d / "bootstrap" / "classification_ci_chunk.json").write_text(
        json.dumps({arm: {"display": arm, "group": "symbolic_ofix", **cls}}, indent=2))
    print(f"[{arm}] chunk-union macro-F1 {100 * cls['macro_f1']['point']:.2f}  "
          f"micro-F1 {100 * cls['micro_f1']['point']:.2f}", flush=True)
