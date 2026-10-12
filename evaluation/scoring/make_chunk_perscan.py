"""Write chunk-union per-scan RadBERT predictions for the affected symbolic arms.

Reuses the existing per_scan/<arm>_radbert.json for volume_names + y_true (exact
order the bootstrap expects) and only replaces y_pred with the chunk-union
labels (RadBERT over <=500-tok sentence windows, OR'd). Output -> per_scan_chunk/
so the canonical truncate per_scan is never touched; a wrapper copies these over
the canonical path only for the duration of a bootstrap run, then restores.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path

os.environ.setdefault("HF_HOME", "/workspace/data/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/workspace/code")
from vlm_rrg.eval.radbert_ct import load_classifier, multi_label_f1  # noqa: E402
from rescore_chunked import predict_chunk, WEIGHTS  # noqa: E402

PERSCAN = HERE.parent / "per_scan"
NORM = HERE.parent / "normalized"
OUT = HERE.parent / "per_scan_chunk"
OUT.mkdir(exist_ok=True)
ARMS = ["sym_prompt_2b", "sym_lora2b_fullsft", "sym_lora2b_scoped"]


def main():
    model, tok = load_classifier(WEIGHTS, device="cpu")
    for arm in ARMS:
        doc = json.loads((PERSCAN / f"{arm}_radbert.json").read_text())
        ps = doc["per_scan"]
        vnames = ps["volume_names"]
        y_true = np.array(ps["y_true"], np.int32)

        text_by_vol = {}
        for line in (NORM / f"{arm}.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                text_by_vol[r.get("volume_name")] = str(r.get("prediction") or r.get("report") or "")
        missing = [v for v in vnames if v not in text_by_vol]
        if missing:
            print(f"[{arm}] WARNING {len(missing)} volume_names absent from normalized jsonl (using empty text)")
        texts = [text_by_vol.get(v, "") for v in vnames]

        y_pred = predict_chunk(texts, model, tok)          # (N,18) chunk-union
        doc["per_scan"]["y_pred"] = y_pred.tolist()
        m = multi_label_f1(y_pred, y_true)                 # refresh top-level point for sanity
        doc["macro_f1"] = m["macro_f1"]; doc["micro_f1"] = m["micro_f1"]
        doc["micro_precision"] = m["micro_precision"]; doc["micro_recall"] = m["micro_recall"]
        doc["per_class"] = m["per_class"]
        (OUT / f"{arm}_radbert.json").write_text(json.dumps(doc))
        print(f"[{arm}] chunk-union macro_f1 {100*m['macro_f1']:.2f}  micro_f1 {100*m['micro_f1']:.2f}  "
              f"micro_R {100*m['micro_recall']:.2f}  -> {OUT / (arm + '_radbert.json')}")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
