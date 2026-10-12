"""Per-study RadBERT-18 labels for the image route's training-size rows (CT-RATE, 736-12,000 pairs), so that their
macro-F1 and rare/common-label recall get study-bootstrap CIs like every other row. Only these rows lack per-study
labels (their evaluation stored aggregate counts). Same classifier, weights, studies and ground truth as the lead
table; the recomputed macro-F1 is checked against the stored aggregate (printed, never fixed). CPU, ~2 min per row.

    HF_HOME=/workspace/data/hf_cache HF_HUB_OFFLINE=1 PYTHONPATH=<repo> <repo>/.venv/bin/python label_scale.py
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np

import config as K

C = K.C
sys.path.insert(0, str(C.OUT / "A2_label_floors"))
from run_a2 import score  # noqa: E402

WEIGHTS = "/workspace/checkpoints/RadBertClassifier.pth"
OUT = K.HERE / "data" / "scale_labels.json"


def main():
    import torch
    torch.set_num_threads(64)
    from vlm_rrg.eval.radbert_ct import load_classifier, predict_labels
    t0 = time.time()
    model, tok = load_classifier(WEIGHTS, device="cpu")
    names, studies, _, yt = C.labels("ctrate", "medarc_lesion_v3")
    _, sy = C.reports("ctrate")
    out = {"names": names, "studies": studies, "systems": {}, "check": {}}
    for key, n in K.scale_series()["image"]:
        if C.labels("ctrate", key) is not None:
            continue
        yp = np.asarray(predict_labels([sy[key].get(s, "") for s in studies], model, tok, device="cpu", batch_size=32),
                        dtype=np.int8)
        stored = json.loads(open(str(C.IMG_SCALE_METRICS).format(n)).read())["radbert_ct"]["macro_f1"]
        here = score(yp, yt)["macro_f1"]
        out["systems"][key] = yp.tolist()
        out["check"][key] = {"macro_f1_here": here, "macro_f1_stored": stored}
        print(f"{key}: macro-F1 {100 * here:.2f} (stored aggregate {100 * stored:.2f})  {time.time() - t0:.0f}s", flush=True)
        OUT.write_text(json.dumps(out))
    print("done")


if __name__ == "__main__":
    main()
