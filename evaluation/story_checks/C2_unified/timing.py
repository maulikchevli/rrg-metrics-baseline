"""C2 timings: wall-clock to score ONE system (1,564 CT-RATE reports, MedARC lesion v3) with each metric, single
process, this machine's CPU (no GPU). Includes the B=1000 study bootstrap; excludes the K-derangement nulls.

    HF_HOME=/workspace/data/hf_cache HF_HUB_OFFLINE=1 PYTHONPATH=<repo> .venv/bin/python timing.py
"""
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "B1_linked_sizes", HERE.parent / "A2_label_floors"):
    sys.path.insert(0, str(p))
import common as C  # noqa: E402
from loc_extract import extract  # noqa: E402
from score_loc import bootstrap as loc_bootstrap, study_counts  # noqa: E402
from run_a2 import boot, score  # noqa: E402
from run_b1 import boot_weights, by_class, study_vec, summarize  # noqa: E402
from size_extract import extract_sizes  # noqa: E402

KEY = "medarc_lesion_v3"
WEIGHTS = "/workspace/checkpoints/RadBertClassifier.pth"


def main():
    ref, sy = C.reports("ctrate")
    keys = sorted(ref)
    pred = [sy[KEY].get(s, "") for s in keys]
    refs = [ref[s] for s in keys]
    out = {}
    t = time.time()
    g, p = [extract(x) for x in refs], [extract(x) for x in pred]
    rows = [study_counts(a, b) for a, b in zip(g, p)]
    loc_bootstrap(rows, 1000, C.SEED)
    out["location (extract ref+report, score, bootstrap)"] = time.time() - t
    t = time.time()
    gs, ps = [by_class(extract_sizes(x)) for x in refs], [by_class(extract_sizes(x)) for x in pred]
    obs = np.stack([study_vec(b, a) for a, b in zip(gs, ps)])
    summarize(obs, W=boot_weights(len(keys)))
    out["linked sizes (extract ref+report, match, bootstrap)"] = time.time() - t
    import torch
    torch.set_num_threads(64)
    from vlm_rrg.eval.radbert_ct import load_classifier, predict_labels
    t = time.time()
    model, tok = load_classifier(WEIGHTS, device="cpu")
    out["RadBERT model load"] = time.time() - t
    t = time.time()
    yp = predict_labels(pred, model, tok, device="cpu", batch_size=32)
    t_inf = time.time() - t
    _, st, _, yt = C.labels("ctrate", KEY)
    gt = dict(zip(st, yt))
    yt = np.stack([gt[s] for s in keys])
    t = time.time()
    score(yp, yt); boot(yp, yt, C.boot_idx(len(keys)))
    t_f1 = time.time() - t
    out["label F1 (RadBERT-18 CPU inference on the reports, F1, bootstrap)"] = t_inf + t_f1
    out["CRG (from the same labels: inference + CRG + bootstrap)"] = t_inf + t_f1
    out["  of which RadBERT inference"] = t_inf
    cpu = subprocess.run(["sh", "-c", "lscpu | grep -m1 'Model name' | cut -d: -f2"], capture_output=True, text=True).stdout.strip()
    res = {"system": KEY, "n_reports": len(keys), "seconds": out,
           "hardware": f"{cpu}, {subprocess.run(['nproc'], capture_output=True, text=True).stdout.strip()} logical CPUs, "
                       f"RadBERT with 64 torch threads; Python {platform.python_version()}; no GPU",
           "from_logs": {
               "CT-FineBench": "Qwen3-30B-A3B judge (vLLM) on 4x H100: 7 systems x 1,564 reports from an empty cache in "
                               "7.3 min (runs/external_baselines/ci/ctfb/run.log 16:32:48 -> 16:40:06), i.e. ~63 s per "
                               "system (~4.2 GPU-min), plus ~1.8 min judge start-up",
               "GREEN": "GREEN-RadLlama2-7b, 0.94 s per report (we report_generation/text_route/report_writer/"
                        "logs/q36_score/green.log, informed+think, 1,564 reports) -> ~24.5 min per system on one GPU"}}
    (HERE / "timings.json").write_text(json.dumps(res, indent=1))
    for k, v in out.items():
        print(f"  {k:70s} {v:7.1f} s")
    print(res["hardware"])


if __name__ == "__main__":
    main()
