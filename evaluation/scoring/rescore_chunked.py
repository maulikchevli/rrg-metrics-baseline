"""Quantify the impact of the RadBERT 512-token truncation on macro/micro-F1.

For each affected arm we score the SAME reports two ways against the SAME GT
(CT-RATE's shipped valid_predicted_labels.csv):

  * truncate : tokenizer(..., truncation=True, max_length=512)  -- current scorer,
               everything past ~510 content tokens is dropped.
  * chunk    : split the report into sentences, greedily pack into <=500-token
               windows, run RadBERT on each window, and OR the per-window label
               vectors (union). RoBERTa caps at 514 positions, so chunk+union is
               the ONLY way to see a >512-token report in full.

If macro-F1(chunk) ~= macro-F1(truncate), the reported numbers are robust to the
cap. If it moves, the arm's F1 was deflated by truncation and needs the fix.
CPU-only (~2-3 min/arm). Prints a side-by-side table + writes JSON.
"""
from __future__ import annotations
import json, os, re, sys, time
from pathlib import Path

os.environ.setdefault("HF_HOME", "/workspace/data/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch

BASE_DIR = "/workspace/code"
sys.path.insert(0, BASE_DIR)
from vlm_rrg.eval.radbert_ct import (  # noqa: E402
    load_classifier, CT_RATE_LABELS, load_gt_labels, multi_label_f1,
)

WEIGHTS = "/workspace/checkpoints/RadBertClassifier.pth"
GT_CSV = "/workspace/data/ct_rate/reports/valid_predicted_labels.csv"
NORM = Path("/workspace/code/runs/ci/normalized")

# arms ranked by %>512 from the length audit, plus controls (nvreason_ct ~0%).
ARMS = ["sym_prompt_2b", "nvreason_think", "sym_lora2b_scoped", "sym_lora2b_fullsft",
        "medarc_lesion_v3_hybrid", "radagent", "nvreason_ct", "medarc_lesion_v3"]
_env_arms = os.environ.get("RESCORE_ARMS", "").strip()
if _env_arms:
    ARMS = _env_arms.split(",")

WIN_TOK = 500          # content tokens per window (room for <s></s>)
THRESHOLD = 0.5
BATCH = 64


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.\n])\s+", text.strip())
    return [p for p in parts if p.strip()]


def pack_windows(sentences, tok):
    """Greedily pack sentences into <=WIN_TOK-token windows (by RoBERTa tokens)."""
    windows, cur, cur_n = [], [], 0
    for s in sentences:
        n = len(tok(s, add_special_tokens=False)["input_ids"])
        if n > WIN_TOK:  # a single mega-"sentence" (degenerate repetition): hard-cap it
            if cur:
                windows.append(" ".join(cur)); cur, cur_n = [], 0
            windows.append(s)
            continue
        if cur_n + n > WIN_TOK and cur:
            windows.append(" ".join(cur)); cur, cur_n = [s], n
        else:
            cur.append(s); cur_n += n
    if cur:
        windows.append(" ".join(cur))
    return windows or [""]


@torch.inference_mode()
def predict_truncate(texts, model, tok):
    out = []
    for i in range(0, len(texts), 32):
        b = texts[i:i + 32]
        enc = tok(b, return_tensors="pt", padding="max_length", truncation=True, max_length=512)
        logits = model(enc["input_ids"], enc["attention_mask"])
        out.append((torch.sigmoid(logits).numpy() > THRESHOLD).astype(np.int32))
    return np.concatenate(out, 0)


@torch.inference_mode()
def predict_chunk(texts, model, tok):
    # Flatten all windows, remember which report each belongs to, batch-forward, OR per report.
    flat, owner = [], []
    for ridx, t in enumerate(texts):
        for w in pack_windows(split_sentences(t), tok):
            flat.append(w); owner.append(ridx)
    preds = np.zeros((len(flat), len(CT_RATE_LABELS)), np.int32)
    for i in range(0, len(flat), BATCH):
        b = flat[i:i + BATCH]
        enc = tok(b, return_tensors="pt", padding=True, truncation=True, max_length=512)
        logits = model(enc["input_ids"], enc["attention_mask"])
        preds[i:i + len(b)] = (torch.sigmoid(logits).numpy() > THRESHOLD).astype(np.int32)
    out = np.zeros((len(texts), len(CT_RATE_LABELS)), np.int32)
    for p, r in zip(preds, owner):
        out[r] |= p          # union across windows
    return out


def main():
    torch.set_num_threads(min(32, torch.get_num_threads()))
    print(f"[load] RadBERT ({WEIGHTS}) on CPU")
    model, tok = load_classifier(WEIGHTS, device="cpu")
    gt = load_gt_labels(GT_CSV)

    results = []
    print(f"\n{'arm':<28}{'n':>6}{'macF1_tr':>10}{'macF1_ch':>10}{'Δmac':>8}"
          f"{'micF1_tr':>10}{'micF1_ch':>10}{'Δmic':>8}{'micR_tr':>9}{'micR_ch':>9}")
    print("-" * 108)
    for arm in ARMS:
        path = NORM / f"{arm}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
        texts, gts = [], []
        for r in rows:
            v = r.get("volume_name")
            if v in gt:
                texts.append(str(r.get("prediction") or r.get("report") or ""))
                gts.append(gt[v])
        gtm = np.stack(gts, 0)
        t0 = time.time()
        m_tr = multi_label_f1(predict_truncate(texts, model, tok), gtm)
        m_ch = multi_label_f1(predict_chunk(texts, model, tok), gtm)
        dt = time.time() - t0
        row = {"arm": arm, "n": len(texts),
               "mac_tr": m_tr["macro_f1"], "mac_ch": m_ch["macro_f1"],
               "mic_tr": m_tr["micro_f1"], "mic_ch": m_ch["micro_f1"],
               "micR_tr": m_tr["micro_recall"], "micR_ch": m_ch["micro_recall"],
               "micP_tr": m_tr["micro_precision"], "micP_ch": m_ch["micro_precision"],
               "sec": dt}
        results.append(row)
        print(f"{arm:<28}{row['n']:>6}{100*row['mac_tr']:>10.1f}{100*row['mac_ch']:>10.1f}"
              f"{100*(row['mac_ch']-row['mac_tr']):>+8.1f}{100*row['mic_tr']:>10.1f}"
              f"{100*row['mic_ch']:>10.1f}{100*(row['mic_ch']-row['mic_tr']):>+8.1f}"
              f"{100*row['micR_tr']:>9.1f}{100*row['micR_ch']:>9.1f}")
        sys.stdout.flush()

    out = NORM.parent / "rescore_chunked_results.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\n[done] wrote {out}")


if __name__ == "__main__":
    main()
