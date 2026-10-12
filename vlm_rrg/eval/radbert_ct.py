"""RadBERT-based clinical evaluation for CT-RATE report generation.

Wraps the RadBertClassifier from CT-CLIP (Hamamci et al. arXiv:2403.17834),
which extracts 18 abnormality labels from radiology report text using a
RadBERT-RoBERTa-4m backbone fine-tuned on CT-RATE.

Metric: Macro-F1 and Micro-F1 between predicted labels (from OUR generated
reports) and CT-RATE's ground-truth labels (from the same classifier applied
to the reference reports, shipped as valid_predicted_labels.csv).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer


# Exact 18 labels + order from CT-CLIP/text_classifier/infer.py.
# DO NOT reorder -- must match the checkpoint's linear head output ordering
# AND the columns in valid_predicted_labels.csv.
CT_RATE_LABELS: list[str] = [
    "Medical material",
    "Arterial wall calcification",
    "Cardiomegaly",
    "Pericardial effusion",
    "Coronary artery wall calcification",
    "Hiatal hernia",
    "Lymphadenopathy",
    "Emphysema",
    "Atelectasis",
    "Lung nodule",
    "Lung opacity",
    "Pulmonary fibrotic sequela",
    "Pleural effusion",
    "Mosaic attenuation pattern",
    "Peribronchial thickening",
    "Consolidation",
    "Bronchiectasis",
    "Interlobular septal thickening",
]

BACKBONE_ID = "zzxslp/RadBERT-RoBERTa-4m"


# --------------------------------------------------------------------------- #
# Model — must match CT-CLIP/text_classifier/classifier.py exactly, otherwise
# the saved .pth's state_dict keys won't line up on load.
# --------------------------------------------------------------------------- #

class RadBertClassifier(nn.Module):
    """RadBERT-RoBERTa-4m backbone + 18-way linear head. Multi-label logits."""

    def __init__(self, n_classes: int = len(CT_RATE_LABELS)) -> None:
        super().__init__()
        # AutoConfig, AutoModel exactly as in CT-CLIP source (not
        # AutoModelForSequenceClassification -- the checkpoint was saved with a
        # separate self.classifier Linear on top of the raw AutoModel output).
        self.config = AutoConfig.from_pretrained(BACKBONE_ID)
        self.model = AutoModel.from_pretrained(BACKBONE_ID, config=self.config)
        # The head reads pooler_output (RoBERTa's [CLS]-pooled representation).
        self.classifier = nn.Linear(self.model.config.hidden_size, n_classes)

    def forward(self, input_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # Return raw logits; caller applies sigmoid + threshold for multi-label.
        output = self.model(input_ids=input_ids, attention_mask=attn_mask)
        return self.classifier(output.pooler_output)


# --------------------------------------------------------------------------- #
# Load + tokenize + batched inference
# --------------------------------------------------------------------------- #

def load_classifier(
    weights_path: str | Path,
    device: torch.device | str = "cuda",
) -> tuple[RadBertClassifier, "AutoTokenizer"]:
    """Instantiate the model, load pretrained head+backbone weights, return (model, tokenizer)."""
    device = torch.device(device)
    model = RadBertClassifier(n_classes=len(CT_RATE_LABELS))
    # weights_only=True is safer (rejects arbitrary pickle globals). The CT-RATE
    # .pth only contains torch tensors + OrderedDict, so this succeeds.
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    # strict=False needed because the CT-RATE .pth was saved with older
    # transformers, which had `model.embeddings.position_ids` as a persistent
    # buffer. Modern transformers computes it dynamically; that key is simply
    # extra and safe to drop. We print any missing/unexpected keys so genuine
    # architecture drift would still be visible.
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    ignorable_unexpected = {"model.embeddings.position_ids"}
    real_missing = [k for k in missing if k not in ignorable_unexpected]
    real_unexpected = [k for k in unexpected if k not in ignorable_unexpected]
    if real_missing:
        print(f"[radbert-ct] WARNING missing keys (params will be RANDOM-INIT): {real_missing}")
    if real_unexpected:
        print(f"[radbert-ct] note: unexpected keys ignored: {real_unexpected}")
    model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(BACKBONE_ID, do_lower_case=True)
    return model, tokenizer


@torch.inference_mode()
def predict_labels(
    reports: list[str],
    model: RadBertClassifier,
    tokenizer,
    device: torch.device | str = "cuda",
    batch_size: int = 32,
    max_length: int = 512,
    threshold: float = 0.5,
) -> np.ndarray:
    """Run the classifier over a list of report strings and return a
    (N, 18) 0/1 label matrix using sigmoid(logits) > threshold.
    """
    device = torch.device(device)
    all_bin: list[np.ndarray] = []
    for i in range(0, len(reports), batch_size):
        batch = reports[i:i + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)
        logits = model(input_ids, attn_mask)          # (B, 18)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_bin.append((probs > threshold).astype(np.int32))
    return np.concatenate(all_bin, axis=0)


# --------------------------------------------------------------------------- #
# Ground-truth lookup (from CT-RATE's shipped valid_predicted_labels.csv)
# --------------------------------------------------------------------------- #

def load_gt_labels(csv_path: str | Path) -> dict[str, np.ndarray]:
    """Return {VolumeName: 18-d int array} from CT-RATE's predicted_labels CSV.
    Column order must match CT_RATE_LABELS (verified upstream)."""
    df = pd.read_csv(csv_path)
    missing = [c for c in CT_RATE_LABELS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing expected label columns: {missing}")
    label_mat = df[CT_RATE_LABELS].to_numpy(dtype=np.int32)      # (N, 18)
    return {v: row for v, row in zip(df["VolumeName"].tolist(), label_mat)}


# --------------------------------------------------------------------------- #
# Multi-label F1 (Macro + Micro)
# --------------------------------------------------------------------------- #

def multi_label_f1(
    y_pred: np.ndarray, y_true: np.ndarray,
) -> dict[str, float | dict]:
    """Compute per-class F1, plus Macro-F1 (average) and Micro-F1 (aggregate).

    y_pred, y_true: (N, C) 0/1 arrays with the SAME column order.
    """
    assert y_pred.shape == y_true.shape, f"{y_pred.shape} vs {y_true.shape}"
    N, C = y_pred.shape

    per_class = {}
    macro_f1_terms: list[float] = []
    tp_all = fp_all = fn_all = 0
    for j, label in enumerate(CT_RATE_LABELS[:C]):
        tp = int(((y_pred[:, j] == 1) & (y_true[:, j] == 1)).sum())
        fp = int(((y_pred[:, j] == 1) & (y_true[:, j] == 0)).sum())
        fn = int(((y_pred[:, j] == 0) & (y_true[:, j] == 1)).sum())
        prec = tp / max(tp + fp, 1)
        rec  = tp / max(tp + fn, 1)
        f1   = 2 * prec * rec / max(prec + rec, 1e-12)
        per_class[label] = {"tp": tp, "fp": fp, "fn": fn,
                            "precision": prec, "recall": rec, "f1": f1,
                            "support": int(y_true[:, j].sum())}
        macro_f1_terms.append(f1)
        tp_all += tp; fp_all += fp; fn_all += fn

    micro_prec = tp_all / max(tp_all + fp_all, 1)
    micro_rec  = tp_all / max(tp_all + fn_all, 1)
    micro_f1   = 2 * micro_prec * micro_rec / max(micro_prec + micro_rec, 1e-12)

    return {
        "n": N,
        "macro_f1": float(np.mean(macro_f1_terms)),
        "micro_f1": float(micro_f1),
        "micro_precision": float(micro_prec),
        "micro_recall": float(micro_rec),
        "per_class": per_class,
    }


# --------------------------------------------------------------------------- #
# Top-level: given predictions JSONL + weights + gt CSV, compute F1
# --------------------------------------------------------------------------- #

def score_predictions_jsonl(
    preds_jsonl: str | Path,
    weights_path: str | Path,
    gt_labels_csv: str | Path,
    device: torch.device | str = "cuda",
    batch_size: int = 32,
    threshold: float = 0.5,
    include_per_scan: bool = False,
) -> dict:
    """End-to-end: load preds, load classifier, run inference, look up GT
    labels, compute Macro/Micro F1. Skips samples whose VolumeName is missing
    from the GT CSV (should never happen for a real val set, but safe).

    If ``include_per_scan=True``, the returned dict also contains a
    ``per_scan`` subkey with aligned {volume_names, y_pred, y_true} arrays
    (lists of ints) so downstream code can bootstrap CIs.
    """
    import json
    rows = [json.loads(line) for line in Path(preds_jsonl).read_text().splitlines() if line.strip()]

    gt_by_name = load_gt_labels(gt_labels_csv)

    # Build aligned (report_text, gt_row) pairs, dropping any with missing GT.
    hyp_texts: list[str] = []
    gt_rows: list[np.ndarray] = []
    vnames: list[str] = []
    n_missing = 0
    for r in rows:
        vname = r.get("volume_name")
        pred_text = str(r.get("prediction", ""))
        if vname not in gt_by_name:
            n_missing += 1
            continue
        hyp_texts.append(pred_text)
        gt_rows.append(gt_by_name[vname])
        vnames.append(vname)
    if not hyp_texts:
        raise SystemExit("No predictions matched a GT VolumeName. Check CSV path.")
    gt_mat = np.stack(gt_rows, axis=0)   # (N, 18)

    print(f"[radbert-ct] scoring {len(hyp_texts)} reports "
          f"({n_missing} skipped due to missing GT)")

    model, tokenizer = load_classifier(weights_path, device=device)
    y_pred = predict_labels(
        hyp_texts, model, tokenizer,
        device=device, batch_size=batch_size, threshold=threshold,
    )
    metrics = multi_label_f1(y_pred, gt_mat)
    metrics["n_skipped_missing_gt"] = n_missing
    if include_per_scan:
        metrics["per_scan"] = {
            "volume_names": vnames,
            "y_pred": y_pred.astype(int).tolist(),   # (N, 18)
            "y_true": gt_mat.astype(int).tolist(),   # (N, 18)
            "labels": list(CT_RATE_LABELS),
        }
    return metrics
