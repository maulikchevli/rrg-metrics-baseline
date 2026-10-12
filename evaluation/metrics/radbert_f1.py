"""RadBERT-based clinical F1 evaluation.

Uses the RadBERT text classifier (trained on CT-RATE) to predict 18 pathology
labels from report text. Computes Macro/Micro F1 between predictions on
generated reports vs. reference reports (or ground-truth labels).
"""

import sys
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from transformers import AutoConfig, AutoTokenizer, AutoModel
from sklearn.metrics import f1_score, classification_report

# CT-RATE 18 pathology labels in the order used by the classifier
CT_RATE_LABELS = [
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


class RadBertClassifier(nn.Module):
    """RadBERT-RoBERTa classifier for 18 CT-RATE pathology labels."""

    def __init__(self, n_classes: int = 18):
        super().__init__()
        self.config = AutoConfig.from_pretrained("zzxslp/RadBERT-RoBERTa-4m")
        self.model = AutoModel.from_pretrained(
            "zzxslp/RadBERT-RoBERTa-4m", config=self.config
        )
        self.classifier = nn.Linear(self.model.config.hidden_size, n_classes)

    def forward(self, input_ids, attn_mask):
        output = self.model(input_ids=input_ids, attention_mask=attn_mask)
        return self.classifier(output.pooler_output)


def load_radbert_classifier(
    checkpoint_path: str | Path,
    device: str = "cuda",
) -> tuple[RadBertClassifier, AutoTokenizer]:
    """Load the pretrained RadBERT classifier and tokenizer.

    Args:
        checkpoint_path: Path to RadBertClassifier.pth checkpoint.
        device: Device to load model on.

    Returns:
        (model, tokenizer) tuple.
    """
    model = RadBertClassifier(n_classes=18)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(
        "zzxslp/RadBERT-RoBERTa-4m", do_lower_case=True
    )
    return model, tokenizer


@torch.no_grad()
def predict_labels(
    texts: list[str],
    model: RadBertClassifier,
    tokenizer: AutoTokenizer,
    device: str = "cuda",
    batch_size: int = 32,
    threshold: float = 0.5,
) -> np.ndarray:
    """Predict binary pathology labels from report texts.

    Args:
        texts: List of report strings.
        model: Loaded RadBertClassifier.
        tokenizer: RadBERT tokenizer.
        device: Device string.
        batch_size: Inference batch size.
        threshold: Sigmoid threshold for binary prediction.

    Returns:
        Binary array of shape (n_reports, 18).
    """
    all_probs = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        encoded = tokenizer(
            batch_texts,
            return_tensors="pt",
            max_length=512,
            padding="max_length",
            truncation=True,
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)

        logits = model(input_ids, attention_mask)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)

    all_probs = np.concatenate(all_probs, axis=0)
    return (all_probs >= threshold).astype(int), all_probs


def compute_radbert_f1(
    predictions: list[str],
    references: list[str],
    model: RadBertClassifier | None = None,
    tokenizer: AutoTokenizer | None = None,
    checkpoint_path: str | Path | None = None,
    device: str = "cuda",
    ground_truth_labels: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute RadBERT-based clinical F1 metrics.

    Predicts pathology labels from both generated and reference reports using
    the RadBERT classifier, then computes F1 between them.

    Args:
        predictions: Generated report texts.
        references: Reference report texts.
        model: Pre-loaded RadBertClassifier (optional).
        tokenizer: Pre-loaded tokenizer (optional).
        checkpoint_path: Path to checkpoint (used if model/tokenizer not provided).
        device: Device string.
        ground_truth_labels: Optional ground-truth binary labels (n_samples, 18).
            If provided, also computes F1 against ground-truth.

    Returns:
        Dict with macro_f1, micro_f1, and per-pathology F1 scores.
    """
    if model is None or tokenizer is None:
        if checkpoint_path is None:
            raise ValueError("Provide either (model, tokenizer) or checkpoint_path")
        model, tokenizer = load_radbert_classifier(checkpoint_path, device)

    pred_labels, pred_probs = predict_labels(predictions, model, tokenizer, device)
    ref_labels, ref_probs = predict_labels(references, model, tokenizer, device)

    # F1 between generated report labels and reference report labels
    macro_f1 = f1_score(ref_labels, pred_labels, average="macro", zero_division=0)
    micro_f1 = f1_score(ref_labels, pred_labels, average="micro", zero_division=0)
    per_class_f1 = f1_score(ref_labels, pred_labels, average=None, zero_division=0)

    results = {
        "radbert_macro_f1": float(macro_f1),
        "radbert_micro_f1": float(micro_f1),
    }

    for label_name, f1_val in zip(CT_RATE_LABELS, per_class_f1):
        results[f"radbert_f1_{label_name}"] = float(f1_val)

    # If ground-truth labels are provided, also compute F1 against those
    if ground_truth_labels is not None:
        gt_macro = f1_score(
            ground_truth_labels, pred_labels, average="macro", zero_division=0
        )
        gt_micro = f1_score(
            ground_truth_labels, pred_labels, average="micro", zero_division=0
        )
        results["radbert_macro_f1_vs_gt"] = float(gt_macro)
        results["radbert_micro_f1_vs_gt"] = float(gt_micro)

        gt_per_class = f1_score(
            ground_truth_labels, pred_labels, average=None, zero_division=0
        )
        for label_name, f1_val in zip(CT_RATE_LABELS, gt_per_class):
            results[f"radbert_f1_vs_gt_{label_name}"] = float(f1_val)

    return results
