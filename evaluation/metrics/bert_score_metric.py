"""BERTScore evaluation metric for report generation."""

import numpy as np
from bert_score import score as bert_score_fn


def compute_bertscore(
    predictions: list[str],
    references: list[str],
    model_type: str = "microsoft/BiomedVLP-CXR-BERT-specialized",
    batch_size: int = 32,
    device: str = "cuda",
) -> dict[str, float]:
    """Compute BERTScore using a medical-domain BERT model.

    Args:
        predictions: Generated report texts.
        references: Reference report texts.
        model_type: HuggingFace model for BERTScore embeddings.
            Default uses CXR-BERT for medical domain relevance.
        batch_size: Batch size for encoding.
        device: Device string.

    Returns:
        Dict with bertscore_precision, bertscore_recall, bertscore_f1.
    """
    try:
        P, R, F1 = bert_score_fn(
            predictions,
            references,
            model_type=model_type,
            batch_size=batch_size,
            device=device,
            verbose=False,
        )
    except (OSError, Exception) as e:
        if model_type != "distilbert-base-uncased":
            print(f"BERTScore: {model_type} unavailable ({e}), falling back to distilbert-base-uncased")
            P, R, F1 = bert_score_fn(
                predictions,
                references,
                model_type="distilbert-base-uncased",
                batch_size=batch_size,
                device=device,
                verbose=False,
            )
        else:
            raise

    return {
        "bertscore_precision": float(P.mean()),
        "bertscore_recall": float(R.mean()),
        "bertscore_f1": float(F1.mean()),
    }
