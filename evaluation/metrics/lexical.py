"""Lexical evaluation metrics: ROUGE-L, BLEU-1/4, METEOR."""

import numpy as np
import nltk
from rouge_score import rouge_scorer


def _ensure_nltk_data():
    """Download required NLTK data if not present."""
    for resource in ["punkt", "punkt_tab", "wordnet", "omw-1.4"]:
        try:
            nltk.data.find(f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


def compute_rouge_l(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Compute ROUGE-L F1 score."""
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = [scorer.score(ref, pred)["rougeL"].fmeasure for pred, ref in zip(predictions, references)]
    return {"rouge_l": float(np.mean(scores))}


def compute_bleu(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Compute BLEU-1 and BLEU-4 scores."""
    _ensure_nltk_data()
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

    smoother = SmoothingFunction().method1
    bleu1_scores = []
    bleu4_scores = []

    for pred, ref in zip(predictions, references):
        ref_tokens = nltk.word_tokenize(ref.lower())
        pred_tokens = nltk.word_tokenize(pred.lower())

        if len(pred_tokens) == 0:
            bleu1_scores.append(0.0)
            bleu4_scores.append(0.0)
            continue

        b1 = sentence_bleu([ref_tokens], pred_tokens, weights=(1, 0, 0, 0), smoothing_function=smoother)
        b4 = sentence_bleu([ref_tokens], pred_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoother)
        bleu1_scores.append(b1)
        bleu4_scores.append(b4)

    return {
        "bleu_1": float(np.mean(bleu1_scores)),
        "bleu_4": float(np.mean(bleu4_scores)),
    }


def compute_meteor(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Compute METEOR score."""
    _ensure_nltk_data()
    from nltk.translate.meteor_score import meteor_score as nltk_meteor

    scores = []
    for pred, ref in zip(predictions, references):
        ref_tokens = nltk.word_tokenize(ref.lower())
        pred_tokens = nltk.word_tokenize(pred.lower())
        if len(pred_tokens) == 0:
            scores.append(0.0)
            continue
        scores.append(nltk_meteor([ref_tokens], pred_tokens))

    return {"meteor": float(np.mean(scores))}


def compute_lexical_metrics(predictions: list[str], references: list[str]) -> dict[str, float]:
    """Compute all lexical metrics (ROUGE-L, BLEU-1, BLEU-4, METEOR).

    Args:
        predictions: List of generated report strings.
        references: List of reference report strings.

    Returns:
        Dict with keys: rouge_l, bleu_1, bleu_4, meteor
    """
    results = {}
    results.update(compute_rouge_l(predictions, references))
    results.update(compute_bleu(predictions, references))
    results.update(compute_meteor(predictions, references))
    return results
