"""Bootstrap confidence interval utilities."""

import numpy as np
import pandas as pd
from typing import Callable


def bootstrap_ci(
    metric_fn: Callable,
    predictions: list[str],
    references: list[str],
    n_samples: int = 500,
    confidence_level: float = 0.95,
    seed: int = 42,
    **metric_kwargs,
) -> dict:
    """Compute bootstrap confidence intervals for a metric function.

    Args:
        metric_fn: Function(predictions, references, **kwargs) -> dict[str, float]
        predictions: List of generated report strings.
        references: List of reference report strings.
        n_samples: Number of bootstrap samples.
        confidence_level: Confidence level for the interval (e.g. 0.95).
        seed: Random seed for reproducibility.
        **metric_kwargs: Additional keyword arguments passed to metric_fn.

    Returns:
        Dict mapping metric_name -> {"mean": float, "lower": float, "upper": float, "std": float}
    """
    rng = np.random.RandomState(seed)
    n = len(predictions)
    assert n == len(references), "predictions and references must have the same length"

    all_scores: dict[str, list[float]] = {}

    for _ in range(n_samples):
        indices = rng.choice(n, size=n, replace=True)
        pred_sample = [predictions[i] for i in indices]
        ref_sample = [references[i] for i in indices]

        scores = metric_fn(pred_sample, ref_sample, **metric_kwargs)
        for key, value in scores.items():
            all_scores.setdefault(key, []).append(value)

    alpha = 1 - confidence_level
    results = {}
    for key, values in all_scores.items():
        sorted_vals = np.sort(values)
        lower_idx = int(alpha / 2 * len(sorted_vals))
        upper_idx = int((1 - alpha / 2) * len(sorted_vals))
        results[key] = {
            "mean": float(np.mean(values)),
            "lower": float(sorted_vals[lower_idx]),
            "upper": float(sorted_vals[upper_idx]),
            "std": float(np.std(values)),
        }

    return results


def bootstrap_ci_from_scores(
    scores: np.ndarray,
    n_samples: int = 500,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict:
    """Bootstrap CI from pre-computed per-sample scores.

    Args:
        scores: Array of shape (n_samples_data,) with per-sample metric values.
        n_samples: Number of bootstrap resamples.
        confidence_level: Confidence level.
        seed: Random seed.

    Returns:
        {"mean": float, "lower": float, "upper": float, "std": float}
    """
    rng = np.random.RandomState(seed)
    n = len(scores)
    boot_means = []

    for _ in range(n_samples):
        indices = rng.choice(n, size=n, replace=True)
        boot_means.append(float(np.mean(scores[indices])))

    sorted_means = np.sort(boot_means)
    alpha = 1 - confidence_level
    lower_idx = int(alpha / 2 * len(sorted_means))
    upper_idx = int((1 - alpha / 2) * len(sorted_means))

    return {
        "mean": float(np.mean(boot_means)),
        "lower": float(sorted_means[lower_idx]),
        "upper": float(sorted_means[upper_idx]),
        "std": float(np.std(boot_means)),
    }
