#!/usr/bin/env python3
"""Frozen-encoder linear-probe evaluation for multi-label CT findings.

Self-contained metric + CV + bootstrap machinery for the ORACLE-CT findings
work stream.  The metric definitions, splitters and (paired) bootstrap are
reproduced **verbatim in behaviour** from the sibling ``probe_bench`` project
(``probe_bench/probe_bench/knn.py`` and ``probe_bench/probe_bench/eval.py``) so numbers here are
directly comparable to the frozen-encoder kNN benchmark and follow the project
metric policy: PR-AUC over ROC-AUC, pool out-of-fold predictions, paired
bootstrap for comparisons, always report prevalence next to PR-AUC.

The only substantive change vs. probe_bench's ``pool_predictions`` is the predictor:
a **per-class L2-logistic-regression linear probe** (StandardScaler + sklearn
``LogisticRegression``) instead of cosine-kNN — the standard frozen-encoder
classification protocol and the closest CPU-only analogue of ORACLE-CT's trained
head.  Pooled predictions are scattered back into *original sample order* so two
models evaluated with the same splits are directly pairable.

No GPU: operates on cached pooled embeddings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Optional

import numpy as np
import torch


# --------------------------------------------------------------------------- #
# metrics  (reproduced from probe_bench/probe_bench/knn.py::multilabel_metrics)
# --------------------------------------------------------------------------- #
def _average_precision_per_class(scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-class average precision (PR-AUC), NaN if a class has no positives.

    AP = sum_k (R_k - R_{k-1}) * P_k over samples sorted by descending score.
    """
    n_classes = scores.shape[1]
    out = torch.full((n_classes,), float("nan"))
    for c in range(n_classes):
        s = scores[:, c]
        y = target[:, c]
        n_pos = float(y.sum())
        if n_pos == 0:
            continue
        order = torch.argsort(s, descending=True)
        y_sorted = y[order].to(s.dtype)
        tp_cum = torch.cumsum(y_sorted, dim=0)
        ks = torch.arange(1, len(y) + 1, dtype=s.dtype)
        precision = tp_cum / ks
        recall = tp_cum / n_pos
        recall_prev = torch.cat([torch.zeros(1, dtype=recall.dtype), recall[:-1]])
        out[c] = float(((recall - recall_prev) * precision).sum())
    return out


def multilabel_metrics(probs: torch.Tensor, target: torch.Tensor,
                       threshold: float = 0.5) -> dict:
    """Threshold-based multilabel metrics + threshold-free per-class PR-AUC.

    PR-AUC is the primary metric under heavy imbalance; its random baseline is
    the class prevalence (reported alongside), not 0.5.
    """
    eps = 1e-8
    pred = (probs >= threshold).float()
    target = target.float()

    tp = (pred * target).sum(dim=0)
    fp = (pred * (1 - target)).sum(dim=0)
    fn = ((1 - pred) * target).sum(dim=0)

    f1_per = (2 * tp) / (2 * tp + fp + fn + eps)
    macro_f1 = float(torch.nan_to_num(f1_per).mean())
    micro_f1 = float((2 * tp.sum()) / (2 * tp.sum() + fp.sum() + fn.sum() + eps))
    subset_acc = float((pred == target).all(dim=1).float().mean())
    hamming_acc = float((pred == target).float().mean())

    pr_auc_per = _average_precision_per_class(probs, target)
    macro_pr_auc = float(torch.nanmean(pr_auc_per))
    prevalence_per = target.mean(dim=0)

    return {
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "macro_pr_auc": macro_pr_auc,
        "subset_accuracy": subset_acc,
        "hamming_accuracy": hamming_acc,
        "f1_per_class": f1_per.tolist(),
        "pr_auc_per_class": pr_auc_per.tolist(),
        "prevalence_per_class": prevalence_per.tolist(),
    }


# --------------------------------------------------------------------------- #
# splitters  (reproduced from probe_bench/probe_bench/eval.py)
# --------------------------------------------------------------------------- #
def kfold_splits(n: int, k: int, seed: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    if k < 2 or k > n:
        raise ValueError(f"k must be in [2, n]; got k={k}, n={n}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, k)
    for i in range(k):
        test = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        yield train, test


def group_kfold_splits(groups, k: int, seed: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Patient-grouped k-fold: all samples from a group land in the same fold.

    Round-robins shuffled unique groups into k balanced buckets.
    """
    groups = np.asarray(groups)
    n = len(groups)
    if n == 0:
        return
    uniq = np.array(sorted(set(groups.tolist())))
    if k < 2 or k > len(uniq):
        raise ValueError(f"k must be in [2, n_groups]; got k={k}, n_groups={len(uniq)}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    buckets: list[list] = [[] for _ in range(k)]
    for i, g in enumerate(perm):
        buckets[i % k].append(g)
    all_idx = np.arange(n)
    for i in range(k):
        test_groups = set(buckets[i])
        test_mask = np.fromiter((g in test_groups for g in groups), dtype=bool, count=n)
        yield all_idx[~test_mask], all_idx[test_mask]


# --------------------------------------------------------------------------- #
# linear-probe predictor
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class ProbeConfig:
    """Defaults MATCH probe_bench's authoritative leakage-free probe
    (`probe_bench/scripts/paper_save_pools.py`): raw L2-un-normalized embeddings (NO
    StandardScaler — standardizing a frozen embedding + uniform L2 over-shrinks
    its informative high-variance dims, which spuriously depresses Pillar-0),
    ``class_weight='balanced'``, C=1.0, lbfgs. With these defaults this probe
    reproduces probe_bench's `results/paper/pools/<model>_ctrate.npz`."""
    strategy: str = "group_kfold"     # "group_kfold" | "kfold"
    folds: int = 5
    seed: int = 42
    threshold: float = 0.5
    C: float = 1.0                    # inverse L2 strength
    max_iter: int = 2000
    standardize: bool = False
    class_weight: Optional[str] = "balanced"  # None | "balanced"
    n_boot: int = 1000


def _fit_predict_fold(X_tr, Y_tr, X_te, cfg: ProbeConfig) -> np.ndarray:
    """Per-class L2-logistic-regression probe. Returns probs [N_te, C].

    Classes with a single value in the training fold (e.g. no positives) are
    predicted as the constant training mean — an honest 0 for absent-positive
    rare classes, never a crash.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X_tr = np.asarray(X_tr, dtype=np.float64)
    X_te = np.asarray(X_te, dtype=np.float64)
    Y_tr = np.asarray(Y_tr)
    if cfg.standardize:
        sc = StandardScaler().fit(X_tr)
        X_tr = sc.transform(X_tr)
        X_te = sc.transform(X_te)
    n_te, n_c = X_te.shape[0], Y_tr.shape[1]
    out = np.zeros((n_te, n_c), dtype=np.float64)
    for c in range(n_c):
        yc = Y_tr[:, c]
        uniq = np.unique(yc)
        if len(uniq) < 2:
            out[:, c] = float(yc.mean())  # constant (0 when no positives)
            continue
        clf = LogisticRegression(C=cfg.C, max_iter=cfg.max_iter,
                                 class_weight=cfg.class_weight)
        clf.fit(X_tr, yc)
        pos_col = list(clf.classes_).index(1)
        out[:, c] = clf.predict_proba(X_te)[:, pos_col]
    return out


def _splits_for(cfg: ProbeConfig, n: int, groups=None):
    if cfg.strategy == "group_kfold":
        if groups is None:
            raise ValueError("group_kfold requires groups")
        return list(group_kfold_splits(groups, cfg.folds, cfg.seed))
    if cfg.strategy == "kfold":
        return list(kfold_splits(n, cfg.folds, cfg.seed))
    raise ValueError(f"unknown strategy {cfg.strategy!r}")


def pool_predictions(X: np.ndarray, Y: np.ndarray, cfg: ProbeConfig,
                     groups=None) -> torch.Tensor:
    """Out-of-fold linear-probe probabilities, scattered back into *original
    sample order* (so two models with identical splits are directly pairable).
    Returns probs [N, C] as a torch tensor."""
    n = X.shape[0]
    probs_pool = np.full((n, Y.shape[1]), np.nan, dtype=np.float64)
    for train_idx, test_idx in _splits_for(cfg, n, groups):
        p = _fit_predict_fold(X[train_idx], Y[train_idx], X[test_idx], cfg)
        probs_pool[test_idx] = p
    if np.isnan(probs_pool).any():
        raise RuntimeError("some samples never appeared in a test fold")
    return torch.from_numpy(probs_pool).float()


# --------------------------------------------------------------------------- #
# bootstrap  (reproduced from probe_bench/probe_bench/eval.py)
# --------------------------------------------------------------------------- #
def bootstrap_metrics(probs: torch.Tensor, targets: torch.Tensor,
                      threshold: float, n_boot: int, seed: int):
    n = probs.shape[0]
    rng = np.random.default_rng(seed)
    scalar_runs: dict[str, list[float]] = {}
    per_class_runs: dict[str, list[list[float]]] = {}
    for _ in range(n_boot):
        idx = torch.from_numpy(rng.integers(0, n, size=n))
        m = multilabel_metrics(probs[idx], targets[idx], threshold=threshold)
        for k, v in m.items():
            if isinstance(v, (int, float)):
                scalar_runs.setdefault(k, []).append(float(v))
            elif isinstance(v, list):
                per_class_runs.setdefault(k, []).append(v)
    scalar_ci = {k: (float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5)))
                 for k, a in ((k, np.asarray(v)) for k, v in scalar_runs.items())}
    per_class_ci = {}
    for k, v in per_class_runs.items():
        arr = np.asarray(v, dtype=np.float64)
        per_class_ci[k] = (np.nanpercentile(arr, 2.5, axis=0).tolist(),
                           np.nanpercentile(arr, 97.5, axis=0).tolist())
    return scalar_ci, per_class_ci


def compare_paired(probs_a: torch.Tensor, probs_b: torch.Tensor,
                   targets: torch.Tensor, label_columns: list[str],
                   threshold: float = 0.5, n_boot: int = 1000, seed: int = 42) -> dict:
    """Paired bootstrap A vs B on the SAME resampled indices.  Positive diff =>
    A > B; CI excluding 0 => significant at p<0.05."""
    assert probs_a.shape == probs_b.shape == targets.shape
    n = probs_a.shape[0]
    rng = np.random.default_rng(seed)
    scalar_diffs: dict[str, list[float]] = {}
    per_class_diffs: dict[str, list[list[float]]] = {}
    for _ in range(n_boot):
        idx = torch.from_numpy(rng.integers(0, n, size=n))
        t = targets[idx]
        ma = multilabel_metrics(probs_a[idx], t, threshold=threshold)
        mb = multilabel_metrics(probs_b[idx], t, threshold=threshold)
        for k in ma:
            va, vb = ma[k], mb[k]
            if isinstance(va, (int, float)):
                scalar_diffs.setdefault(k, []).append(float(va) - float(vb))
            elif isinstance(va, list):
                per_class_diffs.setdefault(k, []).append([a - b for a, b in zip(va, vb)])
    out: dict = {"scalar": {}, "per_class": {}}
    for k, diffs in scalar_diffs.items():
        arr = np.asarray(diffs, dtype=np.float64)
        lo, hi = float(np.nanpercentile(arr, 2.5)), float(np.nanpercentile(arr, 97.5))
        out["scalar"][k] = {"diff": float(np.nanmean(arr)), "ci95_low": lo,
                            "ci95_high": hi, "sig": "A" if lo > 0 else ("B" if hi < 0 else "ns")}
    for k, diffs in per_class_diffs.items():
        arr = np.asarray(diffs, dtype=np.float64)
        points = np.nanmean(arr, axis=0)
        lows = np.nanpercentile(arr, 2.5, axis=0)
        highs = np.nanpercentile(arr, 97.5, axis=0)
        out["per_class"][k] = {
            lbl: {"diff": float(points[i]), "ci95_low": float(lows[i]),
                  "ci95_high": float(highs[i]),
                  "sig": "A" if lows[i] > 0 else ("B" if highs[i] < 0 else "ns")}
            for i, lbl in enumerate(label_columns)
        }
    return out


__all__ = ["ProbeConfig", "multilabel_metrics", "pool_predictions",
           "bootstrap_metrics", "compare_paired", "group_kfold_splits",
           "kfold_splits"]
