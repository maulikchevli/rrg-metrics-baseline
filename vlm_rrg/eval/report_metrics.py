"""Metric harness for generated radiology reports.

Cheap NLG metrics (BLEU-4, ROUGE-L) are computed inline; the two clinical
metrics (F1-RadGraph, RadCliQ) are stubbed with import-guarded loaders so this
module remains usable in environments where those heavy dependencies are not
installed.

Input: JSONL where each row has ``prediction`` (generated string) and
``findings_ref`` / ``impressions_ref`` (reference strings). The "reference"
we score against is ``findings_ref + '\\n\\nImpression: ' + impressions_ref`` --
same shape as the training target template.

Usage:
    python -m vlm_rrg.eval.report_metrics runs/preds_val.jsonl
    python -m vlm_rrg.eval.report_metrics runs/preds_val.jsonl --clinical
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


# --------------------------------------------------------------------------- #
# Cheap NLG metrics (no heavy deps)
# --------------------------------------------------------------------------- #

def _tokenize(s: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+", s.lower())


def bleu_4(hyp: str, ref: str) -> float:
    """Sentence-level BLEU-4 with no smoothing; simple and dependency-free."""
    hyp_tok = _tokenize(hyp)
    ref_tok = _tokenize(ref)
    if not hyp_tok:
        return 0.0
    weights = 1.0 / 4.0
    log_prec_sum = 0.0
    for n in range(1, 5):
        hyp_ng = Counter(tuple(hyp_tok[i:i+n]) for i in range(len(hyp_tok) - n + 1))
        ref_ng = Counter(tuple(ref_tok[i:i+n]) for i in range(len(ref_tok) - n + 1))
        overlap = sum(min(c, ref_ng[g]) for g, c in hyp_ng.items())
        total = max(sum(hyp_ng.values()), 1)
        p = max(overlap, 1e-9) / total
        log_prec_sum += weights * (p and __import__("math").log(p) or -1e9)
    # brevity penalty
    import math
    bp = 1.0 if len(hyp_tok) > len(ref_tok) else math.exp(1 - len(ref_tok) / max(len(hyp_tok), 1))
    return bp * math.exp(log_prec_sum)


def rouge_l(hyp: str, ref: str) -> float:
    """ROUGE-L F1 via LCS on token sequences."""
    hyp_tok = _tokenize(hyp)
    ref_tok = _tokenize(ref)
    if not hyp_tok or not ref_tok:
        return 0.0
    # LCS length via DP; O(n*m).
    m, n = len(hyp_tok), len(ref_tok)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m):
        for j in range(n):
            if hyp_tok[i] == ref_tok[j]:
                dp[i+1][j+1] = dp[i][j] + 1
            else:
                dp[i+1][j+1] = max(dp[i+1][j], dp[i][j+1])
    lcs = dp[m][n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return 2 * prec * rec / (prec + rec)


# --------------------------------------------------------------------------- #
# Clinical metrics (heavy deps; guarded)
# --------------------------------------------------------------------------- #

_RADGRAPH_SCORER = None


def _apply_transformers_5x_compat_shims():
    """radgraph's vendored allennlp targets transformers < 4.50. In transformers
    5.x, several tokenizer methods were removed from PreTrainedTokenizerBase.
    We reintroduce them here as thin wrappers around the modern API so radgraph's
    internal calls keep working.
    """
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase

    # encode_plus(text, text_pair=None, add_special_tokens=True, ...) -> BatchEncoding
    # Replaced by __call__ in modern transformers. Same return type + args.
    if not hasattr(PreTrainedTokenizerBase, "encode_plus"):
        def _encode_plus_compat(self, *args, **kwargs):
            return self(*args, **kwargs)
        PreTrainedTokenizerBase.encode_plus = _encode_plus_compat

    # build_inputs_with_special_tokens(token_ids_0, token_ids_1=None) -> List[int]
    # Adds [CLS] and [SEP] around token ids. Standard BERT behavior.
    if not hasattr(PreTrainedTokenizerBase, "build_inputs_with_special_tokens"):
        def _build_inputs_with_special_tokens_compat(
            self, token_ids_0, token_ids_1=None,
        ):
            cls = [self.cls_token_id] if self.cls_token_id is not None else []
            sep = [self.sep_token_id] if self.sep_token_id is not None else []
            if token_ids_1 is None:
                return cls + list(token_ids_0) + sep
            return cls + list(token_ids_0) + sep + list(token_ids_1) + sep
        PreTrainedTokenizerBase.build_inputs_with_special_tokens = (
            _build_inputs_with_special_tokens_compat
        )

    # get_special_tokens_mask(token_ids_0, token_ids_1=None, already_has_special_tokens=False)
    # -> List[int] where 1 = special, 0 = regular. Standard behavior.
    if not hasattr(PreTrainedTokenizerBase, "get_special_tokens_mask"):
        def _get_special_tokens_mask_compat(
            self, token_ids_0, token_ids_1=None, already_has_special_tokens=False,
        ):
            if already_has_special_tokens:
                special_ids = set(self.all_special_ids)
                if token_ids_1 is None:
                    return [1 if t in special_ids else 0 for t in token_ids_0]
                return ([1 if t in special_ids else 0 for t in token_ids_0]
                        + [1 if t in special_ids else 0 for t in token_ids_1])
            if token_ids_1 is None:
                return [1] + [0] * len(token_ids_0) + [1]
            return ([1] + [0] * len(token_ids_0) + [1]
                    + [0] * len(token_ids_1) + [1])
        PreTrainedTokenizerBase.get_special_tokens_mask = _get_special_tokens_mask_compat

    # create_token_type_ids_from_sequences(token_ids_0, token_ids_1=None)
    # -> List[int] of 0s/1s for segment ids.
    if not hasattr(PreTrainedTokenizerBase, "create_token_type_ids_from_sequences"):
        def _create_token_type_ids_from_sequences_compat(
            self, token_ids_0, token_ids_1=None,
        ):
            cls_len = 1 if self.cls_token_id is not None else 0
            sep_len = 1 if self.sep_token_id is not None else 0
            if token_ids_1 is None:
                return [0] * (cls_len + len(token_ids_0) + sep_len)
            return ([0] * (cls_len + len(token_ids_0) + sep_len)
                    + [1] * (len(token_ids_1) + sep_len))
        PreTrainedTokenizerBase.create_token_type_ids_from_sequences = (
            _create_token_type_ids_from_sequences_compat
        )


def _get_radgraph_scorer():
    """Lazy-init a single F1RadGraph scorer (reused across calls)."""
    global _RADGRAPH_SCORER
    if _RADGRAPH_SCORER is not None:
        return _RADGRAPH_SCORER
    try:
        _apply_transformers_5x_compat_shims()
        from radgraph import F1RadGraph  # type: ignore
        _RADGRAPH_SCORER = F1RadGraph(reward_level="all")
        return _RADGRAPH_SCORER
    except Exception as exc:
        print(f"[radgraph] init failed: {type(exc).__name__}: {exc}")
        return None


def f1_radgraph(hyp: str, ref: str) -> float | None:
    """Entity/relation F1 via the radgraph package. Returns None if unavailable."""
    scorer = _get_radgraph_scorer()
    if scorer is None:
        return None
    scores, _, _, _ = scorer(refs=[ref], hyps=[hyp])
    return float(scores[0])


def f1_radgraph_batch(hyps: list[str], refs: list[str]) -> list[float] | None:
    """Batched: score all (hyp, ref) pairs in one call. Much faster than the
    per-sample loop (radgraph's tokenizer + BERT can process a whole batch)."""
    scorer = _get_radgraph_scorer()
    if scorer is None:
        return None
    scores, _, _, _ = scorer(refs=refs, hyps=hyps)
    return [float(s) for s in scores]


def radcliq(hyp: str, ref: str) -> float | None:
    """RadCliQ composite. Requires the RadCliQ v0 model files; returns None otherwise."""
    try:
        from CXRMetric.run_eval import calc_metric  # type: ignore
    except Exception:
        return None
    # Placeholder wiring; concrete integration depends on CXRMetric API.
    _ = calc_metric  # unused until wired
    return None


# --------------------------------------------------------------------------- #
# Batch scoring
# --------------------------------------------------------------------------- #

def build_reference(row: dict) -> str:
    findings = str(row.get("findings_ref", "")).strip()
    impressions = str(row.get("impressions_ref", "")).strip()
    if findings and impressions:
        return f"Findings: {findings}\n\nImpression: {impressions}"
    return findings or impressions


def score_jsonl(
    path: Path,
    *,
    do_clinical: bool = False,
    include_per_scan: bool = False,
) -> dict:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if not rows:
        return {"n": 0}

    vnames = [r.get("volume_name") or r.get("VolumeName") for r in rows]
    hyps = [str(r.get("prediction", "")) for r in rows]
    refs = [build_reference(r) for r in rows]

    bleus = [bleu_4(h, r) for h, r in zip(hyps, refs)]
    rouges = [rouge_l(h, r) for h, r in zip(hyps, refs)]

    summary = {
        "n": len(rows),
        "bleu_4": sum(bleus) / len(bleus),
        "rouge_l": sum(rouges) / len(rouges),
        "avg_hyp_tokens": sum(len(_tokenize(h)) for h in hyps) / len(hyps),
        "avg_ref_tokens": sum(len(_tokenize(r)) for r in refs) / len(refs),
    }

    radgraph_scores: list[float] | None = None
    if do_clinical:
        # Single batched call to F1-RadGraph (much faster than per-sample).
        print(f"[radgraph] scoring {len(hyps)} samples in one batched call...")
        f1s = f1_radgraph_batch(hyps, refs)
        if f1s is None:
            summary["f1_radgraph"] = "unavailable (uv add radgraph, or init failure)"
        else:
            summary["f1_radgraph"] = sum(f1s) / len(f1s)
            radgraph_scores = f1s

    if include_per_scan:
        per_scan = {
            "volume_names": vnames,
            "bleu_4": bleus,
            "rouge_l": rouges,
        }
        if radgraph_scores is not None:
            per_scan["f1_radgraph"] = radgraph_scores
        summary["per_scan"] = per_scan

    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("jsonl", type=Path)
    p.add_argument("--clinical", action="store_true",
                   help="Also compute F1-RadGraph (requires radgraph package).")
    p.add_argument("--radbert", action="store_true",
                   help="Also compute RadBERT Macro/Micro F1 vs CT-RATE GT labels. "
                        "Requires --radbert-weights and --gt-labels-csv.")
    p.add_argument("--radbert-weights", type=Path, default=None,
                   help="Path to RadBertClassifier.pth (from CT-RATE HF dataset).")
    p.add_argument("--gt-labels-csv", type=Path,
                   default=Path("/workspace/data/ct_rate/reports/valid_predicted_labels.csv"),
                   help="Path to CT-RATE's valid_predicted_labels.csv.")
    p.add_argument("--per-scan", action="store_true",
                   help="Also emit per-scan arrays (lexical + RadBERT) into the "
                        "output JSON so downstream bootstrap can read them without "
                        "re-running the scorers.")
    p.add_argument("-o", "--output", type=Path, default=None,
                   help="If set, writes the summary JSON here. Printed to stdout as well.")
    args = p.parse_args()

    summary = score_jsonl(
        args.jsonl, do_clinical=args.clinical, include_per_scan=args.per_scan,
    )

    if args.radbert:
        if args.radbert_weights is None:
            summary["radbert_ct"] = "unavailable (pass --radbert-weights /path/to/RadBertClassifier.pth)"
        else:
            from .radbert_ct import score_predictions_jsonl
            radbert_metrics = score_predictions_jsonl(
                preds_jsonl=args.jsonl,
                weights_path=args.radbert_weights,
                gt_labels_csv=args.gt_labels_csv,
                include_per_scan=args.per_scan,
            )
            # Keep the top-level summary flat/readable; nest per_class under a subkey.
            radbert_block = {
                "macro_f1": radbert_metrics["macro_f1"],
                "micro_f1": radbert_metrics["micro_f1"],
                "micro_precision": radbert_metrics["micro_precision"],
                "micro_recall": radbert_metrics["micro_recall"],
                "n_scored": radbert_metrics["n"],
                "n_skipped_missing_gt": radbert_metrics["n_skipped_missing_gt"],
                "per_class": radbert_metrics["per_class"],
            }
            if args.per_scan and "per_scan" in radbert_metrics:
                radbert_block["per_scan"] = radbert_metrics["per_scan"]
            summary["radbert_ct"] = radbert_block

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2))
        print(f"[report-metrics] wrote -> {args.output}")
    # Print a compact view (strip per-scan arrays to keep stdout readable).
    compact = {k: v for k, v in summary.items() if k != "per_scan"}
    if "radbert_ct" in compact and isinstance(compact["radbert_ct"], dict):
        compact["radbert_ct"] = {k: v for k, v in compact["radbert_ct"].items() if k != "per_scan"}
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
