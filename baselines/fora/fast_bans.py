"""Vectorised NoBadWordsLogitsProcessor.__call__ with bit-identical output (used by run_fora_fast.py).

transformers' SequenceBiasLogitsProcessor.__call__ loops over every banned sequence in Python at every decoding step.
For each one it creates two or three small tensors on the GPU, runs eq/prod/where and does an indexed add. FORA's
CT-RATE ban list has 702 sequences (639 with more than one token), so each generated token costs thousands of tiny
GPU operations.

This version groups the sequences by length once and does the same comparison in a few tensor operations per length.
The bias it builds is identical: every entry is 0 or -inf (NoBadWords), and sums of 0 / -inf are exact in any order.
`scores + bias` is therefore bit-identical, and so is everything sampled from it. Checked against the original on the
real ban lists by test_fast_bans.py.
"""
from __future__ import annotations

import torch
from transformers.generation import logits_process as lp

_ORIG = lp.SequenceBiasLogitsProcessor.__call__


def _groups(self, device):
    g = getattr(self, "_fast_groups", None)
    if g is not None and g[0] == device:
        return g[1]
    by_len = {}
    for seq, b in self.sequence_bias.items():
        if len(seq) > 1:
            by_len.setdefault(len(seq), []).append((seq, b))
    out = []
    for L in sorted(by_len):
        rows = by_len[L]
        out.append((L,
                    torch.tensor([s[:-1] for s, _ in rows], dtype=torch.long, device=device),
                    torch.tensor([s[-1] for s, _ in rows], dtype=torch.long, device=device),
                    torch.tensor([b for _, b in rows], dtype=torch.float32, device=device)))
    self._fast_groups = (device, out)
    return out


def fast_call(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
    if not self.prepared_bias_variables:
        self._prepare_bias_variables(scores)
    bias = torch.zeros_like(scores)
    bias += self.length_1_bias
    T = input_ids.shape[1]
    for L, prefix, last, b in _groups(self, input_ids.device):
        if L > T:                                       # original: sequence longer than the context is ignored
            continue
        tail = input_ids[:, T - (L - 1):]               # (B, L-1)
        match = (tail.unsqueeze(1) == prefix.unsqueeze(0).to(input_ids.dtype)).all(-1)      # (B, n_L)
        contrib = torch.where(match, b.to(bias.dtype).unsqueeze(0), torch.zeros((), dtype=bias.dtype, device=bias.device))
        bias.index_add_(1, last, contrib)
    return scores + bias


def install():
    """Patch NoBadWordsLogitsProcessor only (SequenceBiasLogitsProcessor itself is left unchanged)."""
    lp.NoBadWordsLogitsProcessor.__call__ = fast_call
