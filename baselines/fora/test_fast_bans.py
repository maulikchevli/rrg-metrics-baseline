#!/usr/bin/env python3
"""Bit-exactness test of fast_bans against transformers' own NoBadWordsLogitsProcessor on FORA's real ban lists.
Random contexts plus contexts that end in every banned prefix; batch sizes 1 and 3; short contexts (sequence longer
than the context). CPU by default; pass `cuda` to run on a GPU (also times both versions).
    python test_fast_bans.py [cpu|cuda]"""
import json
import sys
import time
from pathlib import Path

import torch
from transformers.generation.logits_process import NoBadWordsLogitsProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fast_bans  # noqa: E402

dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
BAN = Path(sys.argv[2] if len(sys.argv) > 2 else
           Path(__file__).resolve().parents[1] / "_work/third_party/fora/fora/reportgen/decoding/ban_lists")
V = 262144
g = torch.Generator().manual_seed(0)
n_checked = 0
for f in sorted(BAN.glob("*.json")):
    bad = json.loads(f.read_text())["bad_words_ids"]
    orig, fast = NoBadWordsLogitsProcessor(bad, eos_token_id=[1, 106]), NoBadWordsLogitsProcessor(bad, eos_token_id=[1, 106])
    ctxs = []
    for T in (0, 1, 2, 3, 5, 40):
        for B in (1, 3):
            ctxs.append(torch.randint(0, V, (B, T), generator=g))
    for seq in bad:                                    # contexts ending in each banned prefix (+ random head)
        if len(seq) > 1:
            head = torch.randint(0, V, (1, int(torch.randint(0, 4, (1,), generator=g))), generator=g)
            ctxs.append(torch.cat([head, torch.tensor([seq[:-1]])], 1))
    for ids in ctxs:
        ids = ids.to(dev)
        s = torch.randn(ids.shape[0], V, generator=g).to(dev)
        a = fast_bans._ORIG(orig, ids, s.clone())
        b = fast_bans.fast_call(fast, ids, s.clone())
        assert a.dtype == b.dtype and torch.equal(a, b), f"{f.name}: mismatch at context {ids.tolist()[:1]}"
        assert torch.equal(torch.isinf(a), torch.isinf(b))
        n_checked += 1
    print(f"{f.name}: {len(bad)} sequences, {len(ctxs)} contexts, bit-identical")
    ids = torch.randint(0, V, (1, 300), generator=g).to(dev)
    s = torch.randn(1, V, generator=g).to(dev)
    for name, fn, p in (("original", fast_bans._ORIG, orig), ("fast", fast_bans.fast_call, fast)):
        fn(p, ids, s)
        if dev == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        for _ in range(20):
            fn(p, ids, s)
        if dev == "cuda":
            torch.cuda.synchronize()
        print(f"   {name:8s} {1000 * (time.time() - t) / 20:7.2f} ms per decoding step on {dev}")
print(f"ALL OK ({n_checked} contexts)")
