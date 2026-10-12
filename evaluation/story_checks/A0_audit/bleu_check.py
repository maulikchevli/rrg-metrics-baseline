"""A0 addendum: vlm_rrg.eval.report_metrics.bleu_4 returns 0 whenever an n-gram precision is exactly 1, because
`p and log(p) or -1e9` treats log(1) = 0 as false. This counts, per CT-RATE system, the reports hit by it and the mean
BLEU-4 with the repo function vs a copy whose only change is log(p) for p > 0 (no smoothing either way).

    PYTHONPATH=<repo> python3 bleu_check.py
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402
from vlm_rrg.eval.report_metrics import _tokenize, bleu_4  # noqa: E402


def bleu_4_fixed(hyp, ref):
    h, r = _tokenize(hyp), _tokenize(ref)
    if not h:
        return 0.0, False
    s, hit = 0.0, False
    for n in range(1, 5):
        hg = Counter(tuple(h[i:i + n]) for i in range(len(h) - n + 1))
        rg = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
        ov = sum(min(c, rg[g]) for g, c in hg.items())
        p = max(ov, 1e-9) / max(sum(hg.values()), 1)
        hit |= p == 1.0
        s += 0.25 * math.log(p)
    bp = 1.0 if len(h) > len(r) else math.exp(1 - len(r) / max(len(h), 1))
    return bp * math.exp(s), hit


if __name__ == "__main__":
    ref, sy = C.reports("ctrate")
    out = {}
    for k, d, g in C.systems("ctrate", ("baseline", "image", "symbolic")):
        b_repo, b_fix, hits = [], [], 0
        for s in sorted(ref):
            hyp = sy[k].get(s, "")
            b_repo.append(bleu_4(hyp, ref[s]))
            f, h = bleu_4_fixed(hyp, ref[s]); b_fix.append(f); hits += h
        out[k] = {"display": d, "bleu_repo": 100 * sum(b_repo) / len(b_repo), "bleu_fixed": 100 * sum(b_fix) / len(b_fix),
                  "pct_reports_hit": 100 * hits / len(b_repo)}
        print(f"  {d:28s} repo {out[k]['bleu_repo']:5.1f}  fixed {out[k]['bleu_fixed']:5.1f}  reports hit {out[k]['pct_reports_hit']:5.1f}%")
    (HERE / "bleu_check.json").write_text(json.dumps(out, indent=1))
