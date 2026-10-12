"""B2 addendum: F1-RadGraph (radgraph-xl, the repo's F1RadGraph(reward_level="all") scorer, CPU) on up to 100 saved edited
copies per edit type against its unedited reference; per-report rewards at the three levels (simple / partial / complete). Change =
reward(edited vs reference) - reward(reference vs itself), x100, study bootstrap B=1000 (same draws as run_b2.py).

    XDG_CACHE_HOME=<writable copy of ~/.cache with radgraph> HF_HUB_OFFLINE=1 PYTHONPATH=<repo> .venv/bin/python b2_radgraph.py
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402

sys.path.insert(0, str(C.REPO))
from vlm_rrg.eval import report_metrics as RM  # noqa: E402

csv.field_size_limit(10 ** 9)
LEVELS = ("simple", "partial", "complete")


def main():
    t0 = time.time()
    import random
    allrows = list(csv.DictReader(open(HERE / "edited_reports.csv", newline="")))
    rows = []
    for e in dict.fromkeys(r["edit"] for r in allrows):      # subset: up to 100 copies per edit type (seed 20261007)
        er = [r for r in allrows if r["edit"] == e]
        k = int(__import__("os").environ.get("RG_PER_EDIT", "0")) or len(er)       # 0 = all copies
        rows += sorted(random.Random(f"{C.SEED}-{e}").sample(er, min(k, len(er))), key=lambda r: r["study"])
    sc = RM._get_radgraph_scorer()
    if sc is None:
        sys.exit("RadGraph scorer failed to load (see message above)")
    print(f"scorer loaded ({time.time() - t0:.0f}s); {len(rows)} edited copies", flush=True)

    def score(hyps, refs, tag, step=100):          # chunked, with progress in the log
        out = [[], [], []]
        for i in range(0, len(hyps), step):
            r = sc(hyps=hyps[i:i + step], refs=refs[i:i + step])[1]
            for lv in range(3):
                out[lv] += list(r[lv])
            print(f"  {tag}: {min(i + step, len(hyps))}/{len(hyps)} ({time.time() - t0:.0f}s)", flush=True)
        return out
    origs = sorted({r["study"]: r["original"] for r in rows}.items())
    self_ = score([o for _, o in origs], [o for _, o in origs], "self")
    self_r = {s: [self_[lv][i] for lv in range(3)] for i, (s, _) in enumerate(origs)}
    ed = score([r["edited"] for r in rows], [r["original"] for r in rows], "edited")
    print(f"scored {len(rows)} edited + {len(origs)} self pairs in {time.time() - t0:.0f}s", flush=True)
    res = json.loads((HERE / "b2_injected.json").read_text())
    for e, v in res["edits"].items():
        ix = [i for i, r in enumerate(rows) if r["edit"] == e]
        if not ix:
            continue
        n = len(ix)
        W = np.stack([np.bincount(b, minlength=n) for b in C.boot_idx(n)]).astype(float)
        for lv, name in enumerate(LEVELS):
            d = np.array([100 * (ed[lv][i] - self_r[rows[i]["study"]][lv]) for i in ix])
            v["delta"][f"F1-RadGraph ({name})"] = {"mean": float(d.mean()), "ci": C.ci((W @ d) / W.sum(1))}
        print(f"  {e:15s} " + "  ".join(f"{nm} {v['delta'][f'F1-RadGraph ({nm})']['mean']:+.1f}" for nm in LEVELS), flush=True)
    res["radgraph_self_mean"] = {nm: float(np.mean([self_r[s][i] for s, _ in origs])) for i, nm in enumerate(LEVELS)}
    (HERE / "b2_injected.json").write_text(json.dumps(res, indent=1))
    print("self rewards:", res["radgraph_self_mean"])


if __name__ == "__main__":
    main()
