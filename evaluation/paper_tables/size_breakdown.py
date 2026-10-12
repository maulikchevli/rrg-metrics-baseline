"""Task 1: where finding-linked sizes go wrong (2 mm, both cohorts, every system and the control row).

B1's matching, unchanged (story_checks/B1_linked_sizes/run_b1.py: same extractor, same greedy one-to-one matching of
generated and reference sizes within a study and finding class by smallest absolute difference, same 2 mm rule).
  reference sizes: recovered (matched, |diff| <= 2 mm) / stated but off (matched, > 2 mm) / not stated (no size of
                   that class left in the generated report)
  generated sizes: confirmed (matched, <= 2 mm) / contradicted (matched, > 2 mm) / no reference size to compare with
Scopes: pooled lesion classes (nodule/mass, lymph node, opacity; the paper's size columns) and all linked classes.
Control row: another study's reference as the report (B1's / score_loc's pairing). Shares with study-bootstrap 95% CIs
(B = 1000, seed 20261007, B1's resampling weights). Checked against b1_linked_sizes.json: recovered share = R@2,
confirmed share = P@2, totals = reference / emitted counts; mismatches are printed, never fixed.

    python3 size_breakdown.py        (CPU, ~1 min)
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool

import numpy as np

import config as K
import data as D

C = K.C
sys.path.insert(0, str(C.OUT / "B1_linked_sizes"))
from run_b1 import _extract, _match, boot_weights  # noqa: E402
from size_extract import CLASSES, LESION  # noqa: E402

PARTS = ["recovered", "stated_but_off", "not_stated", "confirmed", "contradicted", "no_reference"]
SCOPES = {"lesion": list(LESION), "all_linked": list(CLASSES)}
OUT = K.HERE / "data" / "size_breakdown.json"


def study_counts(gen: dict, ref: dict, classes) -> np.ndarray:
    out = np.zeros(len(PARTS))
    for c in classes:
        g, r = gen.get(c, []), ref.get(c, [])
        m = _match(g, r, False) if g and r else []
        tp = sum(abs(a - b) <= 2 for a, b in m)
        out += [tp, len(m) - tp, len(r) - len(m), tp, len(m) - tp, len(g) - len(m)]
    return out


def summarize(arr: np.ndarray, W: np.ndarray) -> dict:
    tot, bt = arr.sum(0), W @ arr                               # (6,), (B, 6)
    res = {"counts": {p: int(v) for p, v in zip(PARTS, tot)}, "n_reference": int(tot[:3].sum()),
           "n_generated": int(tot[3:].sum()), "shares": {}}
    for sl, den in ((slice(0, 3), tot[:3].sum()), (slice(3, 6), tot[3:].sum())):
        bden = bt[:, sl].sum(1)
        for j, p in enumerate(PARTS[sl]):
            if den == 0:
                res["shares"][p] = None
                continue
            with np.errstate(invalid="ignore", divide="ignore"):
                lo, hi = C.ci(100 * bt[:, sl][:, j] / bden)
            res["shares"][p] = {"v": 100 * tot[sl][j] / den, "lo": lo, "hi": hi}
    return res


def main():
    out, msgs = {}, []
    for ds in ("ctrate", "inhouse"):
        ref_txt, sy = C.reports(ds)
        keys = sorted(ref_txt)
        systems = K.systems(ds, main=False)
        texts = [ref_txt[s] for s in keys] + [sy[r["key"]].get(s, "") for r in systems for s in keys]
        with Pool(64) as pool:
            ex = pool.map(_extract, texts, chunksize=64)
        n = len(keys)
        ref, W = ex[:n], boot_weights(n)
        pos, pair = {s: i for i, s in enumerate(keys)}, C.chance_pairing(keys)
        out[ds] = {"n_studies": n, "systems": {}}
        jobs = [(r["key"], r["name"], ex[(i + 1) * n:(i + 2) * n]) for i, r in enumerate(systems)]
        jobs.append((None, K.CONTROL, [ref[pos[pair[s]]] for s in keys]))
        for key, name, gen in jobs:
            e = {"name": name}
            for scope, cls in SCOPES.items():
                e[scope] = summarize(np.stack([study_counts(gen[i], ref[i], cls) for i in range(n)]), W)
            if key is None:
                out[ds]["control"] = e
            else:
                out[ds]["systems"][key] = e
            # consistency with the stored B1 result (pooled lesion classes)
            b = D.b1_full(ds, key)
            L, sh = e["lesion"], e["lesion"]["shares"]
            for what, ours, theirs in (("R@2", sh["recovered"] and sh["recovered"]["v"], b["R2"] and b["R2"]["v"]),
                                       ("P@2", sh["confirmed"] and sh["confirmed"]["v"], b["P2"] and b["P2"]["v"]),
                                       ("reference sizes", L["n_reference"], b["reference"]),
                                       ("emitted sizes", L["n_generated"], b["emitted"])):
                if (ours is None) != (theirs is None) or (ours is not None and abs(ours - theirs) > 1e-6):
                    msgs.append(f"{ds} {name}: {what} here {ours} vs b1_linked_sizes.json {theirs}")
            print(f"  {ds:6s} {name:26s} ref {L['n_reference']:5d}: " + " / ".join(
                f"{sh[p]['v']:5.1f}" if sh[p] else "  -  " for p in PARTS[:3]) + f"   gen {L['n_generated']:5d}: " +
                " / ".join(f"{sh[p]['v']:5.1f}" if sh[p] else "  -  " for p in PARTS[3:]), flush=True)
    out["b1_consistency"] = msgs or ["all equal"]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print("B1 consistency:", "; ".join(msgs) if msgs else "recovered = R@2, confirmed = P@2, totals equal for every row")


if __name__ == "__main__":
    main()
