"""compare_points.py OLD.json NEW.json [--quiet]: patient-level re-run vs its study-level backup.

Every numeric leaf that is not a CI bound must be identical (points, nulls, counts); CI bounds may change. A CI is a
2-list under a key ending in 'ci' / 'ci_lo'+'ci_hi' / 'lo'+'hi'. Prints point differences (exit 1 if any) and the CI
width ratio new/old (median, max) over intervals with nonzero old width.
"""
import json
import sys

import numpy as np

CI_LIST = ("ci", "score_ci", "net_ci", "net_norm_ci", "null_ci", "obs_ci", "rare_ci", "common_ci", "delta_ci", "range")
CI_LEAF = ("lo", "hi", "ci_lo", "ci_hi", "slo", "shi")
SKIP = ("excludes_zero", "seconds", "time", "_lobe_net_ci_includes_zero", "checks", "b1_consistency")


def walk(o, path=()):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, path + (str(k),))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from walk(v, path + (i,))
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield path, float(o)


def is_ci(path):
    names = [p for p in path if isinstance(p, str)]
    if not names:
        return False
    last = names[-1]
    if last in CI_LEAF:
        return True
    if isinstance(path[-1], int) and (last in CI_LIST or last.endswith("_ci") or last == "null_range" and False):
        return True
    return False


def main(a, b, quiet=False):
    A, Bj = json.load(open(a)), json.load(open(b))
    pa, pb = dict(walk(A)), dict(walk(Bj))
    bad, ratios, missing = [], [], []
    for p, v in pa.items():
        if any(s in SKIP for s in p if isinstance(s, str)):
            continue
        if p not in pb:
            missing.append(p); continue
        w = pb[p]
        if is_ci(p):
            continue
        if not (v == w or (v != v and w != w) or abs(v - w) <= 1e-9 * max(1, abs(v))):
            bad.append((p, v, w))
    # CI widths
    def intervals(J):
        out = {}
        for p, v in walk(J):
            if is_ci(p) and isinstance(p[-1], int) and p[-1] in (0, 1):
                out.setdefault(p[:-1], [None, None])[p[-1]] = v
            elif p and p[-1] in ("lo", "ci_lo", "slo"):
                out.setdefault(p[:-1] + ({"lo": "hi", "ci_lo": "ci_hi", "slo": "shi"}[p[-1]],), [None, None])[0] = v
            elif p and p[-1] in ("hi", "ci_hi", "shi"):
                out.setdefault(p, [None, None])[1] = v
        return out
    ia, ib = intervals(A), intervals(Bj)
    for k, (lo, hi) in ia.items():
        if k in ib and None not in (lo, hi) and None not in ib[k] and hi - lo > 1e-12:
            ratios.append((ib[k][1] - ib[k][0]) / (hi - lo))
    r = np.array(ratios)
    print(f"{b}: {len(pa)} leaves; point differences: {len(bad)}; missing in new: {len(missing)}; "
          f"CI width new/old: n={r.size} median {np.median(r) if r.size else float('nan'):.3f} "
          f"p90 {np.percentile(r, 90) if r.size else float('nan'):.3f} max {r.max() if r.size else float('nan'):.3f} "
          f"min {r.min() if r.size else float('nan'):.3f}")
    if not quiet:
        for p, v, w in bad[:25]:
            print("   POINT DIFF", ".".join(map(str, p)), v, "->", w)
        for p in missing[:10]:
            print("   MISSING", ".".join(map(str, p)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], "--quiet" in sys.argv))
