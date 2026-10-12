"""Score external baselines on the in-house cohort with the user's in-house CI scripts (ci_inhouse_measurement,
ci_inhouse_rate87, ci_inhouse_ctfb), isolated in <out_dir>: the arm lists, output dirs and the German CTFB judge cache
are patched in memory only, so the original combined JSONs and judge cache are never written.

    python score_inhouse_arms.py <out_dir> <steps> arm[=Display] [arm[=Display] ...]
      steps  comma list of meas, rate87, ctfb, crg (crg reads the per_scan RATE-87 labels written by rate87)
      arm    stem of evaluation/inhouse_rate/arms/<arm>.csv (accnr,generated_report); RATE-87 answers are read from
             evaluation/inhouse_rate/rate_out/rate_<arm>/final_results.json (written by run_german_f1.sh)
    CTFB_JUDGES=http://127.0.0.1:8000/v1,...  CTFB cache misses are judged live, round-robin over the servers
             (vLLM serving Qwen/Qwen3-30B-A3B-FP8 under that name), and cached in <out_dir>/ctfb_de_cache.jsonl
             (seeded with a copy of the original German cache). Without judges a miss aborts the run.

Every step rewrites its <out_dir>/bootstrap/inhouse_*_ci.json with exactly the arms given: pass all arms each time.
"""
import itertools
import os
import shutil
import sys
from pathlib import Path

SRC_SCRIPTS = Path("/workspace/code/evaluation/scoring")
sys.path.insert(0, str(SRC_SCRIPTS))
OUT = Path(sys.argv[1]).resolve()
STEPS = sys.argv[2].split(",")
SPECS = [tuple(s.split("=", 1)) if "=" in s else (s, s) for s in sys.argv[3:]]
JUDGES = [u for u in os.environ.get("CTFB_JUDGES", "").split(",") if u]

import ci_arms  # noqa: E402  (the scoring copy)

ci_arms.CI_CACHE = OUT
ci_arms.NORMALIZED_DIR = OUT / "normalized"
ci_arms.PERSCAN_DIR = OUT / "per_scan"
ci_arms.BOOTSTRAP_DIR = OUT / "bootstrap"
for d in (ci_arms.PERSCAN_DIR, ci_arms.BOOTSTRAP_DIR):
    d.mkdir(parents=True, exist_ok=True)
ARMDIR = ci_arms.INHOUSE_ROOT / "rate_de" / "arms"
ci_arms.INHOUSE_ARMS[:] = [ci_arms.InhouseArm(f"inhouse_{a}", disp, "baseline", ARMDIR / f"{a}.csv",
                                      ci_arms.INHOUSE_RATE_OUT / f"rate_{a}", ft="--") for a, disp in SPECS]

import ci_inhouse_measurement, ci_inhouse_rate87, ci_inhouse_ctfb, ci_crg  # noqa: E402,E401

# Mask-derived measurement GT = size_mm of <records>/<accnr>.json. Arms written from the orientation-fixed worksheets
# (runs/symbolic_ofix, arm names *_ofix) are scored against those worksheets: their effusion thicknesses were
# recomputed (nodule/aorta sizes are identical), so the pre-fix records would count the corrected values as fabricated.
REC = os.environ.get("INHOUSE_RECORDS_DIR") or (
    Path(__file__).resolve().parents[2] / "runs" / "symbolic_ofix" / "inhouse" / "records_test_v2"
    if SPECS and all(a.endswith("_ofix") for a, _ in SPECS) else None)
if REC:
    ci_inhouse_measurement.INHOUSE_RECORDS_DIR = Path(REC)
    print(f"[meas] mask-GT records: {REC}", flush=True)

ci_inhouse_ctfb.ARM_MAP.clear()
ci_inhouse_ctfb.ARM_MAP.update({f"inhouse_{a}": a for a, _ in SPECS})
if "ctfb" in STEPS:
    cache = OUT / "ctfb_de_cache.jsonl"
    if not cache.exists():
        shutil.copyfile(ci_inhouse_ctfb.CACHE_PATH, cache)
    ci_inhouse_ctfb.CACHE_PATH = cache
_Judge = ci_inhouse_ctfb.C.Judge


class LiveJudge:
    """Same interface as ctfinebench_eval.Judge (the scorer reads .model for its cache keys)."""

    def __init__(self, _url, model, *_a, **_kw):
        self.model, self.raise_on_miss = model, False
        self.judges = [_Judge(u, model, raise_on_miss=False) for u in JUDGES]
        self._next = itertools.count()

    def chat(self, user, max_tokens=96):
        j = self.judges[next(self._next) % len(self.judges)]
        try:
            return j.chat(user, max_tokens=max_tokens)
        except Exception as e:  # never let the scorer cache a fallback answer
            print(f"[inhouse-ctfb] judge call to {j.base_url} failed after retries ({type(e).__name__}: {e}); "
                  f"aborting, nothing cached for this QA. Re-run to resume.", flush=True)
            os._exit(3)


if JUDGES:
    ci_inhouse_ctfb.C.Judge = LiveJudge

MODS = {"meas": ci_inhouse_measurement, "rate87": ci_inhouse_rate87, "ctfb": ci_inhouse_ctfb, "crg": ci_crg}
for step in STEPS:
    print(f"===== {step} ({', '.join(a for a, _ in SPECS)}) =====", flush=True)
    extra = ["--allow-judge", "--workers", str(48 * len(JUDGES))] if step == "ctfb" and JUDGES else []
    sys.argv = [f"{MODS[step].__name__}.py"] + extra
    MODS[step].main()
print("===== all done =====", flush=True)
