"""CT-FineBench (CTFB) for the external baselines with the user's CI scripts and a LIVE judge.

Uses evaluation/scoring/{ci_normalize,ci_ctfb}.py (the pipeline behind tables_only.tex) with
ci_arms' paths and arm list patched in memory only. Differences from the cached-only ci_ctfb run:
  * the judge is the live vLLM server (Qwen3-30B-A3B-FP8 served as "qwen", temperature 0, as before);
  * the judge cache is our own file (runs/external_baselines/ci/ctfb/cache/qwen.jsonl), never the
    shared runs/ctfb_cache_merged/qwen.jsonl;
  * a judge call that still fails after the scorer's 4 retries aborts the whole run (exit 3). The
    scorer would otherwise cache "no answer" / 0.0 for that QA and silently lower the score.
Re-running resumes: every judged QA is in the cache.

    python score_ctfb.py <out_dir> <judge_url[,judge_url...]> name=reports.csv [name=reports.csv ...]

Several judge URLs (one vLLM server per GPU) are used round-robin, call by call.
"""
import itertools
import os
import sys
from pathlib import Path

SRC_SCRIPTS = Path("/workspace/code/evaluation/scoring")
REPO = Path("/workspace/code")
sys.path.insert(0, str(SRC_SCRIPTS))
sys.path.insert(0, str(REPO))
OUT = Path(sys.argv[1]).resolve()
JUDGE_URLS = [u for u in sys.argv[2].split(",") if u]
WORKERS = os.environ.get("CTFB_WORKERS", str(48 * len(JUDGE_URLS)))

import ci_arms  # noqa: E402  (the scoring copy)

ci_arms.CI_CACHE = OUT
ci_arms.NORMALIZED_DIR = OUT / "normalized"
ci_arms.PERSCAN_DIR = OUT / "per_scan"
ci_arms.BOOTSTRAP_DIR = OUT / "bootstrap"
for d in (ci_arms.NORMALIZED_DIR, ci_arms.PERSCAN_DIR, ci_arms.BOOTSTRAP_DIR, OUT / "cache"):
    d.mkdir(parents=True, exist_ok=True)
arms = []
for spec in sys.argv[3:]:
    name, path = spec.split("=", 1)
    arms.append(ci_arms.Arm(name, name, "baseline", Path(path).resolve(), "csv_baseline", ctfb_skip=False))
ci_arms.ARMS[:] = arms                 # in memory only
if hasattr(ci_arms, "INHOUSE_ARMS"):
    ci_arms.INHOUSE_ARMS[:] = []

import ci_normalize, ci_ctfb  # noqa: E402,E401

ci_ctfb.MERGED_CACHE_DIR = str(OUT / "cache")      # our own judge cache, not the shared one
_Judge = ci_ctfb.ctfb.Judge


class LiveJudge:
    """Same interface as ctfinebench_eval.Judge (the scorer reads .model for its cache keys)."""

    def __init__(self, *_a, **_kw):
        self.model, self.raise_on_miss = "qwen", False
        self.judges = [_Judge(u, "qwen", raise_on_miss=False) for u in JUDGE_URLS]
        self._next = itertools.count()

    def chat(self, user, max_tokens=96):
        j = self.judges[next(self._next) % len(self.judges)]
        try:
            return j.chat(user, max_tokens=max_tokens)
        except Exception as e:  # never let the scorer cache a fallback answer
            print(f"[ctfb] judge call to {j.base_url} failed after retries ({type(e).__name__}: {e}); "
                  f"aborting, nothing cached for this QA. Re-run to resume.", flush=True)
            os._exit(3)


ci_ctfb.ctfb.Judge = LiveJudge

print("===== normalize =====", flush=True)
sys.argv = ["ci_normalize.py"]
ci_normalize.main()
print(f"===== ctfb (judges {JUDGE_URLS}, {WORKERS} workers) =====", flush=True)
sys.argv = ["ci_ctfb.py", "--workers", WORKERS]
ci_ctfb.main()
print("===== all done =====", flush=True)
