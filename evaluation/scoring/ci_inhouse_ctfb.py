"""in-house (German self-gold) CT-FineBench CIs — study-level bootstrap.

Replicates the original evaluation/inhouse_ctfinebench/ctfb_de.py `score` step but emits PER-STUDY
scores so we can bootstrap micro/macro (+ per-attribute) at 95% CI. Judge calls
are served from the pre-built German cache (148 MB), so with raise_on_miss the
whole thing is CPU (cache-hit); any miss means a prediction text wasn't scored
by us yet and needs the judge (GPU) — see run_inhouse_ctfb.sh.

Writes:
  PERSCAN_DIR/<slug>_inhouse_ctfb.json        per-study + per-study-by-attr scores
  BOOTSTRAP_DIR/inhouse_ctfb_ci.json          micro/macro CI per arm
  BOOTSTRAP_DIR/inhouse_ctfb_perattr_ci.json  per-attribute micro CI per arm
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

# Use the ported (local fork) ctfinebench_eval — it adds raise_on_miss and its
# prompt/_key logic matches the original (proven: it cache-hit the original CT-RATE merged
# cache exactly), so it also hits the original German judge cache.
sys.path.insert(0, str(Path(__file__).resolve().parent / "ctfb"))
import ctfinebench_eval as C   # noqa: E402

RW = "/workspace/code/text_route/report_writer"
ATTR_CSV = RW + "/data/ctfinebench/ctrate_attributes.csv"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ci_arms import BOOTSTRAP_DIR, PERSCAN_DIR  # noqa: E402


def load_info() -> dict:
    """(finding_l, feature_l) -> (explanation, examples) from ctrate_attributes.csv."""
    info = {}
    for r in csv.DictReader(open(ATTR_CSV, encoding="utf-8-sig")):
        info[(r["Finding"].strip().lower(), r["Feature"].strip().lower())] = \
            (r.get("Explanation", ""), r.get("Examples", ""))
    return info

CI = Path("/workspace/code/runs/ci")
CD = Path("/workspace/code/evaluation/inhouse_ctfinebench")
ARMDIR = Path("/workspace/code/evaluation/inhouse_rate/arms")
GOLD = CD / "gold" / "inhouse_qa_test.json"
CACHE_PATH = CI / "runs" / "ctfb_de_cache" / "Qwen_Qwen3-30B-A3B-FP8.jsonl"
MODEL = "Qwen/Qwen3-30B-A3B-FP8"

# deck Frame-3 arm (ci slug) -> ctfb_de arm csv stem under rate_de/arms/
ARM_MAP = {
    "inhouse_global_noft": "global_noft", "inhouse_global_ft": "global_ft",
    "inhouse_anat_noft": "anat_noft", "inhouse_anat_ft": "anat_ft",
    "inhouse_lesion_noft": "lesion_noft", "inhouse_lesion_ft": "lesion_ft",
    "inhouse_hybrid_noft": "hybrid_noft",
    "inhouse_sym_raw": "symbolic_raw_fixed",
    "inhouse_sym_lora_ctrate": "symbolic_ctrate_noft_full",
    "inhouse_sym_prompt": "symbolic_prompt_fixed_s",
    "inhouse_sym_lora": "symbolic_lora_fixed",
    # baselines (reports staged at rate_de/arms/<stem>.csv; scored by run_inhouse_baselines.sh)
    "inhouse_ct_chat": "ct_chat",
    "inhouse_merlin": "merlin",
    "inhouse_nvreason": "nvreason_ct",
}


def _score_per_study(arm_csv: str, gold: dict, info: dict, judge, cache, workers: int):
    reports = {r["accnr"]: r["generated_report"]
               for r in csv.DictReader(open(ARMDIR / f"{arm_csv}.csv"))}
    vols = sorted(gold)
    tasks = [(v, r[0], r[1], str(r[2]), str(r[3])) for v in vols for r in gold[v]]
    study_scores: dict[str, list] = {v: [] for v in vols}
    study_attr: dict[str, dict] = {v: {} for v in vols}
    lock = threading.Lock()

    def work(t):
        v, finding, attr, q, g = t
        expl, ex = info.get((finding.strip().lower(), attr.strip().lower()), ("", ""))
        pred = C.extract_answer(judge, cache, reports.get(v, ""), finding, attr, q, expl, ex)
        return v, C.canon_attr(attr), C.compare_score(judge, cache, q, g, pred)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f in as_completed(ex.submit(work, t) for t in tasks):
            v, a, s = f.result()
            with lock:
                study_scores[v].append(s)
                study_attr[v].setdefault(a, []).append(s)
    return ({v: s for v, s in study_scores.items() if s},
            {v: d for v, d in study_attr.items() if d})


def _bootstrap_micro_macro(per_study: dict, B: int, seed: int) -> dict:
    studies = list(per_study.keys())
    S = len(studies)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, S, size=(B, S))
    sums = np.array([sum(per_study[s]) for s in studies], dtype=float)
    ns = np.array([len(per_study[s]) for s in studies], dtype=float)
    means = np.array([np.mean(per_study[s]) for s in studies], dtype=float)
    micro = np.array([100.0 * sums[idx[b]].sum() / ns[idx[b]].sum() for b in range(B)])
    macro = np.array([100.0 * means[idx[b]].mean() for b in range(B)])
    return {
        "micro": {"point": float(100.0 * sums.sum() / ns.sum()),
                  "ci_lo": float(np.percentile(micro, 2.5)),
                  "ci_hi": float(np.percentile(micro, 97.5)), "n_studies": S},
        "macro": {"point": float(100.0 * means.mean()),
                  "ci_lo": float(np.percentile(macro, 2.5)),
                  "ci_hi": float(np.percentile(macro, 97.5)), "n_studies": S},
    }


def _bootstrap_per_attr(study_attr: dict, B: int, seed: int) -> dict:
    studies = list(study_attr.keys())
    S = len(studies)
    attrs = sorted({a for d in study_attr.values() for a in d})
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, S, size=(B, S))
    out = {}
    for a in attrs:
        sums = np.array([sum(study_attr[s].get(a, [])) for s in studies], dtype=float)
        ns = np.array([len(study_attr[s].get(a, [])) for s in studies], dtype=float)
        if ns.sum() == 0:
            continue
        boots = np.array([100.0 * sums[idx[b]].sum() / ns[idx[b]].sum()
                          if ns[idx[b]].sum() else np.nan for b in range(B)])
        boots = boots[~np.isnan(boots)]
        out[a] = {"point": float(100.0 * sums.sum() / ns.sum()),
                  "ci_lo": float(np.percentile(boots, 2.5)) if boots.size else float("nan"),
                  "ci_hi": float(np.percentile(boots, 97.5)) if boots.size else float("nan"),
                  "n_studies": S}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--base-url", default="http://localhost:0")
    ap.add_argument("--allow-judge", action="store_true",
                    help="Permit live judge calls on cache miss (needs a served judge). "
                         "Default: raise_on_miss (cache-only, CPU).")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--bootstrap-B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261007)
    args = ap.parse_args()

    PERSCAN_DIR.mkdir(parents=True, exist_ok=True)
    BOOTSTRAP_DIR.mkdir(parents=True, exist_ok=True)

    info = load_info()
    gold = json.load(open(GOLD))
    print(f"[inhouse-ctfb] gold {len(gold)} studies | cache {CACHE_PATH.stat().st_size//1_000_000} MB")
    judge = C.Judge(args.base_url, MODEL, raise_on_miss=not args.allow_judge)
    cache = C.Cache(str(CACHE_PATH))
    print(f"[inhouse-ctfb] cache entries: {len(cache.d)}")

    target = set(args.arms) if args.arms else None
    ci: dict = {}
    pa: dict = {}
    for slug, arm_csv in ARM_MAP.items():
        if target and slug not in target:
            continue
        if not (ARMDIR / f"{arm_csv}.csv").exists():
            print(f"[inhouse-ctfb] {slug}: MISSING {arm_csv}.csv")
            continue
        ps, psa = _score_per_study(arm_csv, gold, info, judge, cache, args.workers)
        (PERSCAN_DIR / f"{slug}_inhouse_ctfb.json").write_text(
            json.dumps({"per_study": {k: list(v) for k, v in ps.items()},
                        "per_study_by_attr": {k: {a: list(s) for a, s in d.items()}
                                              for k, d in psa.items()}}))
        mm = _bootstrap_micro_macro(ps, args.bootstrap_B, args.seed)
        ci[slug] = mm
        pa[slug] = _bootstrap_per_attr(psa, args.bootstrap_B, args.seed)
        print(f"  {slug:22s} micro {mm['micro']['point']:5.2f} "
              f"[{mm['micro']['ci_lo']:.2f},{mm['micro']['ci_hi']:.2f}]  "
              f"macro {mm['macro']['point']:5.2f} [{mm['macro']['ci_lo']:.2f},{mm['macro']['ci_hi']:.2f}]")

    (BOOTSTRAP_DIR / "inhouse_ctfb_ci.json").write_text(json.dumps(ci, indent=2))
    (BOOTSTRAP_DIR / "inhouse_ctfb_perattr_ci.json").write_text(json.dumps(pa, indent=2))
    print(f"[inhouse-ctfb] wrote inhouse_ctfb_ci.json ({len(ci)}) + inhouse_ctfb_perattr_ci.json ({len(pa)})")


if __name__ == "__main__":
    main()
