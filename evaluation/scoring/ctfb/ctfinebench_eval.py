#!/usr/bin/env python3
"""CT-FineBench eval harness — fine-grained diagnostic FIDELITY of each report configuration.

CT-FineBench (arXiv 2604.24001, ACL-2026; HF dataset csyrf/CT-FineBench) scores a machine-generated
CT report by QUESTION-ANSWERING against gold-report finding attributes. This is a FAITHFUL
re-implementation of the paper's two-stage protocol, using the VERBATIM Appendix-B prompts:

    stage 1  Phi_QA      : answer each question using ONLY the candidate report (BLIND to the gold),
                           injecting the attribute's Explanation + Examples (from ctrate_attributes.csv,
                           exactly as the paper does). If the report is silent -> the string `no answer`
                           (the paper's [NULL] sentinel).
    stage 2  Phi_Compare : score (gold, predicted) on {0, 0.5, 1} with the paper's rubric —
                             1.0 correct / synonym / more-specific ; numeric within 10%
                             0.5 partial / incomplete / over-general ; numeric 10-30%
                             0.0 wrong / contradiction / hallucination ; numeric >30% ; or `no answer`
                           A NULL prediction (omission of a finding the reference reports) is forced to 0.

    headline = 100 * mean(score) over ALL QA pairs (0-100). CT-CHAT ~= 15.8 on CT-RATE per the paper.

The CT-RATE test split is a dict keyed by our 1,564 study stems (valid_<pid>_<study>), each -> a list
of [Finding, Attribute, Question, GoldAnswer] records (~24k chest QA; 22% are presence yes/no, 78%
fine-grained attributes, all with a matched Explanation/Example). Its keys are EXACTLY our
one-recon-per-study set, so the join is 1:1 (baselines are recon-deduped first).

JUDGE: the OPEN Qwen3-30B-A3B served by scripts/serve_qwen.sh. The paper's judge is Qwen3-Max, but its
own ablation shows the CT-RATE score is nearly judge-invariant (Max 15.8 / 32b 15.9 / 8b 15.0 — a 0.9
spread), so 30B-A3B should reproduce the anchor within ~1 point if the implementation is faithful.
Qwen3 thinking is DISABLED and <think> stripped. Judge is open-source (memory feedback_open_source_writer).

RUN — easiest is `bash scripts/run_report_metrics.sh` (reuses a running Qwen on :8000, pins all caches
to /workspace, anchor-gates, does CT-FineBench + GREEN, rebuilds decks). Or directly, with a server up:
    # 0) ANCHOR: confirm CT-CHAT reproduces ~15.8 before trusting anything else
    TMPDIR=/workspace/.cache/tmp .venv/bin/python report_writer/ctfinebench_eval.py \
        --configs CT-CHAT --limit-vols 150 --workers 48 --out-suffix _anchor
    # 1) full run, all configs (resumable — disk-cached under report_writer/.cache_ctfb, all on /workspace)
    TMPDIR=/workspace/.cache/tmp .venv/bin/python report_writer/ctfinebench_eval.py \
        --configs tiered informed guided strict CT-CHAT RadAgent Merlin --workers 48

Writes report_writer/ctfinebench_metrics.json (micro/macro headline + per-attribute + metadata); the
experiments deck auto-renders a CT-FineBench row and a per-attribute slide.
"""
import os, sys, glob, json, csv, re, time, hashlib, argparse, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # ctrate_recon_dedup.py copied alongside
from ctrate_recon_dedup import lowest_recon_indices  # noqa: E402

# Read the original data + reports (readable); write our own cache/output under this repo.
_SRC = "/workspace/code/runs/legacy_eval"
EV = os.path.join(_SRC, "results", "experiment_validation")
DATA = os.path.join(_SRC, "report_writer", "data", "ctfinebench")
QA_JSON = os.path.join(DATA, "ctrate_qa_test.json")
ATTR_CSV = os.path.join(DATA, "ctrate_attributes.csv")
HF_BASE = "https://huggingface.co/datasets/csyrf/CT-FineBench/resolve/main"
CACHE_DIR = os.environ.get("CTFB_CACHE_DIR",
                           "/workspace/code/runs/ctfb_cache")

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
# a prediction meaning "the report says nothing" -> omission -> forced 0 (paper: predict [NULL] = 0).
# phrase sentinels are prefix-matched; bare sentinels must be the WHOLE answer — a real negative answer
# like "none of the nodes exceed 1 cm" must NOT be nulled (it goes to the judge for a fair score).
_NULL_RE = re.compile(r"^\s*['\"]?\s*(\[?null\]?|no[\s_-]*answer|unanswerable|no information"
                      r"|not?\s+(mentioned|answer|stated|specified|available|found|described|reported|"
                      r"present in the report)|cannot( be)? (determined|answered?))\b", re.I)
_NULL_EXACT = {"", "-", "n/a", "na", "none", "null", "unknown", "nil", "no answer"}


def _is_null(pred):
    p = (pred or "").strip().strip("'\"").strip().lower()
    return (p in _NULL_EXACT) or bool(_NULL_RE.match(pred or ""))

# fold the dataset's messy attribute labels (case/space/synonym variants) into deck axes
_ATTR_CANON = {
    "abnormal": "Presence", "location": "Location", "size": "Size",
    "affected vessel": "Location", "associated sign": "Associated", "associated signs": "Associated",
    "associated features": "Associated", "associated_findings": "Associated",
    "associated findings": "Associated", "pathological status": "Severity", "quantity": "Number",
    "thickness": "Size", "boundary": "Margin", "cause": "Etiology",
}
DECK_AXES = ["Presence", "Location", "Size", "Number", "Severity", "Density", "Margin",
             "Morphology", "Shape", "Distribution", "Type", "Associated", "Diagnosis", "Etiology"]


def canon_attr(a):
    a = str(a).strip()
    c = _ATTR_CANON.get(a.lower(), a[:1].upper() + a[1:])
    return c if c in DECK_AXES else "Other"


# ---------------------------------------------------------------- data / reports
def stem(v):
    """valid_1000_a_1.nii.gz -> valid_1000_a (study id == CT-FineBench key)."""
    return re.sub(r"_\d+\.nii\.gz$", "", re.sub(r"\.nii\.gz$", "", str(v)) + ".nii.gz")


def _fetch(name):
    os.makedirs(DATA, exist_ok=True)
    import urllib.request
    dst = os.path.join(DATA, name)
    print(f"[ctfb] downloading {name} -> {dst}", flush=True)
    urllib.request.urlretrieve(f"{HF_BASE}/{name}", dst)
    return dst


def load_qa():
    if not os.path.isfile(QA_JSON):
        _fetch("ctrate_qa_test.json")
    return json.load(open(QA_JSON))


def load_attr_info():
    """(finding_lower, feature_lower) -> (explanation, examples) from ctrate_attributes.csv (BOM-aware)."""
    if not os.path.isfile(ATTR_CSV):
        _fetch("ctrate_attributes.csv")
    info = {}
    with open(ATTR_CSV, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            info[(row["Finding"].strip().lower(), row["Feature"].strip().lower())] = \
                (row["Explanation"].strip(), row["Examples"].strip())
    return info


def _our(d):
    # The original per-sample JSON reports live under his report_writer dir (readable).
    out = {}
    _rw = os.path.join(_SRC, "report_writer")
    for p in glob.glob(os.path.join(_rw, d, "*.json")):
        r = json.load(open(p))
        if "VolumeName" not in r:            # skip sidecars like _summary.json
            continue
        out[stem(r["VolumeName"])] = r.get("report") or ""
    return out


def _base(paths):
    paths = [p for p in paths if os.path.isfile(p)]
    if not paths:
        return {}
    df = pd.concat([pd.read_csv(p) for p in paths]).drop_duplicates("VolumeName")
    df = df.iloc[lowest_recon_indices(df.VolumeName.tolist())]
    return {stem(v): (r if isinstance(r, str) else "") for v, r in zip(df.VolumeName, df.generated_report)}


def all_configs():
    return {
        "strict": _our("reports_writer"), "tiered": _our("reports_writer_tiered"),
        "guided": _our("reports_writer_guided"), "informed": _our("reports_writer_informed"),
        "informed_think": _our("reports_writer_informed_think"),  # 27B informed WITH reasoning (separate config)
        "lora9b_caged": _our("reports_lora9b_caged"),   # our finetuned Qwen3.5-9B (informed + cage)
        "lora9b_raw": _our("reports_lora9b_raw"),       # RAW uncaged 9B (adapter lora9b_v1, no --cage)
        "lora9b_scoped": _our("reports_lora9b_scoped"), # SCOPED-retrain 9B (adapter lora9b_scoped, no --cage)
        "untuned9b_raw": _our("reports_untuned9b_raw"),     # BASE Qwen3.5-9B, NO adapter, no cage (LoRA control)
        "untuned9b_caged": _our("reports_untuned9b_caged"), # BASE 9B, NO adapter, + cage
        "lora27b_raw": _our("reports_lora27b_raw"),         # LoRA-finetuned Qwen3.6-27B, no cage
        "lora27b_caged": _our("reports_lora27b_caged"),     # LoRA-27B, + cage
        # base Qwen3.5-9B through the SAME writer.py prompting pipeline (exemplars + synthesis gate) as the
        # 27B/30B arms — the clean base-model-SIZE comparison (9B vs 27B vs 30B-A3B on identical prompts).
        "strict_9b": _our("reports_writer_9b"), "tiered_9b": _our("reports_writer_tiered_9b"),
        "guided_9b": _our("reports_writer_guided_9b"), "informed_9b": _our("reports_writer_informed_9b"),

        "CT-CHAT": _base([f"{EV}/ct_chat_a/reports.csv", f"{EV}/ct_chat_b/reports.csv"]),
        "Merlin": _base([f"{EV}/merlin/reports.csv"]), "RadAgent": _base([f"{EV}/radagent/reports.csv"]),
        # Arm-2 (this study, LoRA-2B anatomical VLM). reports.csv live under the original evaluation/arm2_*/.
        "arm2_perceiver":   _base([f"{_SRC}/arm2_perceiver/reports.csv"]),
        "arm2_anatomical":  _base([f"{_SRC}/arm2_anatomical/reports.csv"]),
        "arm2_system":      _base([f"{_SRC}/arm2_system/reports.csv"]),
        "arm2_selectmerge": _base([f"{_SRC}/arm2_selectmerge/reports.csv"]),
        "arm2_lesion":      _base([f"{_SRC}/arm2_lesion/reports.csv"]),
        # v3 lesion arm -- our reports.csv (the original tree is read-only from us).
        "arm2_v3_lesion":        _base(["/workspace/code/runs/arm2_v3_lesion/reports.csv"]),
        # v3 lesion + hybrid worksheet conditioning (image tokens + the original structured findings).
        "arm2_v3_lesion_hybrid": _base(["/workspace/code/runs/arm2_v3_lesion_hybrid/reports.csv"]),
        # Arm-3 (this study) — global bake-off predictions; CSVs from vlm-v-novtoken-rrg/scripts/arm3/preds_to_csv.py
        "arm3_global_siglip2": _base([f"{EV}/arm3_global_siglip2/reports.csv"]),
        "arm3_global_medsiglip": _base([f"{EV}/arm3_global_medsiglip/reports.csv"]),
        # Arm-3 GLOBAL token-count ablation (K = j^3 avg-pooled tokens; K=1 == the two configs above)
        "arm3_global_siglip2_k64": _base([f"{EV}/arm3_global_siglip2_k64/reports.csv"]),
        "arm3_global_siglip2_k512": _base([f"{EV}/arm3_global_siglip2_k512/reports.csv"]),
        "arm3_global_medsiglip_k64": _base([f"{EV}/arm3_global_medsiglip_k64/reports.csv"]),
        "arm3_global_medsiglip_k512": _base([f"{EV}/arm3_global_medsiglip_k512/reports.csv"]),
        # r=128 (+MLP) higher-capacity variants (K=512 / K=1728)
        "arm3_global_siglip2_k512_r128": _base([f"{EV}/arm3_global_siglip2_k512_r128/reports.csv"]),
        "arm3_global_siglip2_k1728_r128": _base([f"{EV}/arm3_global_siglip2_k1728_r128/reports.csv"]),
        "arm3_global_medsiglip_k512_r128": _base([f"{EV}/arm3_global_medsiglip_k512_r128/reports.csv"]),
        "arm3_global_medsiglip_k1728_r128": _base([f"{EV}/arm3_global_medsiglip_k1728_r128/reports.csv"]),
        # Arm-3 ANATOMICAL read-out (region tokens)
        "arm3_anatomical_siglip2": _base([f"{EV}/arm3_anatomical_siglip2/reports.csv"]),
        "arm3_anatomical_medsiglip": _base([f"{EV}/arm3_anatomical_medsiglip/reports.csv"]),
    }


# ---------------------------------------------------------------- disk cache (resumable, thread-safe)
class Cache:
    def __init__(self, path):
        self.path, self.d, self.lock = path, {}, threading.Lock()
        if os.path.isfile(path):
            for ln in open(path):
                try:
                    o = json.loads(ln)
                    self.d[o["k"]] = o["v"]
                except Exception:
                    pass
        self.fh = open(path, "a")

    def get(self, k):
        return self.d.get(k)

    def put(self, k, v):
        with self.lock:
            if k in self.d:
                return
            self.d[k] = v
            self.fh.write(json.dumps({"k": k, "v": v}) + "\n")
            self.fh.flush()


def _key(*parts):
    return hashlib.sha1("␟".join(str(p) for p in parts).encode()).hexdigest()


# ---------------------------------------------------------------- judge (vLLM chat)
class Judge:
    def __init__(self, base_url, model, timeout=180, retries=4, raise_on_miss=False):
        import requests
        self.requests, self.base_url, self.model = requests, base_url.rstrip("/"), model
        self.timeout, self.retries = timeout, retries
        self.raise_on_miss = raise_on_miss

    def chat(self, user, max_tokens=96):
        if self.raise_on_miss:
            raise RuntimeError(
                "Judge.chat() invoked while raise_on_miss=True. This means a CTFB "
                "cache miss occurred but the caller promised the cache would be "
                "complete. Investigate (likely a prediction-text mismatch vs. the "
                "cache's source)."
            )
        body = {"model": self.model, "temperature": 0.0, "top_p": 1.0, "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": user}],
                "chat_template_kwargs": {"enable_thinking": False}}
        last = None
        for i in range(self.retries):
            try:
                r = self.requests.post(self.base_url + "/chat/completions", json=body, timeout=self.timeout)
                r.raise_for_status()
                return _THINK.sub("", r.json()["choices"][0]["message"]["content"]).strip()
            except Exception as e:
                last = e
                time.sleep(1.5 * (i + 1))
        raise last


# ---- VERBATIM Appendix-B prompts (arXiv 2604.24001) ----------------------------
def extract_prompt(report, finding, attr, question, explanation, examples):
    # verbatim Phi_QA (arXiv 2604.24001 App.B) for the 78% attribute questions that carry an
    # Explanation+Example; presence questions ('abnormal', ~22%) have no attribute info, so we drop the
    # "we also provide some information" clause rather than claim info we did not supply.
    if explanation or examples:
        return (f"CT Report: {report}\nQuestion: {question}\nExplanation: {explanation}\n"
                f"Example: {examples}\n\n"
                "Given a CT report, you need to answer the given question based on the CT report. The "
                f"question is about the {attr} of {finding}. We also provide some information about {attr}, "
                f"including the explanation of {attr}, and some representative examples of {attr}. Please "
                "answer the input question based on CT report and the other information. If the CT report "
                "do not contain any information about the question, just return 'no answer'.\nAnswer:")
    return (f"CT Report: {report}\nQuestion: {question}\n\n"
            "Given a CT report, you need to answer the given question based on the CT report. Please "
            "answer the input question based on the CT report. If the CT report do not contain any "
            "information about the question, just return 'no answer'.\nAnswer:")


_COMPARE_RUBRIC = (
    "Score 1 (Correct / Fully Acceptable): The predict answer is fully correct and semantically "
    "equivalent to the reference answer, or provides a correct, more detailed version of it. Exact or "
    "Semantic Match; Correct but More Specific; Contains Correct Additional Detail. Numerical Answers: "
    "when both answers are numbers, the predict answer matches exactly or is within a very close "
    "tolerance (e.g., +/-10%) of the reference answer.\n"
    "Score 0.5 (Partially Correct): The predict answer is on the right track but is flawed by being "
    "incomplete or too general. Correct but Incomplete; Correct but Overly General. Numerical Answers: "
    "the predict answer is in the same ballpark (same order of magnitude) but outside the strict "
    "tolerance for a score of 1 (10% < difference < 30%).\n"
    "Score 0 (Incorrect): The predict answer is factually wrong, irrelevant, or fails to answer the "
    "question. Contradiction; Wrong Information; Hallucination (information not supported by the "
    "context, or states that an answer cannot be determined when the reference provides one). Numerical "
    "Answers: the predict answer is of a different order of magnitude or significantly incorrect "
    "(difference > 30%).")


def compare_prompt(question, gold, pred):
    return (_COMPARE_RUBRIC + "\n\n"
            "You are an expert evaluator for medical question answering systems. Your task is to score "
            "a predict answer against a reference answer for a given question. You must evaluate the "
            "semantic accuracy and completeness of the predict answer with the above scoring criteria. "
            "Your final output must consist of a score from the set {0, 0.5, 1}.\n\n"
            f"Question: {question}\nReference answer: {gold}\nPredict answer: {pred}\n"
            "Score (output only 0, 0.5, or 1):")


def _parse_score(txt):
    t = _THINK.sub("", txt).strip().strip("`* ")
    if t in ("1", "1.0"):
        return 1.0
    if t in ("0.5", ".5"):
        return 0.5
    if t in ("0", "0.0"):
        return 0.0
    m = re.search(r"\b(0\.5|0|1)(?:\.0)?\b", t)   # first well-formed score token
    return float(m.group(1)) if m else 0.0


def extract_answer(judge, cache, report, finding, attr, question, explanation, examples):
    if not report.strip():
        return "no answer"
    k = _key("EX", judge.model, report, question, explanation, examples)
    c = cache.get(k)
    if c is not None:
        return c
    try:
        out = judge.chat(extract_prompt(report, finding, attr, question, explanation, examples),
                         max_tokens=96)
        ans = out.strip().strip('"').split("\n")[0][:240] or "no answer"
    except Exception:
        ans = "no answer"
    cache.put(k, ans)
    return ans


def compare_score(judge, cache, question, gold, pred):
    if _is_null(pred):
        return 0.0                              # omission / blank -> 0, no judge call
    k = _key("CM", judge.model, question, gold, pred)
    c = cache.get(k)
    if c is not None:
        return float(c)
    try:
        s = _parse_score(judge.chat(compare_prompt(question, gold, pred), max_tokens=8))
    except Exception:
        s = 0.0
    cache.put(k, s)
    return s


def score_qa(judge, cache, info, report, finding, attr, question, gold):
    expl, ex = info.get((finding.strip().lower(), attr.strip().lower()), ("", ""))
    pred = extract_answer(judge, cache, report, finding, attr, question, expl, ex)
    return compare_score(judge, cache, question, gold, pred)


# ---------------------------------------------------------------- run
def run_config(name, reports, qa, vols, info, judge, cache, workers, return_per_study=False):
    tot_sum = tot_n = 0.0
    by_attr = {}
    study_scores = {v: [] for v in vols}
    study_attr = {v: {} for v in vols}      # per-study, per-canon-attribute scores (for CI bootstrap)
    lock = threading.Lock()
    t0 = time.time()

    def work(task):
        v, finding, attr, q, gold = task
        s = score_qa(judge, cache, info, reports.get(v, ""), finding, attr, q, gold)
        return v, canon_attr(attr), s

    tasks = [(v, r[0], r[1], str(r[2]), str(r[3])) for v in vols for r in qa[v]]
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, t) for t in tasks]
        for f in as_completed(futs):
            v, a, s = f.result()
            with lock:
                tot_sum += s
                tot_n += 1
                d = by_attr.setdefault(a, [0.0, 0])
                d[0] += s
                d[1] += 1
                study_scores[v].append(s)
                study_attr[v].setdefault(a, []).append(s)
                done += 1
                if done % 1000 == 0 or done == len(tasks):
                    print(f"  [{name}] {done}/{len(tasks)} QA | micro {100*tot_sum/tot_n:.1f} | "
                          f"{time.time()-t0:.0f}s", flush=True)
    micro = 100 * tot_sum / tot_n if tot_n else 0.0
    macro = 100 * sum(sum(s) / len(s) for s in study_scores.values() if s) / \
        max(1, sum(1 for s in study_scores.values() if s))
    per = {a: round(100 * s / n, 2) for a, (s, n) in sorted(by_attr.items()) if n}
    out = {"ctfinebench_acc": round(micro, 2), "micro": round(micro, 2), "macro": round(macro, 2),
           "n_qa": int(tot_n), "n_vols": len(vols), "per_attribute": per,
           "per_attribute_n": {a: n for a, (_, n) in by_attr.items()}}
    if return_per_study:
        out["per_study"] = {v: list(s) for v, s in study_scores.items() if s}
        out["per_study_by_attr"] = {v: {a: list(sl) for a, sl in d.items()}
                                    for v, d in study_attr.items() if d}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--configs", nargs="*",
                    default=["tiered", "informed", "guided", "strict", "CT-CHAT", "RadAgent", "Merlin"])
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--limit-vols", type=int, default=None, help="cap # studies (cost/anchor control)")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--out-suffix", default="", help="write ctfinebench_metrics<suffix>.json")
    a = ap.parse_args()

    qa = load_qa()
    if a.inspect:
        k = list(qa)[0]
        print(f"studies={len(qa)} | qa_total={sum(len(v) for v in qa.values())}")
        print(f"key0={k!r} recs0={json.dumps(qa[k][:3], ensure_ascii=False)}")
        return

    info = load_attr_info()
    CFG = all_configs()
    os.makedirs(CACHE_DIR, exist_ok=True)
    out_path = os.path.join(HERE, f"ctfinebench_metrics{a.out_suffix}.json")
    out = json.load(open(out_path)) if os.path.isfile(out_path) else {}

    for name in a.configs:
        reports = CFG.get(name, {})
        # FAIRNESS: score EVERY config on ALL studies (the full test set, like the paper). A study the
        # config failed to generate (e.g. RadAgent's 32) -> empty report -> every answer is NULL -> 0.
        # Excluding a model's own failures would inflate it.
        vols = sorted(qa)
        if a.limit_vols:
            vols = vols[:a.limit_vols]
        n_missing = sum(1 for v in vols if not reports.get(v, "").strip())
        judge = Judge(a.base_url, a.model)
        cache = Cache(os.path.join(CACHE_DIR, f"{a.model}.jsonl"))
        print(f"[ctfb] {name}: {len(vols)} studies, {sum(len(qa[v]) for v in vols)} QA | judge={a.model}",
              flush=True)
        out[name] = run_config(name, reports, qa, vols, info, judge, cache, a.workers)
        out[name]["judge"] = a.model
        out[name]["n_missing_reports"] = n_missing
        json.dump(out, open(out_path, "w"), indent=2)  # incremental
        p = out[name]
        print(f"  == {name:9s} CT-FineBench micro {p['micro']:.1f} / macro {p['macro']:.1f}  "
              f"(size {p['per_attribute'].get('Size','-')}, presence "
              f"{p['per_attribute'].get('Presence','-')}, n_qa {p['n_qa']}, missing {n_missing})", flush=True)
    print(f"WROTE {out_path}")
    print("ANCHOR: CT-CHAT should land near the paper's 15.8 (Qwen3 judge, 0.9 spread across scales). "
          "A large deviation => implementation/judge bug; recalibrate before trusting the deck.")


if __name__ == "__main__":
    main()
