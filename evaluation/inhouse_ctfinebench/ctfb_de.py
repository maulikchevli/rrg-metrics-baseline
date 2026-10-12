#!/usr/bin/env python3
"""CT-FineBench, replicated for the German in-house cohort.

CT-FineBench (arXiv 2604.24001, csyrf/CT-FineBench) scores diagnostic FIDELITY by
question-answering: for each finding attribute it asks a question, answers it from the
candidate report (Phi_QA), and scores that answer against a GOLD answer on {0,0.5,1}
(Phi_Compare). Its published gold is keyed to CT-RATE study IDs, so it cannot score our
German studies. We replicate the *method*, not reuse the gold:

  gold[study][finding,feature]  = extract_answer(judge, GERMAN reference befund, ...)
  pred[study][finding,feature]  = extract_answer(judge, ARM report, ...)
  score                          = compare_score(judge, question, gold, pred)   # 0/0.5/1

Same fixed taxonomy (ctrate_attributes.csv: 18 thoracic findings x features + Explanation/
Examples), same VERBATIM Appendix-B Phi_QA / Phi_Compare prompts, same micro/macro
aggregation — all imported from the upstream ctfinebench_eval.py so nothing drifts. Only
the gold SOURCE changes (German befund) and the judge is the multilingual Qwen3-30B-A3B,
which reads both the German reference and the English/German arm reports. Numbers are NOT
comparable to the paper's CT-RATE CTFB (different studies/gold); the methodology is identical.

  # 1) build German gold once (judge reads the befund):
  python ctfb_de.py gold  --out gold/inhouse_qa_test.json [--limit 500]
  # 2) score an arm against that gold:
  python ctfb_de.py score --gold gold/inhouse_qa_test.json --arm global_noft \
         --reports <accnr,report csv> --out metrics/global_noft.json [--limit 500]
"""
from __future__ import annotations
import argparse, csv, json, os, sys, threading, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

# --- reuse the upstream harness verbatim (prompts, judge, rubric, caching) ------------
RW = "/workspace/code/text_route/report_writer"
sys.path.insert(0, RW)
import ctfinebench_eval as C   # noqa: E402  (Judge, Cache, extract_answer, compare_score, ...)

HERE = os.path.dirname(os.path.abspath(__file__))
ATTR_CSV = os.path.join(RW, "data", "ctfinebench", "ctrate_attributes.csv")
CTRATE_QA = os.path.join(RW, "data", "ctfinebench", "ctrate_qa_test.json")
TARGETS = "/workspace/code/text_route/inhouse/data/targets_test.csv"
PRESENCE_ATTR = "abnormal"


def taxonomy():
    """(finding -> [features]) and info{(finding_l,feat_l):(expl,examples)} from ctrate_attributes.csv."""
    feats = defaultdict(list)
    info = {}
    for r in csv.DictReader(open(ATTR_CSV, encoding="utf-8-sig")):
        f, feat = r["Finding"].strip(), r["Feature"].strip()
        if feat.lower() == PRESENCE_ATTR:
            continue
        feats[f].append(feat)
        info[(f.lower(), feat.lower())] = (r.get("Explanation", ""), r.get("Examples", ""))
    return feats, info


def question_bank():
    """(finding_l,feature_l) -> canonical (most common) question, mined from the CT-RATE gold."""
    bank = defaultdict(Counter)
    qa = json.load(open(CTRATE_QA))
    for recs in qa.values():
        for f, feat, q, _g in recs:
            bank[(f.strip().lower(), feat.strip().lower())][q] += 1
    return {k: c.most_common(1)[0][0] for k, c in bank.items()}


def presence_q(finding):
    return f"Is {finding} found in the report? Answer yes or no."


def _yn(ans):
    a = (ans or "").strip().lower()
    return "yes" if a.startswith("yes") or "yes" in a[:6] else "no"


# ======================================================================= build gold
def build_gold(judge, cache, out_path, limit=None, workers=48):
    feats, info = taxonomy()
    bank = question_bank()
    reports = {r["accnr"]: r["befund"] for r in csv.DictReader(open(TARGETS))}
    stems = sorted(reports)[: limit or None]
    print(f"[gold] {len(stems)} studies x {len(feats)} findings | judge={judge.model}", flush=True)

    gold = {}
    lock = threading.Lock()
    done = [0]

    def one(stem):
        rep = reports[stem]
        recs = []
        for finding, fl in ((f, f.lower()) for f in feats):
            pq = presence_q(finding)
            pres = _yn(C.extract_answer(judge, cache, rep, finding, PRESENCE_ATTR, pq, "", ""))
            recs.append([finding, PRESENCE_ATTR, pq, pres])
            if pres != "yes":
                continue
            for feat in feats[finding]:
                q = bank.get((fl, feat.lower()))
                if not q:
                    continue
                expl, ex = info.get((fl, feat.lower()), ("", ""))
                g = C.extract_answer(judge, cache, rep, finding, feat, q, expl, ex)
                if not C._is_null(g) and g.strip().lower() != "no answer":
                    recs.append([finding, feat, q, g])
        with lock:
            gold[stem] = recs
            done[0] += 1
            if done[0] % 200 == 0 or done[0] == len(stems):
                print(f"  [gold] {done[0]}/{len(stems)} studies "
                      f"| avg QA/study {sum(len(v) for v in gold.values())/max(1,len(gold)):.1f}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(as_completed(ex.submit(one, s) for s in stems))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(gold, open(out_path, "w"), ensure_ascii=False, indent=0)
    print(f"[gold] wrote {out_path} | {len(gold)} studies, {sum(len(v) for v in gold.values())} QA", flush=True)


# ======================================================================= score an arm
def score_arm(judge, cache, gold_path, reports_csv, arm, out_path, limit=None, workers=64):
    _, info = taxonomy()
    gold = json.load(open(gold_path))
    reports = {r["accnr"]: r["generated_report"] for r in csv.DictReader(open(reports_csv))}
    vols = [v for v in sorted(gold)[: limit or None]]
    n_missing = sum(1 for v in vols if not reports.get(v, "").strip())
    tasks = [(v, r[0], r[1], str(r[2]), str(r[3])) for v in vols for r in gold[v]]
    print(f"[score:{arm}] {len(vols)} studies, {len(tasks)} QA, {n_missing} missing reports", flush=True)

    tot_sum = tot_n = 0.0
    by_attr, study_scores = {}, {v: [] for v in vols}
    lock = threading.Lock()
    done = [0]

    def work(t):
        v, finding, attr, q, g = t
        expl, ex = info.get((finding.strip().lower(), attr.strip().lower()), ("", ""))
        pred = C.extract_answer(judge, cache, reports.get(v, ""), finding, attr, q, expl, ex)
        return v, C.canon_attr(attr), C.compare_score(judge, cache, q, g, pred)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for f in as_completed(ex.submit(work, t) for t in tasks):
            v, a, s = f.result()
            with lock:
                tot_sum += s; tot_n += 1
                d = by_attr.setdefault(a, [0.0, 0]); d[0] += s; d[1] += 1
                study_scores[v].append(s); done[0] += 1
                if done[0] % 2000 == 0 or done[0] == len(tasks):
                    print(f"  [{arm}] {done[0]}/{len(tasks)} | micro {100*tot_sum/tot_n:.1f}", flush=True)

    micro = 100 * tot_sum / tot_n if tot_n else 0.0
    macro = 100 * sum(sum(s)/len(s) for s in study_scores.values() if s) / \
        max(1, sum(1 for s in study_scores.values() if s))
    per = {a: round(100*s/n, 2) for a, (s, n) in sorted(by_attr.items()) if n}
    out = {"arm": arm, "ctfb_micro": round(micro, 2), "ctfb_macro": round(macro, 2),
           "n_qa": int(tot_n), "n_vols": len(vols), "n_missing_reports": n_missing,
           "per_attribute": per, "judge": judge.model}
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=2)
    print(f"[score:{arm}] CTFB micro {micro:.1f} / macro {macro:.1f}  (n_qa {int(tot_n)}) -> {out_path}", flush=True)


def main():
    # shared flags go on a COMMON parent so they work AFTER the subcommand
    # (`ctfb_de.py gold --base-url ...`); putting them on the top parser required them
    # BEFORE the subcommand and broke the runner ("unrecognized arguments").
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--base-url", default="http://localhost:8000/v1")
    common.add_argument("--model", default="Qwen/Qwen3-30B-A3B-FP8")
    common.add_argument("--limit", type=int, default=None)
    common.add_argument("--workers", type=int, default=64)
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gold", parents=[common])
    g.add_argument("--out", default=os.path.join(HERE, "gold/inhouse_qa_test.json"))
    s = sub.add_parser("score", parents=[common])
    s.add_argument("--gold", default=os.path.join(HERE, "gold/inhouse_qa_test.json"))
    s.add_argument("--reports", required=True); s.add_argument("--arm", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args()

    judge = C.Judge(a.base_url, a.model)
    os.makedirs(os.path.join(HERE, ".cache"), exist_ok=True)   # MUST precede Cache() — it opens the file
    cache = C.Cache(os.path.join(HERE, ".cache", f"{a.model.replace('/','_')}.jsonl"))
    if a.cmd == "gold":
        build_gold(judge, cache, a.out, a.limit, a.workers)
    else:
        score_arm(judge, cache, a.gold, a.reports, a.arm, a.out, a.limit, a.workers)


if __name__ == "__main__":
    main()
