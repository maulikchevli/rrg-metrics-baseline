"""CPU self-test of the RadMatch runner with a STUB judge (no GPU, no model): two OpenAI-compatible stub servers on
127.0.0.1 answer RadMatch's three structured calls with rule-made JSON (sentence split, word-overlap matching, a fixed
grading rule). The answers mean nothing clinically; the test checks the plumbing around the official RadMatch code:
prompts and request settings, one extraction per unique text, ids, resume, failure handling, the records, RadMatch's
own summaries and score_radmatch.py.

    _work/envs/radmatch/bin/python evaluation/radmatch/selftest_stub.py [--keep]
    python selftest_stub.py --serve PORT      one stub server (stand-in for vLLM when trying run_radmatch.sh)

Uses a handful of real pairs from inputs_ctrate.jsonl (they stay on this machine) plus four made-up fault pairs, in a
temporary folder.
"""
import hashlib
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.normpath(os.path.join(HERE, "../.."))
MODEL, KEY = "google/gemma-4-31B-it", "stub-key"
LOG, LOCK, SEEN_BAD = [], threading.Lock(), set()


def findings_of(report):
    out = []
    for s in re.split(r"(?<=[.])\s+|\n+", report):
        s = s.strip()
        if len(s) < 4:
            continue
        low = s.lower()
        normal = bool(re.search(r"\b(no|not|normal|unremarkable|without|open|natural)\b", low))
        sig = "routine" if normal else ("notable" if re.search(r"nodul|mass|effusion|consolid|enlarg|emphysem", low) else "routine")
        side = "bilateral" if "both" in low or "bilateral" in low else "left" if "left" in low else "right" if "right" in low else None
        meas = [{"value": float(v) if "." in v else int(v), "unit": u, "category": "size"}
                for v, u in re.findall(r"(\d+(?:\.\d+)?)\s*(mm|cm)\b", low)]
        out.append({"text": s if s.endswith(".") else s + ".", "clinical_status": "normal" if normal else "abnormal",
                    "clinical_significance": sig, "laterality": side, "comparison": None, "measurements": meas})
    return {"findings": out[:60]}


def words(t):
    return set(re.findall(r"[a-z]{3,}", t.lower()))


def match_of(payload):
    pred, gt = payload["pred_findings"], payload["gt_findings"]
    matches, used = [], set()
    for p in pred:
        best = max(gt, key=lambda g: len(words(p["text"]) & words(g["text"])) / max(1, len(words(p["text"]) | words(g["text"]))))
        j = len(words(p["text"]) & words(best["text"])) / max(1, len(words(p["text"]) | words(best["text"])))
        if j >= 0.4 and best["finding_id"] not in used:
            used.add(best["finding_id"])
            matches.append({"reasoning": "word overlap", "pred_id": p["finding_id"], "gt_id": best["finding_id"]})
    mp = {m["pred_id"] for m in matches}
    return {"matches": matches, "unmatched_pred": [p["finding_id"] for p in pred if p["finding_id"] not in mp],
            "unmatched_gt": [g["finding_id"] for g in gt if g["finding_id"] not in used]}


def grade_of(payload):
    out = []
    for p in payload["pairs"]:
        a, b = p["pred_finding"]["text"], p["gt_finding"]["text"]
        errs = [] if a == b else [{"dimension": "location", "reasoning": "stub rule",
                                   "severity": "major" if (len(a) + len(b)) % 3 == 0 else "minor"}]
        out.append({"pair_id": p["pair_id"], "errors": errs})
    return {"errors_per_pair": out}


class Stub(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def reply(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, {})
        if self.headers.get("Authorization") != f"Bearer {KEY}":
            return self.reply(401, {"error": "key"})
        self.reply(200, {"object": "list", "data": [{"id": MODEL, "object": "model"}]})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        time.sleep(float(os.environ.get("STUB_DELAY", 0)))  # a latency, to watch a run in progress
        if self.headers.get("Authorization") != f"Bearer {KEY}":
            return self.reply(401, {"error": "key"})
        name = req["response_format"]["json_schema"]["name"]
        user = req["messages"][-1]["content"]
        finish = "stop"
        if name == "findings_output":
            report = user.split("radiology report:\n\n", 1)[1]
            content = json.dumps(findings_of(report))
            if "ZZNOTJSON" in report:
                content = "I cannot answer"
            if "ZZCUT" in report:
                content, finish = content[: len(content) // 2], "length"
        elif name == "matching_output":
            payload = json.loads(user[user.index('{"pred_findings"'):])
            ans = match_of(payload)
            blob = json.dumps(payload)
            with LOCK:
                first_bad = "ZZBADMATCH" in blob and blob not in SEEN_BAD
                SEEN_BAD.add(blob)
            if first_bad:  # an id that does not exist: RadMatch must ask again with the list of violations
                ans["unmatched_pred"] = ans["unmatched_pred"] + ["p_999"]
            if "ZZFALLBACK" in blob:  # never valid: RadMatch must fall back to the valid subset
                ans["unmatched_gt"] = ans["unmatched_gt"] + ["gt_999"]
            content = json.dumps(ans)
        else:
            content = json.dumps(grade_of(json.loads(user)))
        with LOCK:
            LOG.append({"port": self.server.server_address[1], "name": name, "req": req,
                        "corrected": user.startswith("Your previous response was invalid")})
        n_in = sum(len(m["content"]) for m in req["messages"]) // 4
        self.reply(200, {"id": "stub", "object": "chat.completion", "created": 0, "model": MODEL,
                         "choices": [{"index": 0, "finish_reason": finish,
                                      "message": {"role": "assistant", "content": content}}],
                         "usage": {"prompt_tokens": n_in, "completion_tokens": len(content) // 4,
                                   "total_tokens": n_in + len(content) // 4,
                                   "prompt_tokens_details": {"cached_tokens": int(0.9 * n_in)}}})

    def log_message(self, *x):
        pass


def main():
    keep = "--keep" in sys.argv
    tmp = tempfile.mkdtemp(prefix="radmatch_selftest_", dir=os.environ.get("TMPDIR"))
    servers = [http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub) for _ in range(2)]
    for s in servers:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    urls = ",".join(f"http://127.0.0.1:{s.server_address[1]}/v1" for s in servers)
    keyf = os.path.join(tmp, "key")
    open(keyf, "w").write(KEY)

    # real pairs: 3 studies x {CT-CHAT, RadAgent (one empty report), control} x {obs, null}; + made-up fault pairs
    src = os.path.join(R, "runs/external_baselines/green/inputs_ctrate.jsonl")
    studies = ("valid_1000_a", "valid_1005_b", "valid_1001_a")
    rows = [r for r in map(json.loads, open(src)) if r["study"] in studies
            and r["system"] in ("CT-CHAT", "RadAgent", "Report of another patient")]
    ref = "Trachea is open. A 6 mm nodule in the right upper lobe. No pleural effusion."
    for sid, cand in (("valid_9001_a", "Trachea is open. ZZNOTJSON nodule."),
                      ("valid_9002_a", "Trachea is open. ZZCUT a 6 mm nodule in the right upper lobe."),
                      ("valid_9003_a", "Trachea is open. ZZBADMATCH 6 mm nodule in the right upper lobe. No pleural effusion."),
                      ("valid_9004_a", "Trachea is open. ZZFALLBACK 9 mm nodule in the right upper lobe.")):
        rows.append({"id": f"obs|Faulty|{sid}", "system": "Faulty", "kind": "obs", "study": sid, "reference": ref,
                     "candidate": cand})
    inputs = os.path.join(tmp, "inputs.jsonl")
    with open(inputs, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n_oc = sum(r["kind"] != "null" for r in rows)
    assert any(not r["candidate"].strip() for r in rows), "expected an empty RadAgent report among the test pairs"
    out = os.path.join(tmp, "run")
    env = {**os.environ, "RADMATCH_REQUEST_TIMEOUT_S": "30", "OPENAI_API_KEY": "must-be-dropped",
           "HTTPS_PROXY": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9"}

    def drive(*args, expect=0):
        p = subprocess.run([sys.executable, os.path.join(HERE, "radmatch_ctrate.py"), "--inputs", inputs, "--out", out,
                            *args], env=env, capture_output=True, text=True)
        if p.returncode != expect:
            print(p.stdout[-3000:], p.stderr[-3000:])
            raise SystemExit(f"driver exit {p.returncode}, expected {expect}: {args}")
        return p.stdout + p.stderr

    judge = ("--endpoints", urls, "--api-key-file", keyf, "--judge-tag", "stub", "--workers", "8")
    checks = []

    def check(name, cond, info=""):
        checks.append((name, bool(cond)))
        print(("ok   " if cond else "FAIL ") + name + (f"  [{info}]" if info and not cond else ""))

    # 0. a judge that is not on this machine is refused before anything is read or sent
    p = subprocess.run([sys.executable, os.path.join(HERE, "radmatch_ctrate.py"), "--inputs", inputs, "--out", out,
                        "--endpoints", "https://api.openai.com/v1"], env=env, capture_output=True, text=True)
    check("non-local endpoint refused", p.returncode != 0 and "not on this machine" in p.stderr and not LOG)

    o = drive(*judge, "--phase", "smoke", "--limit", "6")
    check("smoke: 6 pairs ok", "SMOKE ok=6 failed=0" in o, o[-800:])
    o = drive(*judge, "--phase", "timing", "--limit", "3")
    check("timing: summary and estimate printed", "TIMING ok=3 failed=0" in o and "ESTIMATE obs + control pairs left" in o
          and "ESTIMATE null pairs left (run only with SCOPE=all)" in o, o[-800:])
    o = drive(*judge, "--phase", "full")
    check("full (obs+control): 2 of the 4 fault pairs fail in Stage 1 (after a retry pass), 1 falls back",
          "FULL ok=2 failed=2 fallback=1 of 4 pairs" in o and "retry pass for 2" in o, o[-1500:])
    n_calls_oc = len(LOG)
    o = drive(*judge, "--phase", "full")
    retried = len(LOG) - n_calls_oc
    check("restart: only the 2 failed pairs are tried again", f"{n_oc - 2}/{n_oc} pairs done before, 2 to do" in o
          and retried == 4, f"{retried} calls; " + o[-600:])
    o = drive(*judge, "--phase", "full", "--scope", "all")
    check("scope all: null pairs added, none of them needs an extraction",
          sum(e["name"] == "findings_output" for e in LOG[n_calls_oc + retried:]) == 4 and "failed=2" in o, o[-600:])
    o = drive(*judge[:-2], "--judge-tag", "another judge", "--phase", "full", expect=4)
    check("another judge configuration in the same folder is refused", "CONFIG MISMATCH" in o)

    # requests: RadMatch's prompts and settings, unchanged
    sys.path.insert(0, HERE)
    from radmatch.llm_utils import prompts
    ex = [e for e in LOG if e["name"] == "findings_output"]
    texts = {r[k].strip() for r in rows for k in ("reference", "candidate") if r[k].strip()}
    asked = [e["req"]["messages"][-1]["content"].split("radiology report:\n\n", 1)[1] for e in ex]
    # the two failing texts are asked again in the retry pass and in the two restarts: 2 x (3 runs x 2 passes) calls
    check("Stage 1: one call per unique report text (only the 2 failing texts are asked again)",
          set(asked) == texts and len(asked) == len(texts) - 2 + 12, f"{len(asked)} calls, {len(texts)} texts")
    sysmsg = {"findings_output": prompts.PROMPT_FINDING_EXTRACTION, "matching_output": prompts.PROMPT_MATCHING,
              "attribute_errors_output": prompts.PROMPT_ATTRIBUTE_ERRORS}
    fs = {"findings_output": prompts.extraction_fewshot_messages("chest-ct"),
          "matching_output": prompts.matching_fewshot_messages("chest-ct"),
          "attribute_errors_output": prompts.attribute_errors_fewshot_messages("chest-ct")}
    good = all(e["req"]["messages"][0] == {"role": "system", "content": prompts.load_prompt(sysmsg[e["name"]])}
               and e["req"]["messages"][1:1 + len(fs[e["name"]])] == list(fs[e["name"]])
               and len(e["req"]["messages"]) == 2 + len(fs[e["name"]])
               and e["req"]["temperature"] == 0 and e["req"]["seed"] == 42 and e["req"]["model"] == MODEL
               and e["req"]["max_tokens"] == (16384 if e["name"] == "attribute_errors_output" else 32768)
               and e["req"]["response_format"]["type"] == "json_schema" for e in LOG)
    check("every request: official system prompt + chest-ct few-shots + one user turn, T 0, seed 42, json_schema", good)
    check("both endpoints used", len({e["port"] for e in LOG}) == 2)
    g = [e for e in LOG if e["name"] == "attribute_errors_output"]
    ids = {p[k]["finding_id"] for e in g for p in json.loads(e["req"]["messages"][-1]["content"])["pairs"]
           for k in ("pred_finding", "gt_finding")}
    check("finding ids are <study>_<nnn> (no system or kind in what the judge reads)",
          g and all(re.fullmatch(r"valid_\d+_[a-z]_\d{3}", i) for i in ids)
          and all(json.loads(e["req"]["messages"][-1]["content"])["series_uuid"].startswith("valid_") for e in g))
    check("Stage 2 asked again after an invalid matching", sum(e["corrected"] for e in LOG) >= 1)

    recs = {}
    for l in open(os.path.join(out, "pairs.jsonl")):
        d = json.loads(l)
        if d["status"] == "ok" or recs.get(d["id"], {}).get("status") != "ok":
            recs[d["id"]] = d
    check("a record for every pair", set(recs) == {r["id"] for r in rows})
    f1, f2, f3, f4 = (recs[f"obs|Faulty|valid_900{i}_a"] for i in (1, 2, 3, 4))
    check("unparseable Stage 1 reply -> pair failed at extract_candidate",
          f1["status"] == "failed" and f1["stage"] == "extract_candidate" and "JSON parsing failed" in f1["reason"])
    check("reply cut at max_tokens -> pair failed, cut counted", f2["status"] == "failed" and f2["usage"]["length"] >= 1)
    check("invalid matching corrected on retry", f3["status"] == "ok" and f3["match_retries"] == 1 and not f3["fallback"])
    check("matching never valid -> fallback flagged", f4["status"] == "ok" and f4["fallback"] and f4["match_retries"] == 2)
    emp = [d for d in recs.values() if d.get("empty_candidate")]
    gdir = os.path.join(out, "records", "obs", "RadAgent", "radmatch_results")
    e0 = next(d for d in emp if d["kind"] == "obs")
    gt = json.load(open(os.path.join(gdir, "findings_gt", e0["study"] + ".json")))
    miss = lambda pool: sum(f["clinical_significance"] in pool and (f["clinical_status"] != "normal"  # noqa: E731
                            or f["clinical_significance"] != "routine") for f in gt)
    t = e0["tiers"]
    check("empty candidate: no findings, no judge call, every reference finding that counts is missed",
          len(emp) == 2 and e0["n_pred"] == 0 and e0["usage"]["calls"] <= 1 and t["significant"]["fp_total"] == 0
          and t["significant"]["errors_total"] == miss(("critical", "urgent", "notable"))
          and t["all"]["errors_total"] == miss(("critical", "urgent", "notable", "routine")), str(t))
    one = next(r for r in rows if r["id"] == "obs|CT-CHAT|valid_1000_a")
    g = os.path.join(out, "records", "obs", "CT-CHAT", "radmatch_results")
    have = all(os.path.exists(os.path.join(g, d, one["study"] + ".json")) for d in
               ("findings_gt", "findings_pred", "matching", "attribute_errors", "per_report_metrics"))
    fg = json.load(open(os.path.join(g, "findings_gt", one["study"] + ".json"))) if have else []
    ref_same = fg == json.load(open(os.path.join(out, "records", "control", "Report_of_another_patient",
                                                 "radmatch_results", "findings_gt", one["study"] + ".json")))
    check("RadMatch's own record files per pair; the reference findings are shared by the systems", have and ref_same
          and list(fg[0]) == ["finding_id", "text", "clinical_status", "clinical_significance", "laterality",
                              "comparison", "measurements"] and fg[0]["finding_id"] == one["study"] + "_001")
    check("no report text left in the temporary folder", not os.listdir(os.path.join(out, "tmp_reports")))

    # RadMatch's own aggregation, then our scorer
    o = drive("--finalize")
    off = json.load(open(os.path.join(out, "official_summaries.json")))
    mean = lambda k, n: (lambda v: sum(v) / len(v))([d["tiers"]["significant"]["errors_total"]  # noqa: E731
                                                     for d in recs.values() if d["status"] == "ok" and d["kind"] == k and d["system"] == n])
    check("--finalize: official metrics_summary.json per group, sER = mean of our per-pair counts",
          all(abs(v["sER"] - mean(k, n)) < 1e-9 and v["n_failed_reports"] == 0 for k, grp in off.items() for n, v in grp.items())
          and len(off["obs"]) == 3, str(off)[:600])
    o = drive("--plan")
    check("--plan counts", f"{n_oc - 2}/{n_oc} pairs done, 2 failed" in o, o)
    score = [shutil.which("python3") or sys.executable, os.path.join(HERE, "score_radmatch.py"), "--inputs", inputs, "--run", out]
    p = subprocess.run(score, capture_output=True, text=True)
    check("scorer: complete run scored", p.returncode == 0 and "sER equals RadMatch's own metrics_summary.json for 6" in p.stdout, p.stdout[-1500:] + p.stderr[-1500:])
    print(p.stdout)
    res = json.load(open(os.path.join(out, "radmatch_ctrate.json")))
    c = res["CT-CHAT"]["sER"]
    check("scorer: score, CI, own chance level and gain per system; failed pairs counted",
          c["ci"][0] <= c["score"] <= c["ci"][1] and abs(c["gain"] - 100 * (c["null"] - c["score"]) / c["null"]) < 1e-9
          and res["Faulty"]["obs"]["failed"] == 2 and res["Faulty"]["obs"]["matching_fallback"] == 1
          and res["Faulty"]["obs"]["calls_cut_at_max_tokens"] == 1 and res["RadAgent"]["obs"]["empty_candidate"] == 1
          and abs(c["score"] - mean("obs", "CT-CHAT")) < 1e-9, str(c))
    # one more input pair without a record -> refused unless --allow-partial
    with open(inputs, "a") as f:
        f.write(json.dumps({**one, "id": "obs|New|valid_1000_a", "system": "New"}) + "\n")
    p = subprocess.run(score, capture_output=True, text=True)
    p2 = subprocess.run(score + ["--allow-partial"], capture_output=True, text=True)
    check("scorer: refuses an incomplete run unless --allow-partial", p.returncode != 0 and "incomplete: 1 pairs" in p.stderr
          and p2.returncode == 0, p.stderr[-500:] + p2.stderr[-800:])
    # a changed report makes its old record stale
    lines = [json.loads(l) for l in open(inputs)]
    lines[0]["candidate"] += " Changed."
    with open(inputs, "w") as f:
        for r in lines:
            f.write(json.dumps(r) + "\n")
    p3 = subprocess.run(score + ["--allow-partial"], capture_output=True, text=True)
    check("a changed report is judged again (stale record ignored)", "1 records of changed reports" in p3.stdout, p3.stdout[:300])

    bad = [n for n, okk in checks if not okk]
    print(f"\nSELFTEST {'passed' if not bad else 'FAILED'}: {len(checks) - len(bad)}/{len(checks)} checks; stub calls {len(LOG)}"
          + (f"; failed: {bad}" if bad else "") + (f"; kept {tmp}" if keep else ""))
    for s in servers:
        s.shutdown()
    if not keep:
        shutil.rmtree(tmp, ignore_errors=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    if "--serve" in sys.argv:  # a stub server alone (run_radmatch.sh SERVER_CMD, to try the launcher without a GPU)
        KEY = os.environ.get("VLLM_API_KEY", KEY)
        port = int(sys.argv[sys.argv.index("--serve") + 1])
        http.server.ThreadingHTTPServer(("127.0.0.1", port), Stub).serve_forever()
    main()
