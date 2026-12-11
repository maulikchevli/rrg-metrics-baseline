"""RadMatch 0.3.9 (Corbiere et al., arXiv 2609.01470, github.com/raidium-med/RadMatch @ f093bbf) on our CT-RATE report
pairs, with a LOCAL judge: one OpenAI-compatible vLLM server per GPU (run_radmatch.sh starts them), all on 127.0.0.1.

    python radmatch_ctrate.py --endpoints http://127.0.0.1:18300/v1,... --api-key-file F [--scope obs+control|all]
                              [--phase smoke|timing|full] [--limit N] [--workers W]
    python radmatch_ctrate.py --plan        counts only (no judge needed)
    python radmatch_ctrate.py --dump-schemas F   RadMatch's three structured requests, for check_judge_env.py
    python radmatch_ctrate.py --finalize    official metrics_summary.json per system from the stored records (no judge)

Every LLM step is the official RadMatch code, called per report (Stage 1) or per pair (Stages 2 and 3):
  Stage 1  finding_extraction.inference._extract_one_report   one call per UNIQUE report text (see below)
  Stage 2  radmatch.match_findings                             one call per pair (+ up to 2 corrected retries)
  Stage 3  radmatch.score_pair                                 comparators + one call per <= 10 matched pairs that need
                                                               the judge, then the verdicts and the per-tier error counts
Only the scheduling is ours:
- Stage 1 reads one report on its own, so its result is cached by the report text (extract.jsonl): the 1,564
  references are extracted once for all systems, a candidate once for its "obs" and its "null" pair, and the "control"
  candidates are references. Finding ids are then assigned per pair exactly as RadMatch does (`<series>_<nnn>`, with
  the study id as series; the series name carries neither the system nor the kind of the pair).
- An EMPTY candidate has no findings (RadMatch drops an empty file; the paper scores its "Empty report" row as
  silence, which is what an empty finding list gives): every reference finding that counts is then missed.
- No study indication is passed (inputs hold the findings sections only).
- Order: all "obs" and "control" pairs study by study, then the "null" pairs. Resumable by pair id + the hash of the
  two texts, whatever the number of GPUs.
Records: records/<kind>/<system>/radmatch_results/{findings_gt,findings_pred,matching,attribute_errors,
per_report_metrics}/<study>.json in RadMatch's own layout (its dashboard and `radmatch score` read them), and one
summary line per pair in pairs.jsonl (read by score_radmatch.py).
"""
import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.normpath(os.path.join(HERE, "../.."))

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", default=os.path.join(R, "runs/external_baselines/green/inputs_ctrate.jsonl"))
ap.add_argument("--out", default=os.path.join(R, "runs/evaluation/radmatch"))
ap.add_argument("--endpoints", default="", help="comma-separated http://127.0.0.1:PORT/v1 (one per GPU)")
ap.add_argument("--api-key-file", default="")
ap.add_argument("--model", default="google/gemma-4-31B-it", help="served model name (RadMatch's `local:<name>`)")
ap.add_argument("--fewshot", default="chest-ct")
ap.add_argument("--scope", default="obs+control", choices=["obs+control", "all"])
ap.add_argument("--phase", default="full", choices=["smoke", "timing", "full"])
ap.add_argument("--limit", type=int, default=0, help="pairs to do in this call (0 = all that are left)")
ap.add_argument("--workers", type=int, default=32, help="pairs in flight (about 32 per GPU)")
ap.add_argument("--judge-tag", default="", help="how the judge is served (weights, precision, vLLM); stamped")
ap.add_argument("--retry-degraded", action="store_true", help="redo pairs whose matching fell back (RadMatch's flag)")
ap.add_argument("--plan", action="store_true")
ap.add_argument("--dump-schemas", default="", help="write RadMatch's three requests (for check_judge_env.py), then exit")
ap.add_argument("--finalize", action="store_true")
a = ap.parse_args()

# ---- nothing leaves this machine: loopback endpoints only, no hosted-API credentials, no proxy, no telemetry -------
HOSTED = ("OPENAI_", "AZURE_OPENAI_", "ANTHROPIC_", "MISTRAL_")
for k in list(os.environ):
    if k.upper().startswith(HOSTED) or k.upper() in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        del os.environ[k]
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost,::1"
os.environ["OTEL_SDK_DISABLED"] = "true"
ENDPOINTS = [u.strip().rstrip("/") for u in a.endpoints.split(",") if u.strip()]
for u in ENDPOINTS:
    if urllib.parse.urlparse(u).hostname not in ("127.0.0.1", "localhost", "::1"):
        sys.exit(f"refused: judge endpoint {u} is not on this machine (report text must stay local)")
# ---- the judge settings of the paper (App. A.1: open judges at T = 0; RadMatch's own defaults otherwise) -----------
os.environ["RADMATCH_LOCAL_TEMPERATURE"] = "0"
os.environ["RADMATCH_LOCAL_SEED"] = "42"
os.environ.pop("RADMATCH_MAX_TOKENS", None)  # default 32768 (16384 for Stage 3b)
# per-call timeouts (180 s by default: Stage 1 180 s, Stage 2 540 s, Stage 3b 60 s) count the time a call waits in the
# server queue; 600 s keeps a busy shared GPU from turning into timeouts (a timeout fails a pair or splits a chunk)
os.environ.setdefault("RADMATCH_REQUEST_TIMEOUT_S", "600")

import logging  # noqa: E402

import radmatch  # noqa: E402
from radmatch import constants, io as rio  # noqa: E402
from radmatch.finding_extraction import extract_utils, inference as fx  # noqa: E402
from radmatch.llm_utils import llm_clients, prompts  # noqa: E402
from radmatch.matching import inference as mx  # noqa: E402
from radmatch.matching.utils import MATCHING_SCHEMA  # noqa: E402
from radmatch.scoring import inference as sx, pipeline as sp  # noqa: E402

VERSION = "0.3.9"
if radmatch.__version__ != VERSION:
    sys.exit(f"radmatch {radmatch.__version__} is installed; this runner is pinned to {VERSION}")
logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s", datefmt="%F %T")
if a.dump_schemas:  # what RadMatch will ask of the server: response_format and max_tokens of its three calls
    reqs = {"findings_output": (fx._FINDINGS_SCHEMA, constants.MAX_TOKENS),
            "matching_output": (MATCHING_SCHEMA, constants.MAX_TOKENS),
            "attribute_errors_output": (sx._ATTRIBUTE_ERRORS_SCHEMA, sx._MAX_TOKENS_ATTRIBUTE_ERRORS)}
    assert all(rf["json_schema"]["name"] == n for n, (rf, _) in reqs.items())
    json.dump({n: {"model": a.model, "response_format": rf, "max_tokens": mt} for n, (rf, mt) in reqs.items()},
              open(a.dump_schemas, "w"), indent=1)
    sys.exit(0)
JUDGE = f"local:{a.model}"
PAIRS = os.path.join(a.out, "pairs.jsonl")
EXTRACT = os.path.join(a.out, "extract.jsonl")
CONFIG = os.path.join(a.out, "run_config.json")
TIER_KEYS = ("errors_total", "fn_total", "fp_total", "fn_mis_total", "fn_inc_total", "fp_spu_total", "fp_inc_total",
             "findings_total", "gt_total", "recall_hits", "pred_total", "precision_hits")


def say(*x):
    print(time.strftime("%F %T"), *x, flush=True)


def text_key(t):
    return hashlib.sha256(t.strip().encode("utf-8")).hexdigest()[:24]


def slug(system):
    return re.sub(r"[^A-Za-z0-9.+-]+", "_", system).strip("_")


# ---- pairs, in the order they are run --------------------------------------------------------------------------------
rows = [json.loads(l) for l in open(a.inputs)]
assert len({r["id"] for r in rows}) == len(rows), "duplicate pair ids in the inputs"
assert len({slug(r["system"]) for r in rows}) == len({r["system"] for r in rows}), "two systems share a folder name"
for r in rows:
    r["ref_key"], r["cand_key"] = text_key(r["reference"]), text_key(r["candidate"])
rows.sort(key=lambda r: (r["kind"] == "null", r["study"], r["kind"] != "control", r["system"]))
in_scope = [r for r in rows if a.scope == "all" or r["kind"] != "null"]


def group_dir(r):
    return Path(a.out) / "records" / r["kind"] / slug(r["system"]) / constants.RESULTS_DIR


def load_pairs():
    """last record per pair id that belongs to the current texts; an ok record is never replaced by a failed one"""
    cur = {r["id"]: (r["ref_key"], r["cand_key"]) for r in rows}
    last = {}
    if os.path.exists(PAIRS):
        for l in open(PAIRS):
            try:
                d = json.loads(l)
            except Exception:
                continue  # a line cut by a kill
            if cur.get(d.get("id")) != (d.get("ref"), d.get("cand")):
                continue  # unknown pair, or its reports changed since
            if d["status"] == "ok" or last.get(d["id"], {}).get("status") != "ok":
                last[d["id"]] = d
    return last


def is_done(d):
    return d is not None and d["status"] == "ok" and not (a.retry_degraded and d.get("fallback"))


def load_extractions():
    ok = {}
    if os.path.exists(EXTRACT):
        for l in open(EXTRACT):
            try:
                d = json.loads(l)
            except Exception:
                continue
            if d.get("status") == "ok":
                ok[d["key"]] = d["findings"]
    return ok


def judge_config():
    """what decides a judgment: mixed configurations in one output folder are refused"""
    fs = a.fewshot
    return {
        "radmatch_version": VERSION, "judge": JUDGE, "judge_served_as": a.judge_tag, "fewshot": fs,
        "reasoning": "none", "indication": None, "temperature": 0.0, "seed": 42, "max_tokens": constants.MAX_TOKENS,
        "prompt_hash": {p: prompts.prompt_fingerprint(p) for p in (
            prompts.PROMPT_FINDING_EXTRACTION, prompts.PROMPT_MATCHING, prompts.PROMPT_ATTRIBUTE_ERRORS)},
        "fewshot_hash": {"extraction": rio.fingerprint(prompts.extraction_fewshot_messages(fs)),
                         "matching": rio.fingerprint(prompts.matching_fewshot_messages(fs)),
                         "attribute_errors": rio.fingerprint(prompts.attribute_errors_fewshot_messages(fs))},
        "schema_hash": {"extraction": rio.fingerprint(fx._FINDINGS_SCHEMA), "matching": rio.fingerprint(MATCHING_SCHEMA),
                        "attribute_errors": rio.fingerprint(sx._ATTRIBUTE_ERRORS_SCHEMA)},
        "empty_candidate": "no findings", "series": "study id",
    }


# ---- --plan: counts only ---------------------------------------------------------------------------------------------
def plan_counts(todo, ex_ok):
    texts = {k for r in todo for k, t in ((r["ref_key"], r["reference"]), (r["cand_key"], r["candidate"]))
             if t.strip() and k not in ex_ok}
    return {"pairs": len(todo), "extractions": len(texts),
            "matchings": sum(bool(r["candidate"].strip()) for r in todo)}


if a.plan:
    last, ex_ok = load_pairs(), load_extractions()
    seen, short = set(ex_ok), []
    for name, sel in (("obs+control", [r for r in rows if r["kind"] != "null"]),
                      ("null", [r for r in rows if r["kind"] == "null"])):
        ok = sum(is_done(last.get(r["id"])) for r in sel)
        failed = sum(last.get(r["id"], {}).get("status") == "failed" for r in sel)
        fb = sum(bool(last.get(r["id"], {}).get("fallback")) for r in sel)
        left = plan_counts([r for r in sel if not is_done(last.get(r["id"]))], seen)
        seen |= {k for r in sel for k in (r["ref_key"], r["cand_key"])}  # null texts are obs or control texts
        print(f"{name:12s} {ok}/{len(sel)} pairs done, {failed} failed, {fb} with a matching fallback; left: "
              f"{left['extractions']} extractions, {left['matchings']} matchings")
        short.append(f"{name} {ok}/{len(sel)} pairs judged, {failed} failed")
    oc = sum(not is_done(last.get(r["id"])) for r in rows if r["kind"] != "null")
    print(f"LEFT obs+control={oc} all={sum(not is_done(last.get(r['id'])) for r in rows)}")
    print("SUMMARY " + "; ".join(short))
    print(f"unique report texts extracted: {len(ex_ok)}; empty candidates in the inputs: "
          f"{sum(not r['candidate'].strip() for r in rows)}")
    sys.exit(0)


# ---- the judge: RadMatch's own local client, one per endpoint, least-busy first ---------------------------------------
class NoJudge(llm_clients.Client):
    """--finalize aggregates cached records; a call would mean a stale record"""

    def complete(self, *args, **kw):
        raise RuntimeError("no judge in --finalize: this record is not cached")


STAGE = {"findings_output": "extract", "matching_output": "match", "attribute_errors_output": "grade"}
ZERO = {"calls": 0, "sec": 0.0, "prompt": 0, "completion": 0, "cached": 0, "length": 0, "errors": 0}
GSTAT = {s: dict(ZERO) for s in ("extract", "match", "grade")}
GLOCK = threading.Lock()
TLS = threading.local()


def record_call(kw, resp, sec):
    stage = STAGE.get(((kw.get("response_format") or {}).get("json_schema") or {}).get("name"), "extract")
    u = getattr(resp, "usage", None)
    d = {"calls": 1, "sec": sec, "prompt": int(getattr(u, "prompt_tokens", 0) or 0),
         "completion": int(getattr(u, "completion_tokens", 0) or 0),
         "cached": int(getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0),
         "length": int(resp is not None and bool(resp.choices) and resp.choices[0].finish_reason == "length"),
         "errors": int(resp is None)}
    with GLOCK:
        for k, v in d.items():
            GSTAT[stage][k] += v
    mine = getattr(TLS, "usage", None)
    if mine is not None:
        for k, v in d.items():
            mine[k] += v


class Endpoint:
    def __init__(self, url, key, model):
        os.environ["RADMATCH_LOCAL_BASE_URL"], os.environ["RADMATCH_LOCAL_API_KEY"] = url, key
        # RadMatch's client as it builds it: temperature 0, seed 42, json_schema response_format, no SDK retries
        self.client = llm_clients.LocalOpenAIClient(model=model, max_tokens=constants.MAX_TOKENS, reasoning="none")
        self.url, self.key, self.inflight, self.last = url, key, 0, 0
        host = urllib.parse.urlparse(str(self.client._client.base_url)).hostname
        assert host in ("127.0.0.1", "localhost", "::1"), f"client points at {host}"
        completions = self.client._client.chat.completions
        create = completions.create

        def recorded(**kw):  # same request, same response; only token counts and finish reasons are noted
            t = time.time()
            try:
                resp = create(**kw)
            except Exception:
                record_call(kw, None, time.time() - t)
                raise
            record_call(kw, resp, time.time() - t)
            return resp

        completions.create = recorded
        assert self.client._client.chat.completions.create is recorded

    def get(self, path, timeout=10):
        req = urllib.request.Request(self.url.rsplit("/v1", 1)[0] + path, headers={"Authorization": f"Bearer {self.key}"})
        return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout).read()

    def healthy(self):
        try:
            self.get("/health")
            return True
        except Exception:
            return False


class Pool(llm_clients.Client):
    """`model` and `reasoning` are those of RadMatch's local client, so its cache stamps are the official ones"""

    def __init__(self, endpoints, model):
        super().__init__(model=model, max_tokens=constants.MAX_TOKENS, reasoning="none")
        self.eps, self.lock, self.n = endpoints, threading.Lock(), 0

    def complete(self, messages, response_format=None, max_tokens=None, timeout=None):
        with self.lock:
            ep = min(self.eps, key=lambda e: (e.inflight, e.last))
            self.n += 1
            ep.inflight, ep.last = ep.inflight + 1, self.n
        try:
            return ep.client.complete(messages=messages, response_format=response_format, max_tokens=max_tokens,
                                      timeout=timeout)
        finally:
            with self.lock:
                ep.inflight -= 1


# ---- --finalize: RadMatch's own dataset summary per system, from the cached records ----------------------------------
if a.finalize:
    logging.getLogger().setLevel(logging.ERROR)
    out = {}
    for kind in ("obs", "control", "null"):
        for system in sorted({r["system"] for r in rows if r["kind"] == kind}):
            g = Path(a.out) / "records" / kind / slug(system) / constants.RESULTS_DIR
            if not (g / constants.PER_REPORT_METRICS_DIR).is_dir():
                continue
            s = sp.score_dataset(
                findings_gt_dir=g / constants.FINDINGS_GT_DIR, findings_pred_dir=g / constants.FINDINGS_PRED_DIR,
                matching_dir=g / constants.MATCHING_DIR, output_dir=g, llm_judge=JUDGE, fewshot=a.fewshot, workers=8,
                client_factory=lambda model, reasoning: NoJudge(model=a.model, max_tokens=constants.MAX_TOKENS,
                                                                reasoning="none"))
            m = s["metadata"]
            out.setdefault(kind, {})[system] = {
                "n_reports": m["n_reports"], "n_failed_reports": m["n_failed_reports"],
                "sER": s["tiers"]["significant"]["errors_per_report"], "aER": s["tiers"]["all"]["errors_per_report"],
                "summary": str(g / constants.SUMMARY_FILE)}
            say(f"official summary {kind:7s} {system:28s} n {m['n_reports']:5d} (+{m['n_failed_reports']} not cached)"
                f"  sER {out[kind][system]['sER']:.3f}  aER {out[kind][system]['aER']:.3f}")
    json.dump(out, open(os.path.join(a.out, "official_summaries.json"), "w"), indent=1)
    say(f"FINALIZE groups={sum(len(v) for v in out.values())} -> {os.path.join(a.out, 'official_summaries.json')}")
    sys.exit(0)


# ---- run ---------------------------------------------------------------------------------------------------------------
if not ENDPOINTS:
    sys.exit("--endpoints is required (run_radmatch.sh starts the judge servers and passes them)")
os.makedirs(a.out, exist_ok=True)
cfg = judge_config()
if os.path.exists(CONFIG):
    old = json.load(open(CONFIG))
    diff = sorted(k for k in set(cfg) | set(old) if cfg.get(k) != old.get(k))
    if diff:
        say(f"CONFIG MISMATCH: {a.out} holds results of another judge configuration; differing: {diff}\n"
            f"  stored: { {k: old.get(k) for k in diff} }\n  now:    { {k: cfg.get(k) for k in diff} }\n"
            f"  use another OUT folder, or move the old one away")
        sys.exit(4)
else:
    json.dump(cfg, open(CONFIG, "w"), indent=1)

key = open(a.api_key_file).read().strip() if a.api_key_file else "EMPTY"
EPS = [Endpoint(u, key, a.model) for u in ENDPOINTS]
for e in EPS:
    try:
        served = [m["id"] for m in json.loads(e.get("/v1/models"))["data"]]
    except Exception as err:  # noqa: BLE001
        sys.exit(f"judge server {e.url} does not answer: {err!r}")
    if a.model not in served:
        sys.exit(f"{e.url} serves {served}, not {a.model}")
POOL = Pool(EPS, a.model)
FEWSHOT_X = prompts.extraction_fewshot_messages(a.fewshot)
MATCH_CFG = mx._matching_config(JUDGE, a.fewshot, "none")
MCTX = mx.MatchingContext(client=POOL, fewshot=a.fewshot, max_validation_retries=mx.DEFAULT_MAX_RETRIES)
SCTX = {}
TMP = Path(a.out) / "tmp_reports"
TMP.mkdir(exist_ok=True)
ABORT = threading.Event()


class PairFailure(Exception):
    pass


class Extractions:
    """Stage 1 once per unique report text; a second request for a text in flight waits for the first"""

    def __init__(self):
        self.ok, self.failed, self.inflight, self.lock = load_extractions(), {}, {}, threading.Lock()
        self.f = open(EXTRACT, "a")

    def get(self, text):
        text = text.strip()
        if not text:
            return []
        k = text_key(text)
        with self.lock:
            if k in self.ok:
                return self.ok[k]
            if k in self.failed:
                raise PairFailure(self.failed[k])
            fut = self.inflight.get(k)
            owner = fut is None
            if owner:
                fut = self.inflight[k] = concurrent.futures.Future()
        if not owner:
            return fut.result()
        p = TMP / f"{k}.txt"
        try:
            p.write_text(text, encoding="utf-8")
            res = fx._extract_one_report(p, POOL, FEWSHOT_X, "")  # official Stage 1 for one report
            if res.failure is not None or res.findings is None:
                f = res.failure
                raise PairFailure(f"{f.reason if f else 'no findings returned'}"
                                  + (f" | reply: {f.raw_response[:300]!r}" if f and f.raw_response else ""))
            # ids are assigned per pair below; keep the six extracted fields in RadMatch's order
            findings = [{x: f[x] for x in extract_utils.EXTRACTED_FINDING_FIELDS} for f in res.findings]
        except Exception as e:  # noqa: BLE001
            err = e if isinstance(e, PairFailure) else PairFailure(f"{type(e).__name__}: {e}")
            with self.lock:
                self.failed[k] = str(err)
                del self.inflight[k]
                self.f.write(json.dumps({"key": k, "status": "failed", "reason": str(err)[:600]}) + "\n")
                self.f.flush()
            fut.set_exception(err)
            raise err from None
        finally:
            p.unlink(missing_ok=True)
        with self.lock:
            self.ok[k] = findings
            del self.inflight[k]
            self.f.write(json.dumps({"key": k, "status": "ok", "findings": findings}, ensure_ascii=False) + "\n")
            self.f.flush()
        fut.set_result(findings)
        return findings


def with_ids(findings, series):
    """RadMatch's ids (`extract_findings_list`): <series>_<nnn>, counted from 1, on both sides"""
    return [{"finding_id": f"{series}_{i:03d}", **f} for i, f in enumerate(findings, 1)]


def process(r):
    if ABORT.is_set():
        return None
    t0, stage = time.time(), "extract_reference"
    TLS.usage = dict(ZERO)
    base = {"id": r["id"], "system": r["system"], "kind": r["kind"], "study": r["study"], "ref": r["ref_key"],
            "cand": r["cand_key"]}
    try:
        series, g = r["study"], group_dir(r)
        if not r["reference"].strip():
            raise PairFailure("empty reference")
        gt_raw = EX.get(r["reference"])
        stage = "extract_candidate"
        pred_raw = EX.get(r["candidate"])
        gt_path = g / constants.FINDINGS_GT_DIR / f"{series}.json"
        pred_path = g / constants.FINDINGS_PRED_DIR / f"{series}.json"
        rio.save_json(with_ids(gt_raw, series), gt_path)
        rio.save_json(with_ids(pred_raw, series), pred_path)
        # from here on as match_dataset / score_dataset do for one series
        gt = [extract_utils.validate_and_normalize_finding(f) for f in rio.load_json(gt_path, raise_on_error=True)]
        pred = [extract_utils.validate_and_normalize_finding(f) for f in rio.load_json(pred_path, raise_on_error=True)]
        stage = "match"
        stamps = {"matching_config": MATCH_CFG, "findings_fingerprint": mx._findings_fingerprint(gt, pred, "")}
        mpath = g / constants.MATCHING_DIR / f"{series}.json"
        if not mx._matching_cache_valid(mpath, stamps, a.retry_degraded):
            rio.save_json({**mx.match_findings(pred, gt, series, MCTX, ""), **stamps}, mpath)
        matching = rio.load_json(mpath, raise_on_error=True)
        stage = "score"
        res = sp.score_pair(matching, pred, gt, series, SCTX[str(g)], "")
        summ = rio.load_json(g / constants.PER_REPORT_METRICS_DIR / f"{series}.json", raise_on_error=True)
        judged = sum(sx.needs_judge(next(f for f in pred if f["finding_id"] == m["pred_id"]),
                                    next(f for f in gt if f["finding_id"] == m["gt_id"])) for m in matching["matches"])
        rec = {**base, "status": "ok", "empty_candidate": not r["candidate"].strip(), "n_gt": len(gt),
               "n_pred": len(pred), "n_matches": len(matching["matches"]), "n_judged": judged,
               "fallback": bool(matching.get("validation_fallback")), "match_retries": int(matching.get("retries", 0)),
               "tiers": {n: {k: t[k] for k in TIER_KEYS} for n, t in summ["tiers"].items()},
               "muc": summ["muc_counts"],
               "attr": {d: {"minor": int(b["minor"]), "major": int(b["major"])}
                        for d, b in summ["attribute_breakdown"].items() if b["minor"] or b["major"]},
               "n_records": len(res["muc_records"])}
    except Exception as err:  # noqa: BLE001
        rec = {**base, "status": "failed", "stage": stage, "reason": f"{type(err).__name__}: {err}"[:600]}
        if not all(ep.healthy() for ep in EPS):  # a dead server, not a bad pair: stop, keep the pair for a restart
            ABORT.set()
            return None
    rec["usage"] = {k: (round(v, 2) if k == "sec" else v) for k, v in TLS.usage.items()}
    rec["sec"] = round(time.time() - t0, 2)
    return rec


def run(todo, label):
    """one pass over `todo`; returns the records written"""
    done, t0, last_say = [], time.time(), [time.time()]
    with open(PAIRS, "a") as f, concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futs = [pool.submit(process, r) for r in todo]
        streak = 0
        for fu in concurrent.futures.as_completed(futs):
            rec = fu.result()
            if rec is None:
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done.append(rec)
            streak = streak + 1 if rec["status"] == "failed" else 0
            if streak >= 200:  # one failed reference extraction alone fails the 19 neighbouring pairs of its study
                say(f"ABORT: {streak} pairs failed in a row; last: {rec.get('stage')}: {rec.get('reason')}")
                ABORT.set()
            if a.phase == "smoke":
                s = rec.get("tiers", {}).get("significant", {})
                say(f"SMOKE {rec['id'][:60]:60s} {rec['status']}" + (
                    f" findings ref {rec['n_gt']} cand {rec['n_pred']} matches {rec['n_matches']} judged "
                    f"{rec['n_judged']} | sER {s['errors_total']} (sFN {s['fn_total']} sFP {s['fp_total']}) aER "
                    f"{rec['tiers']['all']['errors_total']} | fallback {rec['fallback']} | calls "
                    f"{rec['usage']['calls']} in {rec['usage']['prompt']} out {rec['usage']['completion']} tokens, "
                    f"{rec['sec']} s" if rec["status"] == "ok" else f" {rec['stage']}: {rec['reason']}"))
            if time.time() - last_say[0] > 60 or len(done) == len(todo):
                last_say[0] = time.time()
                rate = len(done) / (time.time() - t0)
                bad = sum(d["status"] == "failed" for d in done)
                say(f"{label}: {len(done)}/{len(todo)} pairs ({bad} failed, "
                    f"{sum(bool(d.get('fallback')) for d in done)} fallback), {rate:.2f} pairs/s, eta "
                    f"{(len(todo) - len(done)) / max(rate, 1e-9) / 3600:.2f} h")
    return done, time.time() - t0


def estimate(left, n_done, wall, name, extracted):
    """remaining wall time from the call latencies of this pass: at the concurrency reached in it (upper bound) and
    at the worker count (lower bound)"""
    lat = {s: GSTAT[s]["sec"] / max(GSTAT[s]["calls"], 1) for s in GSTAT}
    c = plan_counts(left, extracted)
    grade = len(left) * GSTAT["grade"]["calls"] / max(n_done, 1)
    call_sec = c["extractions"] * lat["extract"] + c["matchings"] * lat["match"] + grade * lat["grade"]
    reached = sum(GSTAT[s]["sec"] for s in GSTAT) / max(wall, 1e-9)
    lo, hi = call_sec / max(a.workers, reached, 1e-9) / 3600, call_sec / max(reached, 1e-9) / 3600
    say(f"ESTIMATE {name}: {lo:.1f} to {hi:.1f} h on {len(EPS)} GPU(s) ({lo * len(EPS):.0f} to {hi * len(EPS):.0f} "
        f"GPU-hours) for {len(left)} pairs = {c['extractions']} extractions + {c['matchings']} matchings + about "
        f"{grade:.0f} grading calls (an estimate from the {n_done} pairs of this sample)")


EX = Extractions()
last = load_pairs()
n_before = sum(is_done(last.get(r["id"])) for r in in_scope)
todo = [r for r in in_scope if not is_done(last.get(r["id"]))]
if a.phase != "full":  # smoke and timing take pairs never tried, so a pair that keeps failing cannot block a restart
    todo = [r for r in todo if r["id"] not in last]
if a.limit:
    todo = todo[:a.limit]
for r in todo:
    g = group_dir(r)
    if str(g) not in SCTX:
        for d in (constants.FINDINGS_GT_DIR, constants.FINDINGS_PRED_DIR, constants.MATCHING_DIR):
            (g / d).mkdir(parents=True, exist_ok=True)
        SCTX[str(g)] = sp.ScoringContext(client=POOL, fewshot=a.fewshot, output_dir=g,
                                         max_score_retries=sx.DEFAULT_MAX_RETRIES)
say(f"phase {a.phase}: scope {a.scope}, {n_before}/{len(in_scope)} pairs done before, {len(todo)} to do now on "
    f"{len(EPS)} endpoint(s) with {a.workers} pairs in flight; RadMatch {VERSION}, judge {JUDGE} ({a.judge_tag}), "
    f"few-shot {a.fewshot}, T 0, seed 42, call timeout {constants.LLM_REQUEST_TIMEOUT_S:.0f} s; {len(EX.ok)} report "
    f"texts already extracted")
if not todo:
    say(f"{a.phase.upper()} nothing to do")
    sys.exit(0)

recs, wall = run(todo, a.phase)
n_first = len(recs)
if a.phase == "full" and not ABORT.is_set():
    bad = {d["id"] for d in recs if d["status"] == "failed"}
    if bad:  # one more pass over the failed pairs, like `radmatch run_all --retry-passes 2`
        say(f"retry pass for {len(bad)} failed pair(s)")
        EX.failed.clear()
        run([r for r in todo if r["id"] in bad], "retry")

now = load_pairs()
mine = [now[r["id"]] for r in todo if r["id"] in now]
ok = [d for d in mine if d["status"] == "ok"]
failed = [d for d in mine if d["status"] == "failed"]
calls = sum(v["calls"] for v in GSTAT.values())
say(f"{a.phase.upper()} ok={len(ok)} failed={len(failed)} fallback={sum(d['fallback'] for d in ok)} of {len(todo)} "
    f"pairs; first pass {wall:.0f} s ({n_first / max(wall, 1e-9):.2f} pairs/s)")
for s, v in GSTAT.items():
    say(f"  {s:7s} calls {v['calls']:6d} (errors {v['errors']}, cut at max_tokens {v['length']}), mean "
        f"{v['sec'] / max(v['calls'], 1):6.1f} s, tokens in {v['prompt'] / max(v['calls'], 1):7.0f} "
        f"(prefix-cached {100 * v['cached'] / max(v['prompt'], 1):.0f}%) out {v['completion'] / max(v['calls'], 1):6.0f}"
        f" per call")
if mine:
    say(f"  per pair: {calls / len(mine):.2f} calls, {sum(v['prompt'] for v in GSTAT.values()) / len(mine):.0f} prompt"
        f" + {sum(v['completion'] for v in GSTAT.values()) / len(mine):.0f} completion tokens; "
        f"{sum(v['completion'] for v in GSTAT.values()) / max(wall, 1e-9):.0f} completion tokens/s over all GPUs")
for d in failed[:20]:
    say(f"  failed {d['id']}: {d['stage']}: {d['reason'][:200]}")
if ABORT.is_set():
    say("ABORTED: a judge server stopped answering, or 200 pairs failed in a row; start again to resume")
    sys.exit(3)
if a.phase == "timing" and ok:
    left = [r for r in rows if not is_done(now.get(r["id"]))]
    first = [r for r in left if r["kind"] != "null"]
    estimate(first, n_first, wall, "obs + control pairs left", EX.ok)
    seen = set(EX.ok) | {k for r in first for k in (r["ref_key"], r["cand_key"])}  # null texts are among these
    estimate([r for r in left if r["kind"] == "null"], n_first, wall,
             "null pairs left" + ("" if a.scope == "all" else " (run only with SCOPE=all)"), seen)
