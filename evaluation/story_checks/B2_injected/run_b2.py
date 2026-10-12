"""B2 injected-error test (CT-RATE): which metrics react to a known location or size error.

Sample: 300 CT-RATE reference reports (findings_ref) with >= 1 located finding (loc extractor side tuple) and >= 1 linked
size (B1 extractor, class != other), seed 20261007. One rule-based string edit per copy, on the spans the extractors
found (no language model); each edit is verified by re-running the extractor on the edited sentence, else the next
candidate is tried, else the report is skipped for that edit type (counted).
  side_flip       right <-> left on one located finding (side tuples must change)
  lobe_move       upper/middle/lower (or RUL..LLL) -> another lobe of the same side (lobe tuples change, sides do not)
  size_plus_N     +N mm (N = 2, 5, 10; in the span's own unit) on one linked size (largest dimension of A x B)
  size_delete     remove one linked size (+ its connector 'measuring/of/up to ...'), finding kept
  size_insert     ' measuring 8 mm' (lymph node: 12 mm) after a positive nodule/opacity/lymph-node mention with no size
  finding_delete  remove one sentence whose own RadBERT-18 labels share a positive label with the report
  reorder         swap two random sentences (control)
Scoring: each edited copy against the unedited reference: RadBERT-18 micro-F1 / macro-F1, CRG (labels of both texts by
the same RadBERT run), BLEU-4, ROUGE-L (vlm_rrg.eval.report_metrics), location side / lobe / segment F1 (unchanged
scorer), linked-size R/P/F1 @2 mm (B1). Change = metric(edited) - metric(reference vs itself), 95% CI from a study
bootstrap (B=1000) over the reports carrying that edit.

    HF_HOME=/workspace/data/hf_cache HF_HUB_OFFLINE=1 PYTHONPATH=<repo> .venv/bin/python run_b2.py    (CPU, ~10 min)
"""
import csv
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "B1_linked_sizes", HERE.parent / "A2_label_floors"):
    sys.path.insert(0, str(p))
import common as C  # noqa: E402
import loc_extract as LE  # noqa: E402
from loc_extract import extract  # noqa: E402
from score_loc import study_counts  # noqa: E402
from size_extract import _N, _NUM_U, _SIZE, _mentions, _mm, extract_sizes  # noqa: E402
from run_b1 import by_class, metrics as size_metrics, pooled, study_vec  # noqa: E402
from run_a2 import counts as label_counts, metrics_from_counts  # noqa: E402

sys.path.insert(0, str(C.REPO))
from vlm_rrg.eval.report_metrics import bleu_4, rouge_l  # noqa: E402

N_SAMPLE = 300
EDITS = ["side_flip", "lobe_move", "size_plus_2", "size_plus_5", "size_plus_10", "size_delete", "size_insert",
         "finding_delete", "reorder"]
SENT = re.compile(r"\S.*?(?:[.!?](?=\s|$)|(?=\n)|$)", re.S)
WEIGHTS = "/workspace/checkpoints/RadBertClassifier.pth"


def spans(text):
    return [(m.start(), m.end()) for m in SENT.finditer(text) if m.group().strip()]


def linked(s):
    return [it for it in extract_sizes(s).items if it[0] != "other"]


def side_set(s):
    return {t for t in extract(s).tuples if t[1] == "side"}


def lobe_set(s):
    return {t for t in extract(s).tuples if t[1] == "lobe"}


def _order(text, rng):
    sp = spans(text)
    rng.shuffle(sp)
    return sp


# ------------------------------------------------------------------ edits (text, rng) -> (edited, detail) | None
def side_flip(text, rng):
    for a, b in _order(text, rng):
        s = text[a:b]; st = side_set(s)
        if not st:
            continue
        for m in re.finditer(r"\b(right|left)\b", s, re.I):
            w = m.group(1); nw = {"right": "left", "left": "right"}[w.lower()]
            nw = nw.capitalize() if w[0].isupper() else nw
            s2 = s[:m.start()] + nw + s[m.end():]
            if side_set(s2) != st:
                return text[:a] + s2 + text[b:], f"'{w}'->'{nw}'"
    return None


SWAP_W = {"upper": "lower", "lower": "upper", "middle": "lower", "superior": "inferior", "inferior": "superior"}
SWAP_A = {"RUL": "RLL", "RML": "RLL", "RLL": "RUL", "LUL": "LLL", "LLL": "LUL"}


def lobe_move(text, rng):
    for a, b in _order(text, rng):
        s = text[a:b]; lo = lobe_set(s)
        if not lo:
            continue
        sd = side_set(s)
        cands = [(m, SWAP_W[m.group(1).lower()]) for m in re.finditer(r"\b(upper|middle|lower|superior|inferior)(?=[\s-]+lob)", s, re.I)]
        cands += [(m, SWAP_A[m.group(1)]) for m in re.finditer(r"\b(RUL|RML|RLL|LUL|LLL)\b", s)]
        for m, nw in cands:
            w = m.group(1)
            nw = nw.capitalize() if w[0].isupper() and not w.isupper() else nw
            s2 = s[:m.start(1)] + nw + s[m.end(1):]
            if lobe_set(s2) != lo and side_set(s2) == sd:
                return text[:a] + s2 + text[b:], f"'{w}'->'{nw}'"
    return None


def _fmt(x, like):
    dec = len(like.replace(",", ".").split(".")[1]) if re.search(r"[.,]", like) else 0
    out = f"{x:.{dec}f}" if abs(round(x, dec) - x) < 1e-9 else f"{x:.{max(dec, 1)}f}"
    return out.replace(".", ",") if "," in like else out


def size_plus(delta):
    def f(text, rng):
        for a, b in _order(text, rng):
            s = text[a:b]; L = linked(s)
            if not L:
                continue
            for m in _SIZE.finditer(s):
                unit = m.group("unit"); g0 = m.start("nums")
                toks = [(t, _mm(t.group(1), t.group(2) or unit), (t.group(2) or unit)) for t in _NUM_U.finditer(m.group("nums"))]
                if not toks:
                    continue
                t, mm, u = max(toks, key=lambda x: x[1])
                cm = u.lower().startswith(("cm", "cent", "zent"))
                old = float(t.group(1).replace(",", "."))
                new = _fmt(old + (delta / 10 if cm else delta), t.group(1))
                s2 = s[:g0 + t.start(1)] + new + s[g0 + t.end(1):]
                L2 = linked(s2)
                if len(L2) == len(L) and any(abs(x[3] - (mm + delta)) < 0.06 for x in L2) and \
                        sorted(x[3] for x in L2) != sorted(x[3] for x in L):
                    return text[:a] + s2 + text[b:], f"{m.group(0)!r}: {t.group(1)}->{new}"
        return None
    return f


CONNECT = re.compile(r"(?:\s*\b(?:which\s+measures|measuring|measures|measured(?:\s+as)?|with\s+an?\s+(?:diameter|size|"
                     r"thickness|short[\s-]+axis(?:\s+diameter)?|width|length)\s+of|of\s+about|approximately|about|up\s+to|"
                     r"reaching|sized|of)\b)+\s*$", re.I)


def size_delete(text, rng):
    for a, b in _order(text, rng):
        s = text[a:b]; L = linked(s)
        if not L:
            continue
        pres = extract(s).present
        for m in _SIZE.finditer(s):
            c = CONNECT.search(s[:m.start()])
            a2 = c.start() if c else m.start()
            s2 = re.sub(r"\s{2,}", " ", s[:a2] + s[m.end():]).replace(" ,", ",").replace(" .", ".")
            if len(linked(s2)) == len(L) - 1 and extract(s2).present == pres:
                return text[:a] + s2 + text[b:], f"removed {s[a2:m.end()]!r}"
    return None


def size_insert(text, rng):
    for a, b in _order(text, rng):
        s = text[a:b]
        if _SIZE.search(s):
            continue
        cl = s.lower()
        negs = LE._neg_spans(cl)
        for st, en, _, cls in _mentions(cl):
            if cls not in ("NOD", "LN", "OPAC") or any(x <= st < y for x, y in negs):
                continue
            mm = 12 if cls == "LN" else 8
            s2 = s[:en] + f" measuring {mm} mm" + s[en:]
            if any(x[0] == cls and abs(x[3] - mm) < 1e-6 for x in linked(s2)):
                return text[:a] + s2 + text[b:], f"inserted {mm} mm after {s[st:en]!r}"
    return None


def reorder(text, rng):
    sp = spans(text)
    if len(sp) < 2:
        return None
    i, j = sorted(rng.sample(range(len(sp)), 2))
    (a1, b1), (a2, b2) = sp[i], sp[j]
    return text[:a1] + text[a2:b2] + text[b1:a2] + text[a1:b1] + text[b2:], f"swapped sentences {i} and {j}"


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    import torch
    torch.set_num_threads(64)
    from vlm_rrg.eval.radbert_ct import load_classifier, predict_labels
    model, tok = load_classifier(WEIGHTS, device="cpu")
    label = lambda texts, ml=512: predict_labels(texts, model, tok, device="cpu", batch_size=32, max_length=ml)  # noqa: E731

    ref, _ = C.reports("ctrate")
    elig = [s for s in sorted(ref) if side_set(ref[s]) and linked(ref[s])]
    sample = sorted(random.Random(C.SEED).sample(elig, N_SAMPLE))
    print(f"eligible {len(elig)} / {len(ref)}; sample {len(sample)}", flush=True)
    Y0 = label([ref[s] for s in sample])
    # finding_delete candidates: sentences whose own labels share a positive label with the report
    sent_spans = {s: spans(ref[s]) for s in sample}
    flat = [(s, k) for s in sample for k in range(len(sent_spans[s]))]
    Ys = label([ref[s][slice(*sent_spans[s][k])] for s, k in flat], 128)
    carry = {}
    for (s, k), y in zip(flat, Ys):
        if (y & Y0[sample.index(s)]).any():
            carry.setdefault(s, []).append(k)

    def finding_delete(text, rng, s):
        ks = carry.get(s, [])
        if not ks:
            return None
        k = rng.choice(ks)
        a, b = sent_spans[s][k]
        return re.sub(r"\s{2,}", " ", text[:a] + text[b:]).strip(), f"deleted sentence {k}: {text[a:b][:100]!r}"

    fns = {"side_flip": side_flip, "lobe_move": lobe_move, "size_plus_2": size_plus(2), "size_plus_5": size_plus(5),
           "size_plus_10": size_plus(10), "size_delete": size_delete, "size_insert": size_insert, "reorder": reorder}
    edited = {}
    for e in EDITS:
        for s in sample:
            rng = random.Random(f"{C.SEED}-{s}-{e}")
            r = finding_delete(ref[s], rng, s) if e == "finding_delete" else fns[e](ref[s], rng)
            if r:
                edited[(s, e)] = r
    with open(HERE / "edited_reports.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["study", "edit", "detail", "original", "edited"])
        for (s, e), (t, d) in sorted(edited.items(), key=lambda x: (EDITS.index(x[0][1]), x[0][0])):
            w.writerow([s, e, d, ref[s], t])
    keys = list(edited)
    print(f"edits applied: {len(keys)} ({time.time() - t0:.0f}s); labeling ...", flush=True)
    YE = dict(zip(keys, label([edited[k][0] for k in keys])))
    pos = {s: i for i, s in enumerate(sample)}

    res = {"n_sample": len(sample), "n_eligible": len(elig), "edits": {}}
    W_cache = {}
    for e in EDITS:
        st = [s for s in sample if (s, e) in edited]
        n = len(st)
        res["edits"][e] = {"applied": n, "skipped": len(sample) - n}
        if not n:
            continue
        yt = Y0[[pos[s] for s in st]]
        yp = np.stack([YE[(s, e)] for s in st])
        tp, fp, fn = label_counts(yp, yt)
        T = yt.size
        lex = np.array([[100 * bleu_4(edited[(s, e)][0], ref[s]), 100 * rouge_l(edited[(s, e)][0], ref[s])] for s in st])
        lex_self = np.array([[100 * bleu_4(ref[s], ref[s]), 100 * rouge_l(ref[s], ref[s])] for s in st])
        loc = np.array([[study_counts(extract(ref[s]), extract(edited[(s, e)][0]))[k] for k in ("aware_side", "aware_lobe", "aware_seg")] for s in st], float)
        loc_self = np.array([[study_counts(extract(ref[s]), extract(ref[s]))[k] for k in ("aware_side", "aware_lobe", "aware_seg")] for s in st], float)
        sz = np.stack([study_vec(by_class(extract_sizes(edited[(s, e)][0])), by_class(extract_sizes(ref[s]))) for s in st])
        sz_self = np.stack([study_vec(by_class(extract_sizes(ref[s])), by_class(extract_sizes(ref[s]))) for s in st])
        if n not in W_cache:
            W_cache[n] = np.stack([np.bincount(r, minlength=n) for r in C.boot_idx(n)]).astype(float)
        W = W_cache[n]

        def lab(wt):          # wt: (Bn, n) weights -> dict of arrays
            return metrics_from_counts(wt @ tp, wt @ fp, wt @ fn, wt.sum(1) * yt.shape[1], wt @ yt.sum(1))

        def f1(c):
            with np.errstate(invalid="ignore", divide="ignore"):
                return 100 * 2 * c[..., 0] / (2 * c[..., 0] + c[..., 1] + c[..., 2])

        def compute(wt):
            L, Ls = lab(wt), lab(wt)          # self labels: identical texts -> perfect agreement
            out = {"label micro-F1": 100 * L["micro_f1"] - 100, "label macro-F1": 100 * L["macro_f1"] - 100 * metrics_from_counts(
                       wt @ (yt * 1.0), wt @ (yt * 0.0), wt @ (yt * 0.0), wt.sum(1) * yt.shape[1], wt @ yt.sum(1))["macro_f1"],
                   "CRG": L["crg"] - 1.0}
            lx, lxs = (wt @ lex) / wt.sum(1, keepdims=True), (wt @ lex_self) / wt.sum(1, keepdims=True)
            out["BLEU-4"], out["ROUGE-L"] = lx[:, 0] - lxs[:, 0], lx[:, 1] - lxs[:, 1]
            lc = np.einsum("bn,nkc->bkc", wt, loc); lcs = np.einsum("bn,nkc->bkc", wt, loc_self)
            for k, name in enumerate(("side F1", "lobe F1", "segment F1")):
                out[name] = f1(lc[:, k]) - f1(lcs[:, k])
            P = pooled(np.einsum("bn,ncf->bcf", wt, sz)); Ps = pooled(np.einsum("bn,ncf->bcf", wt, sz_self))
            m, ms = size_metrics(P["all_linked"]), size_metrics(Ps["all_linked"])
            ml, mls = size_metrics(P["lesion"]), size_metrics(Ps["lesion"])
            out["size R@2"], out["size P@2"], out["size F1@2"] = m["R2"] - ms["R2"], m["P2"] - ms["P2"], m["F2"] - ms["F2"]
            out["lesion size R@2"] = ml["R2"] - mls["R2"]
            return out
        pt = compute(np.ones((1, n)))
        bt = compute(W)
        res["edits"][e]["delta"] = {k: {"mean": float(v[0]), "ci": C.ci(bt[k])} for k, v in pt.items()}
        print(f"  {e:15s} n={n:3d} " + "  ".join(f"{k} {v[0]:+.1f}" for k, v in pt.items()), flush=True)
    (HERE / "b2_injected.json").write_text(json.dumps(res, indent=1))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
