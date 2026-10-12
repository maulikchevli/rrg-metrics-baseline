"""Study-bootstrap 95% CIs for the numbers that had none, so every number in the paper carries its spread.

1. BLEU-4 and ROUGE-L per system and for the report of another patient, both cohorts: one report per study (the
   studies of every other column), mean of the per-report scores, study bootstrap (B = 1000, seed 20261007).
   BLEU-4 is the corrected sentence-level BLEU (A0: the repository function scores a perfect n-gram precision as 0);
   ROUGE-L is the repository's LCS F1. CT-RATE: the repository tokenizer. In-house: the same metrics with a Unicode
   tokenizer (German umlauts), and only for systems that write German like the references (detected from the text);
   the others get a dash. Checked against A0's corrected BLEU and the deck's lexical CI files (CT-RATE).
2. Template collapse (A1): share of distinct reports (mean of 1/count of each study's text) and share of the most
   frequent report, with a study bootstrap of those per-study values; points checked against a1_collapse.json.
3. Image-route training-size rows: macro-F1 and rare/common-label recall with CIs from the per-study labels of
   label_scale.py (data/scale_labels.json), A1's definitions.

    python3 spread.py        (CPU, ~1 min)
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from multiprocessing import Pool

import numpy as np

import config as K
import data as D

C = K.C
for p in (C.OUT / "A1_collapse", C.OUT / "A2_label_floors"):
    sys.path.insert(0, str(p))
from run_a1 import norm  # noqa: E402
from run_a2 import boot as lboot, score as lscore  # noqa: E402

OUT = K.HERE / "data" / "spread.json"
TOK = {"ctrate": re.compile(r"[A-Za-z0-9]+"), "inhouse": re.compile(r"\w+")}
DE = {"und", "der", "die", "das", "nicht", "keine", "kein", "mit", "im", "ist", "sind", "eine", "ein", "bei", "keine"}
EN = {"the", "and", "of", "with", "no", "is", "are", "there", "a", "to"}


def lang(text: str) -> str:
    t = re.findall(r"\w+", text.lower())
    return "de" if sum(w in DE for w in t) > sum(w in EN for w in t) else "en"


def bleu4(h: list, r: list) -> float:
    """A0_audit/bleu_check.bleu_4_fixed on token lists"""
    if not h:
        return 0.0
    s = 0.0
    for n in range(1, 5):
        hg = Counter(tuple(h[i:i + n]) for i in range(len(h) - n + 1))
        rg = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
        ov = sum(min(c, rg[g]) for g, c in hg.items())
        s += 0.25 * math.log(max(ov, 1e-9) / max(sum(hg.values()), 1))
    return (1.0 if len(h) > len(r) else math.exp(1 - len(r) / max(len(h), 1))) * math.exp(s)


def rougel(h: list, r: list) -> float:
    """vlm_rrg.eval.report_metrics.rouge_l on token lists"""
    if not h or not r:
        return 0.0
    prev = [0] * (len(r) + 1)
    for a in h:
        cur = [0]
        for j, b in enumerate(r):
            cur.append(prev[j] + 1 if a == b else max(cur[j], prev[j + 1]))
        prev = cur
    lcs = prev[-1]
    return 0.0 if lcs == 0 else 2 * (lcs / len(h)) * (lcs / len(r)) / (lcs / len(h) + lcs / len(r))


def _pair(job):
    ds, h, r = job
    th, tr = TOK[ds].findall(h.lower()), TOK[ds].findall(r.lower())
    return 100 * bleu4(th, tr), 100 * rougel(th, tr)


def mean_ci(x: np.ndarray, idx: np.ndarray) -> dict:
    lo, hi = C.ci(x[idx].mean(1))
    return {"v": float(x.mean()), "lo": lo, "hi": hi}


def lexical(pool) -> dict:
    out = {}
    for ds in ("ctrate", "inhouse"):
        ref, sy = C.reports(ds)
        keys = sorted(ref)
        idx = C.boot_idx(len(keys))
        ref_lang = Counter(lang(ref[s]) for s in keys).most_common(1)[0][0]
        pair = C.chance_pairing(keys)
        jobs = {None: [ref[pair[s]] for s in keys]}
        langs = {None: ref_lang}
        for r in K.systems(ds, main=False):
            texts = [sy[r["key"]].get(s, "") for s in keys]
            langs[r["key"]] = Counter(lang(t) for t in texts if t).most_common(1)[0][0]
            if langs[r["key"]] == ref_lang:
                jobs[r["key"]] = texts
        out[ds] = {"reference_language": ref_lang, "systems": {}}
        for key, texts in jobs.items():
            sc = np.array(pool.map(_pair, [(ds, h, ref[s]) for h, s in zip(texts, keys)], chunksize=16))
            e = {"bleu": mean_ci(sc[:, 0], idx), "rouge": mean_ci(sc[:, 1], idx), "lang": langs[key]}
            if key is None:
                out[ds]["control"] = e
            else:
                out[ds]["systems"][key] = e
        for key, lg in langs.items():
            if key is not None and key not in jobs:
                out[ds]["systems"][key] = {"lang": lg}
        print(f"  {ds}: reference language {ref_lang}; scored {len(jobs) - 1} systems + control; other-language "
              f"outputs: {[k for k, lg in langs.items() if lg != ref_lang]}", flush=True)
    return out


def collapse() -> dict:
    out = {}
    for ds in ("ctrate", "inhouse"):
        ref, sy = C.reports(ds)
        keys = sorted(ref)
        idx = C.boot_idx(len(keys))
        rows = {"reference": [norm(ref[s]) for s in keys]}
        rows.update({k: [norm(sy[k].get(s, "")) for s in keys] for k, _, _ in C.systems(ds)})
        out[ds] = {}
        for k, texts in rows.items():
            cnt = Counter(texts)
            top = cnt.most_common(1)[0][0]
            uniq = np.array([1 / cnt[t] for t in texts])
            top1 = np.array([t == top for t in texts], float)
            out[ds][k] = {"unique": mean_ci(100 * uniq, idx), "top1": mean_ci(100 * top1, idx)}
    return out


def scale_rows() -> dict:
    """macro-F1 and rare/common recall with CIs for rows labeled by label_scale.py (A1's / A2's definitions)"""
    p = K.HERE / "data" / "scale_labels.json"
    if not p.exists():
        return {}
    L = json.loads(p.read_text())
    names, yt = L["names"], C.labels("ctrate", "medarc_lesion_v3")[3]
    order = D.A1["ctrate"]["label_prevalence_order"]
    k = D.A1["ctrate"]["k_list"][0]
    out = {}
    for key, yp in L["systems"].items():
        yp = np.array(yp, np.int8)
        idx = C.boot_idx(len(yp))
        b, s = lboot(yp, yt, idx), lscore(yp, yt)
        e = {"macro": {"v": 100 * s["macro_f1"], "lo": 100 * C.ci(b["macro_f1"])[0], "hi": 100 * C.ci(b["macro_f1"])[1]}}
        ri, ci_ = [names.index(x) for x in order[:k]], [names.index(x) for x in order[-k:]]
        tpb = np.stack([((yp[i] == 1) & (yt[i] == 1)).sum(0) for i in idx])
        pos = np.stack([(yt[i] == 1).sum(0) for i in idx])
        tp, ps = ((yp == 1) & (yt == 1)).sum(0), (yt == 1).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            rb, rec = tpb / pos, tp / ps
        for nm, ii in (("rare", ri), ("common", ci_)):
            lo, hi = C.ci(np.nanmean(rb[:, ii], 1))
            e[nm] = {"v": 100 * float(np.nanmean(rec[ii])), "lo": 100 * lo, "hi": 100 * hi}
        out[key] = e
    return out


def checks(res) -> list[str]:
    msgs = []
    a0 = json.loads((C.OUT / "A0_audit/bleu_check.json").read_text())
    for k, e in res["lexical"]["ctrate"]["systems"].items():
        if k in a0 and "bleu" in e and abs(e["bleu"]["v"] - a0[k]["bleu_fixed"]) > 1e-6:
            msgs.append(f"ctrate {k}: BLEU-4 {e['bleu']['v']:.2f} vs A0 corrected {a0[k]['bleu_fixed']:.2f}")
    for ds in ("ctrate", "inhouse"):
        for k, e in res["collapse"][ds].items():
            a1 = D.A1[ds]["rows"].get(k)
            if a1:
                for m in ("unique", "top1"):
                    if abs(e[m]["v"] - 100 * a1[m]) > 1e-6:
                        msgs.append(f"{ds} {k}: {m} {e[m]['v']:.2f} vs A1 {100 * a1[m]:.2f}")
    return msgs


def main():
    with Pool(64) as pool:
        res = {"lexical": lexical(pool)}
    res["collapse"] = collapse()
    res["scale"] = scale_rows()
    res["checks"] = checks(res) or ["all equal"]
    OUT.write_text(json.dumps(res, indent=1))
    print("checks:", "; ".join(res["checks"]))


if __name__ == "__main__":
    main()
