"""Task 3b: five candidate studies for a worked example (CT-RATE; the in-house reports are German).

A candidate is a study where a system's report has exactly the reference's 18 RadBERT labels (at least two positive)
but states a different lobe for a finding the reference localizes (finding-aware lobe codes of the same class, no
overlap) or a size of the same finding class more than 2 mm off (B1 matching). Picked: the shortest such pairs, one per
system, three from published systems and two from ours (one per route), at least two of each error type.
Writes cases.md (reference and output side by side, extracted tuples, per-study scores) and cases.json.

    python3 cases.py
"""
from __future__ import annotations

import json
import sys

import config as K
import data as D  # noqa: F401  (paths)

C = K.C
for p in (K.REPO, C.OUT / "B1_linked_sizes", C.OUT / "A0_audit"):
    sys.path.insert(0, str(p))
from bleu_check import bleu_4_fixed  # noqa: E402
from loc_extract import extract  # noqa: E402
from run_b1 import _match, by_class  # noqa: E402
from score_loc import SCORED, study_counts  # noqa: E402
from size_extract import LESION, extract_sizes  # noqa: E402
from vlm_rrg.eval.report_metrics import rouge_l  # noqa: E402


def f1(c):
    tp, fp, fn = c
    return None if 2 * tp + fp + fn == 0 else 100 * 2 * tp / (2 * tp + fp + fn)


def loc_tuples(ex) -> dict:
    out = {}
    for c, lv, code in sorted(ex.tuples):
        if c in SCORED:
            out.setdefault(c, {}).setdefault(lv, []).append(code)
    return out


def size_items(text) -> list:
    return [(c, mm, side, lobe) for c, side, lobe, mm, _ in extract_sizes(text).items]


def candidates():
    ref, sy = C.reports("ctrate")
    out = []
    for r in K.systems("ctrate"):
        L = C.labels("ctrate", r["key"])
        if L is None:
            continue
        names, studies, yp, yt = L
        for i, s in enumerate(studies):
            gen = sy[r["key"]].get(s, "")
            if s not in ref or not gen or yt[i].sum() < 2 or not (yp[i] == yt[i]).all():
                continue
            g, p = extract(ref[s]), extract(gen)
            gl, pl = loc_tuples(g), loc_tuples(p)
            lobe = [(c, gl[c]["lobe"], pl[c]["lobe"]) for c in gl if "lobe" in gl[c] and "lobe" in pl.get(c, {})
                    and not set(gl[c]["lobe"]) & set(pl[c]["lobe"])]
            gs, ps = by_class(extract_sizes(ref[s])), by_class(extract_sizes(gen))
            size = [(c, b, a) for c in LESION for a, b in _match(ps.get(c, []), gs.get(c, []), False) if abs(a - b) > 2]
            if lobe or size:
                out.append({"system": r["name"], "key": r["key"], "group": r["group"], "study": s, "ref": ref[s],
                            "gen": gen, "labels": [n for n, v in zip(names, yt[i]) if v], "lobe_diff": lobe,
                            "size_diff": size, "len": len(ref[s]) + len(gen), "g": g, "p": p})
    return out


def scores(c) -> dict:
    sc = study_counts(c["g"], c["p"])
    gs, ps = by_class(extract_sizes(c["ref"])), by_class(extract_sizes(c["gen"]))
    tp = sum(sum(abs(a - b) <= 2 for a, b in _match(ps.get(k, []), gs.get(k, []), False)) for k in LESION)
    ng, nr = sum(len(ps.get(k, [])) for k in LESION), sum(len(gs.get(k, [])) for k in LESION)
    return {"labels": f"{len(c['labels'])} positive, all 18 agree", "side F1": f1(sc["aware_side"]),
            "lobe F1": f1(sc["aware_lobe"]), "segment F1": f1(sc["aware_seg"]),
            "size P@2mm": None if not ng else 100 * tp / ng, "size R@2mm": None if not nr else 100 * tp / nr,
            "size F1@2mm": None if ng + nr == 0 else 200 * tp / (ng + nr),
            "BLEU-4": 100 * bleu_4_fixed(c["gen"], c["ref"])[0], "ROUGE-L": 100 * rouge_l(c["gen"], c["ref"])}


def pick(cands):
    chosen, used = [], set()
    pools = [("published", lambda c: c["group"] in K.PUBLISHED, 3), ("image", lambda c: c["group"] == "image", 1),
             ("text", lambda c: c["group"] == "text", 1)]
    for _, cond, k in pools:
        for c in sorted(filter(cond, cands), key=lambda c: c["len"]):
            if len([x for x in chosen if cond(x)]) >= k:
                break
            kind = "lobe" if c["lobe_diff"] else "size"
            n_kind = sum(("lobe" if x["lobe_diff"] else "size") == kind for x in chosen)
            if c["key"] in used or n_kind >= 3:
                continue
            chosen.append(c)
            used.add(c["key"])
    return chosen


def fmt_loc(t):
    return "<br>".join(f"{c}: " + "; ".join(f"{lv} {', '.join(v)}" for lv, v in d.items()) for c, d in t.items()) or "none"


def fmt_sizes(items):
    return "<br>".join(f"{c} {mm:g} mm ({side or '-'}, {lobe or '-'})" for c, mm, side, lobe in items) or "none"


def main():
    cands = candidates()
    chosen = pick(cands)
    md = ["# Worked-example candidates (CT-RATE)", "",
          f"{len(cands)} candidate (system, study) pairs: same 18 RadBERT labels as the reference (>= 2 positive), but a "
          "different lobe for a localized finding or a size of the same finding class > 2 mm off. Five picked below "
          "(shortest texts; one per system; three published systems, one per route of ours). A person picks one.", ""]
    js = []
    for i, c in enumerate(chosen, 1):
        s = scores(c)
        diff = "; ".join([f"{k} lobe: reference {', '.join(a)} vs output {', '.join(b)}" for k, a, b in c["lobe_diff"]] +
                         [f"{k} size: reference {b:g} mm vs output {a:g} mm" for k, b, a in c["size_diff"]])
        md += [f"## Candidate {i}: {c['system']}, study {c['study']}", "", f"**Disagreement:** {diff}", "",
               f"**Shared labels:** {', '.join(c['labels'])}", "",
               "| | Reference | " + c["system"] + " |", "|---|---|---|",
               f"| Report | {c['ref'].replace(chr(10), '<br>')} | {c['gen'].replace(chr(10), '<br>')} |",
               f"| Location tuples | {fmt_loc(loc_tuples(c['g']))} | {fmt_loc(loc_tuples(c['p']))} |",
               f"| Linked sizes | {fmt_sizes(size_items(c['ref']))} | {fmt_sizes(size_items(c['gen']))} |", "",
               "**Per-study scores:** " + "; ".join(f"{k} {v:.1f}" if isinstance(v, float) else f"{k} {v if v is not None else 'n/a'}"
                                                   for k, v in s.items()), ""]
        js.append({k: c[k] for k in ("system", "key", "study", "ref", "gen", "labels", "lobe_diff", "size_diff")} |
                  {"scores": s, "ref_location": loc_tuples(c["g"]), "gen_location": loc_tuples(c["p"]),
                   "ref_sizes": size_items(c["ref"]), "gen_sizes": size_items(c["gen"])})
    (K.HERE / "cases.md").write_text("\n".join(md))
    (K.HERE / "data/cases.json").write_text(json.dumps(js, indent=1, default=list))
    print(f"{len(cands)} candidates; picked: " + "; ".join(f"{c['system']} {c['study']} "
                                                          f"({'lobe' if c['lobe_diff'] else 'size'})" for c in chosen))


if __name__ == "__main__":
    main()
