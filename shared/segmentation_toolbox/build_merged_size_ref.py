#!/usr/bin/env python3
"""Merge OUR size extraction (extract.extract_findings on Findings_EN) with RadGenome's
LLM-parsed sizes into ONE union reference for CT-RATE validation, keyed by study.

Design goals (why this shape is 'most useful'):
  * UNION -> maximise recall: keep our completeness (nodes/vessels/bilateral) AND recover the
    ~7.7% edge phrasings RadGenome catches that we miss.
  * source tag {both, ours, radgenome}  -> confidence (both = agreed by two independent extractors).
  * op tag {exact, lt, max}             -> BOUNDS SURVIVE: "< 1cm node" kept as an inequality,
    "up to 8mm" as a real max, so decision-band scoring can use them (not dropped).
  * finding_type + region + laterality  -> grounded-size scoring + feeds QBA-CT.

Out: merged_size_reference.csv + a summary. Keyed by study stem (valid_<pid>_<letter>) = eval key.
Note: op is computed here from report context; it should later move into extract.py itself.
"""
import csv, re, sys, os, collections
csv.field_size_limit(10**7)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "qba_ct"))
import extract as E
try:
    from ct_ontology import canon_region
except Exception:
    canon_region = lambda a: (a.split("/")[-1], [], None)

REPORTS = "/workspace/data/ct_rate/reports/validation_reports.csv"
RG = os.path.join("/workspace/data", "radgenome", "validation_vqa_size.csv")
OUT = os.path.join(HERE, "merged_size_reference.csv")

_DIM = re.compile(r'((?:\d+(?:\.\d+)?\s*[x×]\s*)*\d+(?:\.\d+)?)\s*(mm|cm)', re.I)
BOUND = re.compile(r'(smaller than|less than|not exceed\w*|does not exceed|not reaching|below|under|no larger than|no greater than|thinner than|<)\s*$', re.I)
MAXCUE = re.compile(r'(up to|reaching|as large as|measuring up to)\s*$', re.I)

def mm_of(n, u):
    xs = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', n)]
    return max(xs) * (10.0 if u.lower() == 'cm' else 1.0) if xs else None

def parse_mm(s):
    b = None
    for m in _DIM.finditer(str(s).lower()):
        v = mm_of(m.group(1), m.group(2)); b = v if b is None else (max(b, v) if v else b)
    return b

def study(v):
    return re.sub(r'_\d+$', '', re.sub(r'\.nii\.gz$', '', str(v)))

def op_of(text, mm):
    """exact / lt / max, from the cue immediately preceding this value's mention."""
    low = text.lower()
    for m in _DIM.finditer(low):
        if mm_of(m.group(1), m.group(2)) == mm:
            pre = low[max(0, m.start()-24):m.start()]
            if BOUND.search(pre): return "lt"
            if MAXCUE.search(pre): return "max"
            return "exact"
    return "exact"

# ---- load reports deduped to one per study ----
rep = {}
for r in csv.DictReader(open(REPORTS)):
    s = study(r["VolumeName"])
    rep.setdefault(s, r.get("Findings_EN", "") or "")

# ---- load RadGenome sizes per study, DE-DUPLICATED ----
# RadGenome tags one physical finding to several anatomy granularities (e.g. a 3.5mm nodule
# linked to BOTH "lung/lung" and "right lung upper lobe"), which would double-count it. Collapse
# on (study, value_mm, finding_type): SAME size + SAME type = the same finding. We key on
# finding_type (not size alone) so that a "nodule 14mm" and a "hypodense cyst 14mm" in one study
# stay distinct. On collapse we keep the MOST SPECIFIC anatomy (longest path).
rg = collections.defaultdict(list)
_seen = {}          # (study, round(mm,1), ftype) -> index into rg[study]
_rg_dups = 0
for r in csv.DictReader(open(RG)):
    mm = parse_mm(r["Size"])
    if mm is None: continue
    anat = r.get("Anatomy") or ""
    leaf = canon_region(anat)[0] if anat else ""
    ftype = E._classify(r["Abnormality"], leaf)          # same rule our extractor uses on our text
    s = study(r["Volumename"]); k = (s, round(mm, 1), ftype)
    entry = {"mm": mm, "region": leaf, "abn": r["Abnormality"], "raw": r["Size"],
             "ftype": ftype, "anat": anat}
    if k not in _seen:
        _seen[k] = len(rg[s]); rg[s].append(entry)
    else:                                                 # duplicate (multi-anatomy double-tag)
        _rg_dups += 1
        cur = rg[s][_seen[k]]
        if len(anat) > len(cur["anat"]): rg[s][_seen[k]] = entry   # keep finer anatomy
print(f"RadGenome de-dup: collapsed {_rg_dups} multi-anatomy double-tags")

# ---- merge per study ----
rows = []
by_source = collections.Counter(); by_op = collections.Counter(); by_type = collections.Counter()
studies_with = set()
for s, text in rep.items():
    ours = [f for f in E.extract_findings(text) if f.get("size_mm") is not None]
    theirs = list(rg.get(s, []))
    used = [False]*len(theirs)
    merged = []
    # our findings: match to a RadGenome size (both) or ours-only. TYPE-AWARE: a match requires
    # the SAME finding_type AND the same size (<=0.5mm) — 'both' then means the two independent
    # extractors agree on the SAME finding, not that they coincidentally share a number for two
    # different findings. This also consumes true duplicates so a RadGenome copy of a finding we
    # already have is not re-emitted as a spurious 'radgenome-only' recovery.
    for f in ours:
        mm = f["size_mm"]; ft = f["finding_type"]
        hit = next((i for i, t in enumerate(theirs)
                    if not used[i] and t["ftype"] == ft and abs(t["mm"]-mm) <= 0.5), None)
        src = "both" if hit is not None else "ours"
        region = (theirs[hit]["region"] if hit is not None and theirs[hit]["region"]
                  else (f.get("location") or ""))
        if hit is not None: used[hit] = True
        merged.append({"finding_type": f["finding_type"], "region": region,
                       "laterality": f.get("laterality") or "", "value_mm": mm,
                       "op": op_of(text, mm), "source": src, "evidence": (f.get("phrase") or "")[:120]})
    # RadGenome-only: recover what we missed. Type it with the SAME rule our own extractor
    # uses (E._classify on the abnormality phrase, with the RadGenome anatomy as left-context),
    # so a RadGenome-recovered "nonspecific pulmonary nodules" enters the GT as finding_type
    # 'nodule' exactly as ours would — the union then genuinely contributes to the type-matched
    # recall denominator instead of being skipped as blank-typed.
    for i, t in enumerate(theirs):
        if used[i]: continue
        merged.append({"finding_type": t["ftype"], "region": t["region"], "laterality": "",
                       "value_mm": t["mm"], "op": op_of(text, t["mm"]), "source": "radgenome",
                       "evidence": f'{t["abn"][:80]} [{t["raw"]}]'})
    for m in merged:
        m["study"] = s; rows.append(m)
        by_source[m["source"]] += 1; by_op[m["op"]] += 1
        by_type[m["finding_type"] or "(radgenome-untyped)"] += 1
    if merged: studies_with.add(s)

# ---- write ----
cols = ["study", "finding_type", "region", "laterality", "value_mm", "op", "source", "evidence"]
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
    for r in rows: w.writerow({k: r.get(k, "") for k in cols})

print(f"WROTE {OUT}")
print(f"studies with >=1 size: {len(studies_with)} | total merged size findings: {len(rows)}")
print(f"by source: {dict(by_source)}   (both = agreed by both extractors = high-confidence)")
print(f"by op    : {dict(by_op)}       (lt = bound kept as inequality; max = 'up to' real max)")
print(f"top finding_types: {dict(by_type.most_common(10))}")
print(f"\nbound findings kept (op=lt): {by_op.get('lt',0)}  ->  now scoreable as decision-band, not dropped")
print("sample rows:")
for r in rows[:8]:
    print("  ", {k: r[k] for k in ("study","finding_type","region","value_mm","op","source")})
