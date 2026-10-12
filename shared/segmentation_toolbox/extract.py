#!/usr/bin/env python3
"""
Finding/size/location extractor for the measurement benchmark.
Shared by the ground-truth builder (build_gt) and the scorer (score).
Rule-based v1 (reproducible, no GPU). An LLM-parser can be swapped in later
behind the same extract_findings() interface.

A "finding" = one measured entity: {finding_type, laterality, location, size_mm,
dims_mm, unit, phrase}. size_mm is the largest linear dimension in millimetres.
"""
import re

# up to three multiplicative dims + unit, e.g. "6 mm", "6x2.5 mm", "5 x 4 x 5 cm"
SIZE_RE = re.compile(
    r'(\d+(?:\.\d+)?)\s*(?:x\s*(\d+(?:\.\d+)?))?\s*(?:x\s*(\d+(?:\.\d+)?))?\s*(mm|cm)\b',
    re.I)

# ordered: first match wins, so specific types precede generic ones
TYPE_PATTERNS = [
    ("nodule",       r'nodul'),
    ("lymph_node",   r'lymph\s*node|adenopath|\bnode\b'),
    ("mass",         r'\bmass\b|space[- ]occup'),
    ("effusion",     r'effusion'),
    ("aorta_vessel", r'aort|arter|\bvein\b|vascular|pulmonary\s+trunk'),
    ("thyroid",      r'thyroid'),
    ("cyst",         r'\bcyst'),
    ("hernia",       r'hernia'),
    # diffuse parenchymal patterns = CLASSIFICATION findings, not measurable objects
    # (kept ahead of focal_lesion so a "consolidation"/"ground-glass" sentence is not
    # mislabelled a focal lesion). They may carry a stated size but are not caliper-able.
    ("consolidation", r'consolidation|infiltrat'),
    ("opacity",       r'opacit|ground[- ]?glass|mosaic'),
    # focal lesion / focal density (adrenal/liver/renal/splenic) = a MEASURABLE object.
    ("focal_lesion",  r'\blesion|\bdensit'),
]
LAT_RE = re.compile(r'\b(right|left|bilateral|both)\b', re.I)
LOBE_RE = re.compile(r'(right upper|right middle|right lower|left upper|left lower|lingula|'
                     r'upper lobe|middle lobe|lower lobe|\bRUL\b|\bRML\b|\bRLL\b|\bLUL\b|\bLLL\b)', re.I)

# vessel subtypes — aorta vs pulmonary artery/trunk vs vein are distinct measurements
_VESSEL_SUB = [
    ("pulmonary_artery", re.compile(r'pulmonary\s+(?:artery|arteries|arterial|trunk)|pulmonary\s+arter', re.I)),
    ("aorta",            re.compile(r'aort', re.I)),
    ("vein",             re.compile(r'\bveins?\b|venous', re.I)),
]
# any vessel reference, incl. generic "vascular structures" boilerplate — used for
# presence (was the vessel category named at all?), NOT for site-specific size matching.
_VESSEL_ANY = re.compile(r'aort|arter|\bveins?\b|venous|vascular|pulmonary\s+trunk', re.I)
def _vessel_subtype(pre, sentence):
    """Attribute a vessel size to the vessel keyword NEAREST (to the left of) the number;
    fall back to anywhere in the sentence, else the generic vessel bucket."""
    hits = [(m.start(), sub) for sub, pat in _VESSEL_SUB for m in pat.finditer(pre)]
    if hits:
        return max(hits, key=lambda x: x[0])[1]
    for sub, pat in _VESSEL_SUB:
        if pat.search(sentence):
            return sub
    return "aorta_vessel"

def _sentences(text):
    return [s.strip() for s in re.split(r'(?<=[.!?;])\s+', str(text)) if s.strip()]

def _classify(sentence, pre):
    """Assign finding type from the local context (clause before the size + sentence)."""
    ctx = (pre[-90:] + " " + sentence).lower()
    for name, pat in TYPE_PATTERNS:
        if re.search(pat, ctx):
            if name == "effusion":
                # pleural and pericardial effusion are distinct findings; keep them apart
                # so a pleural size never matches a pericardial mention (and vice versa).
                if re.search(r'pericard', ctx):
                    return "pericardial_effusion"
                if re.search(r'pleura', ctx):
                    return "pleural_effusion"
                return "effusion"  # site unspecified
            if name == "aorta_vessel":
                return _vessel_subtype(pre, sentence)
            return name
    return "other"

def extract_findings(text):
    """Return list of measured findings from a report's free text."""
    out = []
    for sent in _sentences(text):
        for m in SIZE_RE.finditer(sent):
            dims = [float(x) for x in m.groups()[:3] if x]
            unit = m.group(4).lower()
            dims_mm = [d * 10 if unit == "cm" else d for d in dims]
            if not dims_mm:
                continue
            size_mm = max(dims_mm)
            if size_mm <= 0 or size_mm > 300:   # drop implausible parses
                continue
            pre = sent[:m.start()]
            ftype = _classify(sent, pre)
            lat = LAT_RE.search(sent);  lobe = LOBE_RE.search(sent)
            out.append(dict(
                finding_type=ftype,
                laterality=(lat.group(1).lower() if lat else ""),
                location=(lobe.group(1).lower() if lobe else ""),
                size_mm=round(size_mm, 1),
                dims_mm="x".join(f"{d:g}" for d in dims_mm),
                phrase=sent[max(0, m.start()-40):m.end()+10].strip(),
            ))
    return out

# additional-findings = everything that is NOT a lung nodule (the nodule benchmark's focus).
# focal_lesion is a MEASURABLE additional finding; consolidation/opacity are diffuse
# parenchymal patterns handled on the CLASSIFICATION side (not measured by geometry),
# so they are deliberately NOT in this measurement stratum.
ADDITIONAL_TYPES = {"lymph_node", "mass", "pleural_effusion", "pericardial_effusion", "effusion",
                    "aorta", "pulmonary_artery", "vein", "aorta_vessel", "thyroid", "cyst",
                    "hernia", "focal_lesion"}
# diffuse parenchymal patterns — presence labels for classification, not measurement
DIFFUSE_TYPES = {"consolidation", "opacity"}


def type_present(finding_type, text):
    """True if a finding of `finding_type` is named anywhere in `text`. Site/vessel-aware for
    the split subtypes whose keywords are not standalone TYPE_PATTERNS entries. Shared by the
    scorer and the bucket-analysis scripts so presence is defined in exactly one place."""
    t = str(text); tl = t.lower()
    if finding_type == "pleural_effusion":     return "pleura" in tl and "effusion" in tl
    if finding_type == "pericardial_effusion": return "pericard" in tl and "effusion" in tl
    # vessels: a generic "vascular structures are normal" counts as GT naming the vessel
    # (site-specific keywords are still used for size MATCHING, just not for presence).
    if finding_type in ("aorta", "pulmonary_artery", "vein", "aorta_vessel"):
        return bool(_VESSEL_ANY.search(t))
    for name, pat in TYPE_PATTERNS:
        if name == finding_type:
            return bool(re.search(pat, t, re.I))
    return False

if __name__ == "__main__":
    demo = ("On the right, nodular images with a size of 6x2.5 mm superposed on the major fissure. "
            "Lymph nodes with a short diameter of 9 mm are observed in the aorticopulmonary window. "
            "Thoracic aorta diameter is normal. A stable soft tissue mass of approximately 5x4x5 cm.")
    for f in extract_findings(demo):
        print(f)
