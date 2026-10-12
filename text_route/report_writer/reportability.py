#!/usr/bin/env python3
"""Reportability filter — the measurement-adjudicated layer that decides which
mask-backed findings and which classifier labels are worth REPORTING.

Design invariant: geometry still measures EVERYTHING (correct-by-construction);
this layer, downstream, decides what ships. No clinical threshold lives in the
geometry code. A finding's *value* is set by the measurement; its *presence /
reportability* is decided here, with the classifier (COLIPRI) probability as a
gate for measurable findings and as the sole signal for diffuse/textural labels.

Two kinds of decision:
  * items[]  (mask-backed, measurable)  -> is_reportable_item(item, prob)
  * sections (diffuse COLIPRI labels)   -> is_reportable_section(label, prob)

All numbers are clinical defaults in THRESHOLDS; nothing here edits geometry.
"""
from __future__ import annotations

# ---- item thresholds (tunable; clinical defaults) ---------------------------
THRESHOLDS = {
    "aorta_dilated_mm": 40.0,          # ascending / unspecified thoracic aorta
    "aorta_descending_mm": 35.0,       # if location names 'descending'
    "pulmonary_artery_mm": 30.0,       # main-PA dilatation / PH proxy
    "lymph_node_short_axis_mm": 10.0,  # pathologic short-axis
    "nodule_min_mm": 6.0,              # Lung-RADS actionable floor
    "nodule_confident_mm": 8.0,        # reported regardless of classifier
    "mass_min_mm": 30.0,
    "pleural_effusion_ml": 25.0,       # REPORT if >=25 mL (upstream emission floor is 5 mL;
                                       # <25 mL effusions are typically physiologic)
    "pleural_effusion_thickness_mm": 10.0,
    "pericardial_effusion_thickness_mm": 12.0,   # 4mm caught physiologic fluid (22.6% of scans
                                                 # vs GT 4.1%); >=12mm -> ~6.6% (small-moderate+)
    "organ_lesion_mm": 30.0,           # focal_lesion (VoxTell) FP-flood gate: >=30mm lands at
                                       # 14.5% of scans (GT 10.9%); >=10mm was 48.9% (flood)
    "classifier_present": 0.5,         # default COLIPRI presence cut
}

# lanes off by default in v1 (unvalidated / high-FP frontier)
DEFAULT_FLAGS = {
    "report_mass_lane": True,          # ON (2026-08-02): VoxTell voxtell_mass masks now exist
    "report_organ_lane": True,         # ON: cyst / focal_lesion (VoxTell); FP-prone -> gated by
                                       # organ_lesion_mm, tuned data-driven (see note)
    "report_great_vessels": False,     # brachiocephalic / SVC / IVC (aorta_vessel)
    "ln_require_classifier": True,     # AND Lymphadenopathy prob to cut geometry FPs
}

# geometry finding_type -> COLIPRI label used to gate it (None = threshold-only)
CROSSWALK = {
    "nodule": "Lung nodule",
    "lymph_node": "Lymphadenopathy",
    "pleural_effusion": "Pleural effusion",
    "pericardial_effusion": "Pericardial effusion",
    "aorta": None,          # caliber decided by threshold; calcification is a separate SECTION
    "mass": None,           # threshold-only — mass presence must NOT ride on the Lung-nodule
                            # classifier (clinically wrong); mass lane needs its own validation
    "pulmonary_artery": None,
    "aorta_vessel": None,
    "focal_lesion": None,
    "cyst": None,
}

# COLIPRI labels handled as measurable items (excluded from the diffuse sections)
MEASURABLE_LABELS = {"Lung nodule", "Lymphadenopathy", "Pleural effusion", "Pericardial effusion"}

# per-label PR-AUC (from findings/results/probe_colipri-crm.json) — drives how much
# we trust a diffuse label before letting it into prose.
SECTION_PRAUC = {
    "Medical material": 0.568, "Arterial wall calcification": 0.819,
    "Cardiomegaly": 0.535, "Coronary artery wall calcification": 0.768,
    "Hiatal hernia": 0.223, "Emphysema": 0.505, "Atelectasis": 0.582,
    "Lung opacity": 0.834, "Pulmonary fibrotic sequela": 0.541,
    "Mosaic attenuation pattern": 0.376, "Peribronchial thickening": 0.337,
    "Consolidation": 0.679, "Bronchiectasis": 0.374,
    "Interlobular septal thickening": 0.291,
}


def section_threshold(pr_auc: float) -> float:
    """Confidence bar rises as the classifier gets less reliable — a near-chance
    label must be very confident (or effectively suppressed) before it enters prose."""
    if pr_auc >= 0.65:
        return 0.50
    if pr_auc >= 0.55:
        return 0.55
    if pr_auc >= 0.45:
        return 0.70
    return 0.85


# ---- item reportability -----------------------------------------------------
def is_reportable_item(item: dict, prob, flags=None) -> tuple[bool, str]:
    """Return (reportable, reason). `prob` = COLIPRI prob for the crosswalked label
    (or None). The measurement sets the value; this decides if it ships."""
    F = {**DEFAULT_FLAGS, **(flags or {})}
    T = THRESHOLDS
    t = item["finding_type"]
    s = float(item.get("size_mm") or 0.0)
    p = float(prob) if prob is not None else None
    present = (p is not None and p >= T["classifier_present"])

    if t == "aorta":
        loc = (item.get("location") or "").lower()
        thr = T["aorta_descending_mm"] if "descend" in loc else T["aorta_dilated_mm"]
        if s >= thr:
            return True, f"aorta {s:g}mm >= {thr:g}mm (dilated)"
        return False, f"aorta {s:g}mm within normal caliber"

    if t == "aorta_vessel":
        return (F["report_great_vessels"], "great-vessel lane off (v1)" if not F["report_great_vessels"]
                else f"great vessel {s:g}mm")

    if t == "pulmonary_artery":
        thr = T["pulmonary_artery_mm"]
        return (s >= thr, f"PA {s:g}mm >= {thr:g}mm" if s >= thr else f"PA {s:g}mm normal")

    if t == "lymph_node":
        thr = T["lymph_node_short_axis_mm"]
        if s < thr:
            return False, f"LN short-axis {s:g}mm < {thr:g}mm"
        if F["ln_require_classifier"] and not present:
            return False, f"LN {s:g}mm but Lymphadenopathy p={p} < {T['classifier_present']}"
        return True, f"LN short-axis {s:g}mm >= {thr:g}mm"

    if t == "nodule":
        if s >= T["mass_min_mm"]:
            # >=30mm lung component is a mass by RECIST. The dedicated voxtell_mass lane
            # now segments + reports masses on its own, so DROP the >=30mm nodule here to
            # avoid double-reporting the same lesion as both a "nodule" and a "mass".
            return False, f"nodule {s:g}mm >=30mm -> mass lane (voxtell_mass owns it)"
        if s < T["nodule_min_mm"]:
            return False, f"nodule {s:g}mm < {T['nodule_min_mm']:g}mm (micronodule)"
        if s >= T["nodule_confident_mm"] or present:
            return True, f"nodule {s:g}mm" + ("" if s >= T["nodule_confident_mm"] else f" & p={p}")
        return False, f"nodule {s:g}mm (6-8mm) and classifier p={p} < {T['classifier_present']}"

    if t == "mass":
        if not F["report_mass_lane"]:
            return False, "mass lane off (v1 frontier)"
        # threshold-only: mass has NO classifier crosswalk (CROSSWALK['mass']=None), so it
        # cannot gate on `present` (that path always failed). >=30mm RECIST long-axis.
        if s >= T["mass_min_mm"]:
            return True, f"mass {s:g}mm >= {T['mass_min_mm']:g}mm (RECIST; verify not mis-seg)"
        return False, f"mass {s:g}mm < {T['mass_min_mm']:g}mm"

    if t == "pleural_effusion":
        vml = float(item.get("volume_ml") or 0.0)
        if vml >= T["pleural_effusion_ml"] or s >= T["pleural_effusion_thickness_mm"] or present:
            return True, f"pleural effusion {vml:g}mL / {s:g}mm thick"
        return False, f"trivial effusion {vml:g}mL < {T['pleural_effusion_ml']:g}mL"

    if t == "pericardial_effusion":
        # size-only: the Pericardial-effusion classifier over-fires (44% present vs GT 4.1%),
        # so it amplifies rather than gates. Trust the geometry thickness (measurement-first).
        if s >= T["pericardial_effusion_thickness_mm"]:
            return True, f"pericardial effusion {s:g}mm >= {T['pericardial_effusion_thickness_mm']:g}mm"
        return False, f"pericardial {s:g}mm < {T['pericardial_effusion_thickness_mm']:g}mm (physiologic/trivial)"

    if t in ("cyst", "focal_lesion"):
        if not F["report_organ_lane"]:
            return False, "organ lane off (v1, unvalidated)"
        return (s >= T["organ_lesion_mm"], f"{t} {s:g}mm needs_review")

    return False, f"unknown finding_type {t}"


# ---- nodule summarization (multi-nodule collapse) ---------------------------
# A scan with many reportable nodules must NOT emit 100+ individual measured
# lines (e.g. valid_493_c had 114 reportable nodules vs a GT of "no significant
# change in number/size").  When more than MAX_ENUMERATED_NODULES reportable
# nodules are present we keep the DOMINANT one (largest long-axis) as a full
# measured item and collapse the REST into ONE summary item that carries a count
# + size range and NO per-nodule size — matching how radiologists report
# multiplicity.  The raw geometry rows and the dominant nodule's measurement are
# left untouched (so within-2mm scoring of the kept nodule is unchanged); only
# the non-dominant reportable nodules are flagged `summarized=True` and pooled.
MAX_ENUMERATED_NODULES = 5


def summarize_nodules(items: list) -> list:
    """In-place: collapse a nodule FLOOD into dominant + one summary item.

    Operates on the built record `items`.  If >MAX_ENUMERATED_NODULES items have
    finding_type 'nodule' and reportable=True, the largest (by size_mm) stays a
    full reportable item, every other reportable nodule is marked
    ``summarized=True`` + ``reportable=False`` (so downstream enumeration drops
    it), and a single synthetic summary item is appended.  Returns the possibly
    extended items list (also mutated in place).  No-op below the threshold."""
    nod = [it for it in items if it.get("finding_type") == "nodule" and it.get("reportable")]
    if len(nod) <= MAX_ENUMERATED_NODULES:
        return items
    nod.sort(key=lambda it: float(it.get("size_mm") or 0.0), reverse=True)
    dominant, rest = nod[0], nod[1:]
    sizes = [float(it.get("size_mm") or 0.0) for it in nod]
    for it in rest:
        it["reportable"] = False
        it["summarized"] = True
        it["reason_omitted"] = "collapsed into multi-nodule summary"
        it["reason"] = None
    summary = {
        "item_id": "nodule_summary",
        "finding_type": "nodule",
        "colipri_label": dominant.get("colipri_label"),
        "size_mm": None,                       # NO per-nodule size for the pooled group
        "provenance": "mask-geometry",
        "classifier_prob": dominant.get("classifier_prob"),
        "reportable": True,
        "is_summary": True,
        "n_nodules": len(nod),
        "n_summarized": len(rest),
        "size_range_mm": [round(min(sizes), 1), round(max(sizes), 1)],
        "dominant_item_id": dominant.get("item_id"),
        "reason": f"{len(nod)} nodules; dominant {dominant.get('size_mm'):g}mm reported "
                  f"individually, remaining {len(rest)} summarized "
                  f"({round(min(sizes),1):g}-{round(max(sizes),1):g}mm range)",
        "reason_omitted": None,
    }
    items.append(summary)
    return items


# ---- reporting TIER (for the guided/tiered writer) --------------------------
def tier_of_item(item: dict, prob, flags=None) -> tuple[int, str]:
    """Grounded reporting tier for a mask-backed finding:
      1 = report WITH its measured size (T1 == is_reportable_item True — actionable).
      2 = mention QUALITATIVELY, no individual size (real but sub-threshold: micronodules,
          trace pleural effusion, small pericardial effusion) — radiologists note these
          without measuring each. NO T2 for the FP-heavy frontier lanes (mass / focal_lesion
          / pulmonary_artery / lymph_node / cyst): sub-threshold there is over-emission, not
          a real finding, so it goes to T3.
      3 = suppress (normal caliber, physiologic, or an over-emitting FP band).
    Qwen is handed T1+T2 and decides inclusion/phrasing; T3 never reaches it."""
    ok, reason = is_reportable_item(item, prob, flags)
    if ok:
        return 1, reason
    t = item["finding_type"]
    s = float(item.get("size_mm") or 0.0)
    T = THRESHOLDS
    if t == "nodule" and 3.0 <= s < T["mass_min_mm"]:
        return 2, f"sub-{T['nodule_min_mm']:g}mm / indeterminate nodule (qualitative)"
    if t == "pleural_effusion":
        return 2, "trace pleural effusion (qualitative)"
    if t == "pericardial_effusion" and s >= 5.0:
        return 2, "small pericardial effusion (qualitative)"
    return 3, reason


def magnitude_cue(item: dict, prob=None) -> str:
    """A NUMBER-FREE qualitative size cue for the GUIDED writer (mode='guided'), which
    shows Qwen EVERY raw finding and lets IT select. The cue conveys the size band with
    no digit, so number-safety stays guaranteed-by-construction (Qwen never sees a number)
    while still having enough to apply guidance and omit over-detections itself."""
    t = item["finding_type"]
    s = float(item.get("size_mm") or 0.0)
    T = THRESHOLDS
    if t == "nodule":
        if s >= T["mass_min_mm"]:
            return "mass-range (verify: TS over-segments opacity/effusion here)"
        if s >= T["nodule_confident_mm"]:
            return "reportable nodule"
        if s >= T["nodule_min_mm"]:
            return "borderline small nodule"
        return "tiny micronodule"
    if t == "mass":
        return "large mass" if s >= T["mass_min_mm"] else "small, likely over-detected"
    if t == "aorta":
        return "dilated" if s >= T["aorta_dilated_mm"] else "normal caliber"
    if t == "pulmonary_artery":
        return "dilated" if s >= T["pulmonary_artery_mm"] else "normal caliber"
    if t == "lymph_node":
        return "enlarged node" if s >= T["lymph_node_short_axis_mm"] else "sub-pathologic node"
    if t == "pericardial_effusion":
        if s >= T["pericardial_effusion_thickness_mm"]:
            return "moderate-or-larger"
        return "small" if s >= 5.0 else "physiologic/trace"
    if t == "pleural_effusion":
        vml = float(item.get("volume_ml") or 0.0)
        return "significant" if (vml >= T["pleural_effusion_ml"] or s >= T["pleural_effusion_thickness_mm"]) else "trace"
    if t in ("focal_lesion", "cyst"):
        return "large" if s >= T["organ_lesion_mm"] else "small, likely incidental / over-detected"
    return ""


# ---- section (diffuse label) reportability ----------------------------------
SECTION_SUPPRESS_PRAUC = 0.40   # near-chance classifiers never enter prose

def is_reportable_section(label: str, prob: float, pr_auc: float | None = None) -> tuple[bool, str]:
    """`pr_auc` overrides the SECTION_PRAUC lookup (used by the EXPANDED ext labels, which
    carry their own home PR-AUC). The near-chance suppress floor applies only to the built-in
    18 labels; ext labels are gated purely by the reliability-scaled section_threshold (a low
    PR-AUC ext label just needs a very high prob — the report's 'surface with a qualifier')."""
    pr = pr_auc if pr_auc is not None else SECTION_PRAUC.get(label, 0.5)
    if pr_auc is None and pr < SECTION_SUPPRESS_PRAUC:
        return False, f"suppressed: pr_auc={pr:.2f} near-chance (< {SECTION_SUPPRESS_PRAUC})"
    thr = section_threshold(pr)
    ok = prob is not None and prob >= thr
    return ok, f"p={prob if prob is not None else 0:.2f} {'>=' if ok else '<'} {thr:.2f} (pr_auc={pr:.2f})"


# ---- normal-structure negation sentences (organ-by-organ template) ----------
NEGATIONS = {
    "aorta": "The thoracic aorta is normal in caliber.",
    "pulmonary_artery": "The pulmonary artery is normal in caliber.",
    "heart": "The heart size is normal.",
    "pleural_effusion": "No pleural effusion.",
    "pericardial_effusion": "No pericardial effusion.",
    "lymph_node": "No pathologically enlarged mediastinal lymph nodes.",
    "nodule": "No suspicious pulmonary nodule.",
    "parenchyma": "The lung parenchyma is clear.",
}
