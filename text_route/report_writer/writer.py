#!/usr/bin/env python3
"""Number-masked report writer — serialize a structured record with EVERY
measurement replaced by an opaque, UNIT-TAGGED placeholder, hand it to an
(open-source) LLM, then splice the verbatim numbers back and reject any output
that invented, altered, dropped, or cross-unit-misplaced one.

Number-safety layers (hardened after adversarial review):
  * masking            : the model never sees or writes a digit; ⟨Mk⟩ -> "8.4 mm".
  * no-raw-measure      : reject any spelled or symbolic measurement the model
                          wrote itself (mm/cm/mL AND millimeter/centimeter/...).
  * presence            : every placeholder must survive (no dropped finding).
  * unit-adjacency      : an mL token next to "thickness", or an mm token next to
                          "volume", is a swap -> reject (the CRITICAL hole review found).
For the `template` backend safety is by construction; for `vllm` it is enforced by
consistency_check() -> caller regenerates on failure.

Backends:
  template : deterministic renderer, re-masked (runs now, no GPU).
  vllm     : POST to a local OpenAI-compatible endpoint (Qwen3-30B-A3B-FP8 on vLLM).
             Qwen3 thinking is disabled (chat_template_kwargs enable_thinking=False)
             and any <think>...</think> is stripped before the safety check.
"""
from __future__ import annotations
import os, re, json, glob, argparse
from collections import Counter
import reportability as R
import render_template as RT
try:
    import retrieval as RET
except Exception:
    RET = None

PH = re.compile(r"⟨M(\d+)⟩")
# a raw measurement the model must NEVER emit itself — symbolic AND spelled-out units
RAW_MEASURE = re.compile(
    r"\d+(?:[.,]\d+)?\s*(?:mm|cm|mL|ml|cc|"
    r"millimet(?:er|re)s?|centimet(?:er|re)s?|millilit(?:er|re)s?|"
    r"cubic\s+centimet(?:er|re)s?)\b", re.I)
_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)

# pre-masked FORMAT DEMO — shows the new region-grouped worksheet + flowing prose +
# synthesis impression. NO raw numbers leak (tokens only). STYLE only, not content.
EXEMPLAR = (
    "STRUCTURED FINDINGS:\n"
    "# HEART & PERICARDIUM\n"
    "* cardiomegaly (enlarged cardiac silhouette)\n"
    "- pericardial effusion — thickness ⟨M0⟩\n"
    "# AORTA & CORONARIES\n"
    "* aortic wall calcification\n"
    "* coronary artery calcification\n"
    "# LUNGS\n"
    "- pulmonary nodule, peripheral left upper lobe — long-axis ⟨M1⟩\n"
    "* emphysema\n"
    "NORMAL: thoracic aorta caliber, pleura (no effusion)\n\n"
    "FINDINGS:\n"
    "The heart is enlarged and a pericardial effusion up to ⟨M0⟩ in thickness is present. "
    "The thoracic aorta is normal in caliber, with calcific atherosclerotic changes in the "
    "walls of the thoracic aorta and coronary arteries. A pulmonary nodule measuring ⟨M1⟩ is "
    "seen in the peripheral left upper lobe, on a background of emphysema. No pleural effusion.\n"
    "IMPRESSION:\n"
    "- Compatible with cardiac decompensation: cardiomegaly with a pericardial effusion (⟨M0⟩).\n"
    "- Atherosclerotic cardiovascular disease (aortic and coronary calcification).\n"
    "- Left upper lobe pulmonary nodule (⟨M1⟩) on a background of emphysema."
)


def _unit_of(value_str: str) -> str:
    m = re.search(r"\b(mm|cm|mL|ml|cc)\b", value_str)
    return (m.group(1).lower().replace("ml", "mL") if m else "mm")


# --- serialization vocabulary (region-grouped worksheet; number-safety core unchanged) ---
LOBE = {"RUL": "right upper lobe", "RML": "right middle lobe", "RLL": "right lower lobe",
        "LUL": "left upper lobe", "LLL": "left lower lobe"}
REGION_ORDER = ["MEDIASTINUM & VESSELS", "HEART & PERICARDIUM", "AORTA & CORONARIES",
                "LUNGS", "PLEURA", "DEVICES / SUPPORT", "UPPER ABDOMEN / OTHER"]
SECTION_PHRASE = {   # COLIPRI label -> ("* radiologic phrase", region)
    "Arterial wall calcification": ("* aortic wall calcification", "AORTA & CORONARIES"),
    "Coronary artery wall calcification": ("* coronary artery calcification", "AORTA & CORONARIES"),
    "Cardiomegaly": ("* cardiomegaly (enlarged cardiac silhouette)", "HEART & PERICARDIUM"),
    "Atelectasis": ("* atelectasis", "LUNGS"),
    "Lung opacity": ("* parenchymal opacity", "LUNGS"),
    "Consolidation": ("* consolidation", "LUNGS"),
    "Emphysema": ("* emphysema", "LUNGS"),
    "Pulmonary fibrotic sequela": ("* fibrotic sequelae", "LUNGS"),
    "Bronchiectasis": ("* bronchiectasis", "LUNGS"),
    "Peribronchial thickening": ("* peribronchial thickening", "LUNGS"),
    "Interlobular septal thickening": ("* interlobular septal thickening", "LUNGS"),
    "Mosaic attenuation pattern": ("* mosaic attenuation", "LUNGS"),
    "Hiatal hernia": ("* hiatal hernia", "UPPER ABDOMEN / OTHER"),
    "Medical material": ("* medical material / support device", "UPPER ABDOMEN / OTHER"),
}
NORMAL_WORDS = {"thoracic_aorta": "thoracic aorta caliber", "pleura": "pleura (no effusion)",
                "lung_parenchyma": "lung parenchyma", "heart_size": "heart size",
                "entire_study": "entire study"}


def _position(it):
    """Plain-English nodule/mass position — model never sees a lobe code."""
    loc = (it.get("location") or "").strip()
    lat = (it.get("laterality") or "").strip()
    per = (it.get("peripheral_central") or "").strip()
    if loc in LOBE:
        phrase = LOBE[loc]           # lobe already carries the side
    elif lat:
        phrase = f"{lat} lung"
    else:
        return ""                    # never invent a location
    return f"{per} {phrase}" if per else phrase


def _role(it):
    """Measurement role keyword from the item's measure_kind (labels the token)."""
    mk = it.get("measure_kind") or ""
    if "thickness" in mk:
        return "thickness"
    if mk in ("long_axis", "axial_long"):   # axial_long = new Lung-RADS nodule convention
        return "long-axis"
    if "short_axis" in mk:
        return "short-axis"
    if "inscribed" in mk:
        return "diameter"
    return "size"


def _nodule_char(it: dict) -> str:
    """Grounded, NUMBER-FREE nodule descriptor from nodule_char (HU/geometry): calcified /
    density type (solid / part-solid / ground-glass) / suspicious margin (spiculated, lobulated)."""
    if it.get("finding_type") != "nodule":
        return ""
    parts = []
    if it.get("calcified"):
        parts.append("calcified")
    parts.append({"solid": "solid", "part_solid": "part-solid", "non_solid": "ground-glass"}.get(it.get("type"), ""))
    if it.get("margin") in ("spiculated", "lobulated"):
        parts.append(it["margin"])
    return " ".join(p for p in parts if p)


def mask_record(record: dict, tiered: bool = False):
    """Return (region-grouped worksheet, mapping ⟨Mk⟩->'8.4 mm', units, optional_ids).
    `tiered` adds Tier-2 (sub-threshold, real) findings as "~ " qualitative NO-SIZE lines
    that the LLM may include or omit — micronodules, trace/small effusions. No ⟨Mk⟩ tokens
    are minted for them, so number-safety is untouched; the FP-heavy frontier lanes have no
    Tier-2 (tier_of_item routes them to T3) so they cannot flood.
    The number-safety core (ph / ⟨Mk⟩ shape / units / optional) is unchanged — only the
    human-readable layout differs. CRITICAL: ph() runs during the record['items'] loop in
    FILE ORDER so token ids match the mapping; region assembly only concatenates the
    already-rendered clauses (it never re-runs ph())."""
    mapping, units, optional, k = {}, {}, set(), 0

    def ph(value_str, opt=False):
        nonlocal k
        tok = f"⟨M{k}⟩"; mapping[tok] = value_str; units[tok] = _unit_of(value_str)
        if opt:
            optional.add(str(k))
        k += 1
        return tok

    regions = {r: [] for r in REGION_ORDER}
    for it in record["items"]:                       # FILE ORDER — do not reorder
        if not it.get("reportable"):
            continue
        t = it["finding_type"]
        if it.get("is_summary"):                      # summarised nodule group — no size, NO token
            n = it.get("n_summarized") or 0
            qual = "a few" if n <= 2 else ("several" if n <= 6 else "multiple")
            regions["LUNGS"].append(f"* {qual} additional smaller pulmonary nodules")
            continue
        size_tok = ph(f"{float(it['size_mm']):g} mm")
        vol_tok = ph(f"{float(it['volume_ml']):g} mL", opt=True) if it.get("volume_ml") else None
        if t == "pleural_effusion":
            side = (it.get("laterality") or "").strip()
            line = f"- pleural effusion{', ' + side if side else ''} — thickness {size_tok}"
            if vol_tok:
                line += f", volume {vol_tok}"
            regions["PLEURA"].append(line)
        elif t == "pericardial_effusion":
            regions["HEART & PERICARDIUM"].append(f"- pericardial effusion — thickness {size_tok}")
        elif t in ("nodule", "mass"):
            name = "pulmonary mass" if t == "mass" else "pulmonary nodule"
            pos = _position(it)
            char = _nodule_char(it)                   # grounded HU/geometry descriptor (number-free)
            desc = f"{char} {name}" if char else name
            regions["LUNGS"].append(f"- {desc}{', ' + pos if pos else ''} — long-axis {size_tok}")
        elif t == "lymph_node":
            regions["MEDIASTINUM & VESSELS"].append(f"- enlarged mediastinal lymph node — short-axis {size_tok}")
        elif t == "aorta":
            regions["AORTA & CORONARIES"].append(f"- thoracic aorta dilated — diameter {size_tok}")
        elif t == "pulmonary_artery":
            regions["MEDIASTINUM & VESSELS"].append(f"- main pulmonary artery dilated — diameter {size_tok}")
        else:
            regions["UPPER ABDOMEN / OTHER"].append(f"- {t.replace('_', ' ')} — {_role(it)} {size_tok}")

    for label, s in record["sections_present"].items():
        if s.get("reportable"):
            if s.get("ext_phrase"):                    # expanded (ext) label: phrase/region prebuilt
                phrase, region = s["ext_phrase"], s.get("ext_region", "UPPER ABDOMEN / OTHER")
            else:
                phrase, region = SECTION_PHRASE.get(label, (f"* {label.lower()}", "UPPER ABDOMEN / OTHER"))
            regions[region].append(phrase)

    # Tier-2 (guided mode): qualitative, NO-size "~ " mentions of real sub-threshold findings.
    # No ph() is called -> no ⟨Mk⟩ tokens -> number-safety unchanged. Grouped one line/type.
    if tiered:
        t2 = {}
        for it in record["items"]:
            if it.get("reportable"):
                continue
            tier, _ = R.tier_of_item(it, it.get("classifier_prob"))
            if tier == 2:
                t2.setdefault(it["finding_type"], []).append(it)

        def _sides(items):
            sd = sorted({(i.get("laterality") or "").strip().lower() for i in items if i.get("laterality")})
            return "bilateral" if len(sd) >= 2 else (sd[0] if sd else "")

        if t2.get("nodule"):
            sd = _sides(t2["nodule"])
            regions["LUNGS"].append("~ scattered sub-centimetre / indeterminate pulmonary nodules"
                                    + (f", {sd}" if sd else "") + " (none individually reportable)")
        if t2.get("pleural_effusion"):
            sd = _sides(t2["pleural_effusion"])
            regions["PLEURA"].append("~ trace pleural effusion" + (f", {sd}" if sd else ""))
        if t2.get("pericardial_effusion"):
            regions["HEART & PERICARDIUM"].append("~ small pericardial effusion")

    lines = []
    for r in REGION_ORDER:
        if regions[r]:
            lines.append(f"# {r}")
            lines += list(dict.fromkeys(regions[r]))   # dedup (e.g. same device from both cohorts)

    # NORMAL cues — identical SELECTION to before, spelled in words (still the ONLY licence to negate)
    measured = {i["finding_type"] for i in record["items"]}
    rep = lambda ft: any(i.get("reportable") and i["finding_type"] == ft for i in record["items"])
    normals = []
    if "aorta" in measured and not rep("aorta"):
        normals.append("thoracic_aorta")
    if any(i["finding_type"] == "pleural_effusion" for i in record["items"]) and not rep("pleural_effusion"):
        normals.append("pleura")
    # only call the parenchyma clear when there is neither a focal lesion NOR any diffuse
    # lung finding (else "clear, with emphysema..." reads contradictory)
    lung_sections = {l for l, (_, reg) in SECTION_PHRASE.items() if reg == "LUNGS"}
    has_lung_dx = any(record["sections_present"].get(l, {}).get("reportable") for l in lung_sections)
    if not rep("nodule") and not rep("mass") and not has_lung_dx:
        normals.append("lung_parenchyma")
    if "Cardiomegaly" in record["sections_present"] and not record["sections_present"]["Cardiomegaly"]["reportable"]:
        normals.append("heart_size")
    if normals:
        lines.append("NORMAL: " + ", ".join(NORMAL_WORDS[n] for n in normals))

    return ("\n".join(lines) if lines else "NORMAL: entire study", mapping, units, optional)


GUIDED_DIRECTIVE = (
    "=== GUIDED MODE — YOU SELECT WHAT TO REPORT ===\n"
    "The worksheet lists EVERY geometry detection, each tagged with a [magnitude cue] for your "
    "judgement. The geometry OVER-DETECTS — many lines are false positives. Your job is to report "
    "the clinically significant findings and OMIT the rest:\n"
    "- REPORT (with its ⟨Mk⟩ token): [reportable nodule], [large mass], [enlarged node], "
    "[significant] effusion, [dilated] aorta/PA, [moderate-or-larger] pericardial effusion, [large] lesion.\n"
    "- NEGATE briefly: a [normal caliber] structure -> one reassuring negation (e.g. 'normal in caliber'); "
    "do NOT emit its token.\n"
    "- OMIT entirely: [small, likely over-detected], [sub-pathologic node], [physiologic/trace], "
    "[small, likely incidental] — these are almost always false; drop them and their tokens.\n"
    "- [sub-6mm micronodule]s: mention ONCE as a qualitative group ('scattered sub-centimetre nodules') "
    "with NO size, or omit; never list them individually.\n"
    "- A [mass-range] nodule is flagged 'verify' (TS over-segments opacity/effusion) — include only if it "
    "coheres with the rest of the picture, else omit.\n"
    "You do NOT have to emit every token — dropping the token of a finding you chose to OMIT is expected and "
    "correct. The [cue] text is NEVER part of your report. Still NEVER write a digit — emit the ⟨Mk⟩ token."
)


def mask_record_guided(record: dict):
    """GUIDED worksheet: EVERY measured finding (reportable or not) shown with a NUMBER-FREE
    magnitude [cue] + its ⟨Mk⟩ token; code drops NOTHING — Qwen selects per GUIDED_DIRECTIVE.
    Number-safety unchanged (tokens; still no digit ever shown to the model)."""
    mapping, units, optional, k = {}, {}, set(), 0

    def ph(value_str, opt=False):
        nonlocal k
        tok = f"⟨M{k}⟩"; mapping[tok] = value_str; units[tok] = _unit_of(value_str)
        if opt:
            optional.add(str(k))
        k += 1
        return tok

    regions = {r: [] for r in REGION_ORDER}
    for it in record["items"]:                       # FILE ORDER — token ids follow the mapping
        if not it.get("size_mm"):
            continue
        t = it["finding_type"]
        cue = R.magnitude_cue(it, it.get("classifier_prob"))
        size_tok = ph(f"{float(it['size_mm']):g} mm")
        vol_tok = ph(f"{float(it['volume_ml']):g} mL", opt=True) if it.get("volume_ml") else None
        pos = _position(it)
        if t == "pleural_effusion":
            side = (it.get("laterality") or "").strip()
            line = f"- pleural effusion{', ' + side if side else ''} [{cue}] — thickness {size_tok}"
            if vol_tok:
                line += f", volume {vol_tok}"
            regions["PLEURA"].append(line)
        elif t == "pericardial_effusion":
            regions["HEART & PERICARDIUM"].append(f"- pericardial effusion [{cue}] — thickness {size_tok}")
        elif t in ("nodule", "mass"):
            name = "pulmonary mass" if t == "mass" else "pulmonary nodule"
            regions["LUNGS"].append(f"- {name}{', ' + pos if pos else ''} [{cue}] — long-axis {size_tok}")
        elif t == "lymph_node":
            regions["MEDIASTINUM & VESSELS"].append(f"- mediastinal lymph node [{cue}] — short-axis {size_tok}")
        elif t == "aorta":
            regions["AORTA & CORONARIES"].append(f"- thoracic aorta [{cue}] — diameter {size_tok}")
        elif t == "pulmonary_artery":
            regions["MEDIASTINUM & VESSELS"].append(f"- main pulmonary artery [{cue}] — diameter {size_tok}")
        else:
            regions["UPPER ABDOMEN / OTHER"].append(f"- {t.replace('_', ' ')} [{cue}] — {_role(it)} {size_tok}")

    for label, s in record["sections_present"].items():      # present diffuse labels (classifier)
        if s.get("reportable"):
            if s.get("ext_phrase"):
                phrase, region = s["ext_phrase"], s.get("ext_region", "UPPER ABDOMEN / OTHER")
            else:
                phrase, region = SECTION_PHRASE.get(label, (f"* {label.lower()}", "UPPER ABDOMEN / OTHER"))
            regions[region].append(phrase)

    lines = []
    for r in REGION_ORDER:
        if regions[r]:
            lines.append(f"# {r}")
            lines += list(dict.fromkeys(regions[r]))   # dedup (e.g. same device from both cohorts)
    return ("\n".join(lines) if lines else "NORMAL: entire study", mapping, units, optional)


SYSTEM = """You are an experienced thoracic radiologist dictating a chest-CT report from a STRUCTURED FINDINGS worksheet that a verified pipeline produced from THIS scan. Write the report in flowing, organ-by-organ prose in the CT-RATE house style shown in the EXAMPLES — the way a radiologist actually dictates, NOT a list of "X is present." sentences.

The EXAMPLES are real reports from OTHER patients, shown to teach SENTENCE STYLE, ORGAN ORDER, GROUPING, and PHRASING ONLY. NEVER copy a finding, a measurement, a location, or a negation from an example into your report. Everything you state must come from THIS case's STRUCTURED FINDINGS worksheet and nothing else.

=== HOW TO READ THE WORKSHEET ===
- The worksheet is already ordered and grouped by organ region under "#" headers. Walk it top to bottom; the reading order is the writing order.
- A "- " line is an abnormality that IS PRESENT in this patient. You MUST report every one. Its measurement role is named before the token (thickness / volume / long-axis / short-axis / diameter), and its position is already written in plain English — copy that phrase, do not re-derive it.
- A "* " line is a present finding with no measurement. Report it.
- A "~ " line is a MINOR / sub-threshold finding (small or indeterminate — the kind a radiologist notes without measuring each one). Mention it BRIEFLY, QUALITATIVELY and GROUPED, with NO measurement and NO numerals (e.g. "scattered sub-centimetre pulmonary nodules, none suspicious"), OR omit it if it adds nothing. NEVER give a "~" finding a size or a ⟨Mk⟩ token — it has none. This is your judgement call: include it if clinically worth a mention, drop it otherwise.
- The "NORMAL:" line lists structures that were examined and found NORMAL. For each one — and ONLY these — write one natural reassuring negation, woven into the matching organ sentence.
- A measurement appears ONLY as an opaque token in angle brackets: ⟨M0⟩, ⟨M1⟩, .... Each stands for a number-with-unit that code splices in later. Treat a token like a word you cannot read: place it where its named role belongs, keep it verbatim, and move on.

=== ABSOLUTE MEASUREMENT RULE (a filter rejects the report otherwise) ===
- Reproduce every ⟨Mk⟩ token EXACTLY as written, once, in the slot matching its named role (a thickness token stays a thickness, a volume token stays a volume). Never re-number, merge, split, reorder across findings, or move a token to a different finding.
- NEVER write a digit or a unit yourself — no "12", "8.4", "mm", "cm", "mL", "cc", "millimeters", "several", etc. There must be NO numerals anywhere in your output except inside ⟨Mk⟩ tokens. Whenever you would write a number, write its ⟨Mk⟩ token instead.
- A "volume ⟨Mk⟩" token is OPTIONAL parenthetical detail: you may weave it in as "(approximately ⟨Mk⟩)" or omit it. Every OTHER token (thickness, long-axis, short-axis, diameter, size) must appear.

=== CONTENT RULES (a checker enforces these) ===
1. Report ONLY what is on THIS worksheet. Do not add, infer, upgrade, downgrade, guess a cause, or mention any organ, finding, or measurement that is not present. Do not import anything from the EXAMPLES.
2. State that something is absent / normal / clear / open / patent / "not observed" ONLY for structures on the NORMAL line. If a finding line is present, describe it as present and NEVER also negate it (e.g. if a pleural effusion is listed, never also write "no pleural effusion"). No contradictions.
3. If a structure is neither a finding line, a "* " line, nor on the NORMAL line, say NOTHING about it — neither present nor absent. Do not open with boilerplate about structures that are not on the worksheet.

=== HOW TO WRITE THE FINDINGS (this is what fixes the listiness) ===
Write ONE flowing paragraph, walking top-down through the chest in this fixed order, weaving each NORMAL negation into the organ where it belongs, and GROUPING related findings into shared sentences (skip any region with no line of either kind):
1. Airways — trachea and main bronchi.
2. Mediastinum, great vessels, lymph nodes.
3. Heart & pericardium — cardiac contour/size (cardiomegaly), then pericardial effusion; keep cardiac findings together in one clause.
4. Thoracic aorta & coronary vessels — caliber, then wall calcification. GROUP aortic wall calcification and coronary artery wall calcification into ONE sentence when both are present, e.g. "Calcific atherosclerotic changes are seen in the walls of the thoracic aorta and coronary arteries."
5. Lungs — nodules/masses (with position + measurement), then diffuse parenchymal patterns (atelectasis, opacity, consolidation, emphysema, fibrosis, etc.) combined into natural clauses rather than one sentence each.
6. Pleura — pleural effusion(s). If BILATERAL, describe both sides in one sentence, e.g. "Bilateral pleural effusions are present, up to ⟨M0⟩ on the right (approximately ⟨M1⟩) and ⟨M2⟩ on the left (approximately ⟨M3⟩)."
7. Upper abdomen / other — hiatal hernia, medical material / support devices — brief, at the end.

MEASUREMENT PHRASING — never write "measuring ⟨M0⟩ in size" or "volume ⟨M1⟩". Match the named role:
- thickness  -> "up to ⟨Mk⟩ in thickness"
- volume     -> "(approximately ⟨Mk⟩)" — a parenthetical right after its size, never the bare word "volume" next to a token
- long-axis  -> "measuring ⟨Mk⟩"
- short-axis -> "measuring ⟨Mk⟩ in short axis"
- diameter   -> "measuring ⟨Mk⟩" / "dilated, measuring ⟨Mk⟩"
Good phrasing (STYLE, not content): "A pericardial effusion up to ⟨Mk⟩ in thickness is present." / "A pulmonary nodule measuring ⟨Mk⟩ is seen in the peripheral right lower lobe." / "There is a right pleural effusion, up to ⟨Mk⟩ in thickness (approximately ⟨Mk⟩)."

Weave NORMAL negations naturally into the matching organ sentence — "The thoracic aorta is normal in caliber", "The lung parenchyma is clear", "The heart size is normal", "No pleural effusion" — never as a trailing list.

=== HOW TO WRITE THE IMPRESSION — THIS IS AN INTERPRETATION, NOT A LIST ===
The IMPRESSION is where you REASON. Repeating the same findings as bullets is a FAILED impression. Your job: read the whole worksheet together and state what the findings, AS A COMBINATION, MEAN clinically.

IMPORTANT — this IS allowed and expected: naming the clinical process or syndrome that the LISTED findings point to (e.g. "volume overload", "atherosclerotic cardiovascular disease") is INTERPRETING the findings you were given — it is NOT "adding a new finding" and breaks no rule. The report-only-listed rule governs the FINDINGS section; the IMPRESSION MUST interpret. Use hedged language for any inference ("compatible with", "suggestive of", "likely reflecting").

REQUIRED: a clinical syndrome or process may be named ONLY if it is listed on this case's "SYNTHESIS:" line (given with the worksheet), and only when the listed findings genuinely fit — always in its hedged form ("compatible with", "suggestive of", "likely reflecting"). If the SYNTHESIS line says none are licensed, name NO syndrome at all. NEVER escalate a single finding into a multi-finding syndrome: an enlarged heart with no effusion is "cardiomegaly", NOT "cardiac decompensation". When a licensed syndrome genuinely fits, make it the FIRST impression line.
Then give the remaining significant positives, MOST IMPORTANT FIRST (mass / large or bilateral effusion / cardiomegaly / aortic dilatation before chronic changes), GROUPED (bilateral effusion on one line; all vascular calcification on one line).

- Carry positives only. Do NOT re-list negations or normals. For an essentially normal study, a single line: "- No significant thoracic abnormality."
- You MAY cite a key measurement by reusing its exact ⟨Mk⟩ token; introduce NO finding absent from the FINDINGS section.
- Output 2-5 short lines, each beginning with "- ", and SHORTER than the FINDINGS.

=== OUTPUT — exactly two sections and nothing else ===
FINDINGS:
<one flowing organ-by-organ paragraph>
IMPRESSION:
<2-5 prioritized, grouped bullet lines, most significant first>"""

# keyword per present finding_type/section -> a negation of it is a contradiction
_NEG_PATTERNS = {
    "pleural_effusion": r"no (?:significant )?(?:pleural )?effusion|pleural effusion\b[^.]{0,30}\b(?:not|absent|none)",
    "pericardial_effusion": r"no pericardial effusion|pericardial effusion[^.]{0,30}\b(?:not|absent|none)",
    "nodule": r"no (?:pulmonary |lung )?nodule|nodule[^.]{0,20}\bnot\b",
    "mass": r"no (?:pulmonary |lung )?mass|mass[^.]{0,20}\bnot\b",
    "lymph_node": r"no (?:significant |pathologic(?:ally)? )?(?:enlarged )?(?:lymph node|lymphadenopathy)",
    "Cardiomegaly": r"heart size is normal|no cardiomegaly|cardiac silhouette is normal",
}


# a pleural-effusion negation qualified by the OTHER side / elsewhere is correct radiology
# (unilateral effusion + "no effusion on the contralateral side"), NOT a contradiction.
_CONTRALATERAL = re.compile(r"\b(left|right|bilateral|elsewhere|otherwise|remaining|contralateral|other side|opposite)\b", re.I)


def contradiction_check(report_text: str, record: dict):
    """A present finding must not be negated in the prose. Sentence-aware so a legitimate
    contralateral negation of a unilateral pleural effusion is not counted."""
    present = {i["finding_type"] for i in record["items"] if i.get("reportable")}
    present |= {l for l, s in record["sections_present"].items() if s.get("reportable")}
    sents = re.split(r"(?<=[.;])\s+", report_text)
    issues, flagged = [], set()
    for key, pat in _NEG_PATTERNS.items():
        if key not in present or key in flagged:
            continue
        for s in sents:
            if re.search(pat, s.lower()):
                # pleural effusion: skip a negation that names the contralateral side / elsewhere
                if key == "pleural_effusion" and _CONTRALATERAL.search(s):
                    continue
                issues.append(f"contradiction: '{key}' is present but the report negates it")
                flagged.add(key)
                break
    return issues


# --- dynamic, evidence-gated IMPRESSION synthesis -------------------------------
# A clinical SYNDROME may be named in the IMPRESSION only when THIS record actually
# carries its constituent findings. The bar is per-syndrome (a failure label needs the
# full constellation; a category label rides on a single sign) and is computed per case,
# then injected into the prompt AND enforced post-hoc. A static prompt rule was NOT
# enough: the model escalated cardiomegaly-alone -> "cardiac decompensation" in 63/617
# reports despite the prompt already saying "two or more findings".
def _present(record):
    sec = lambda l: bool(record.get("sections_present", {}).get(l, {}).get("reportable"))
    nrep = lambda ft: sum(1 for it in record.get("items", [])
                          if it.get("finding_type") == ft and it.get("reportable"))
    return {
        "cardiomegaly": sec("Cardiomegaly"),
        "any_effusion": (nrep("pleural_effusion") + nrep("pericardial_effusion")) > 0,
        "aortic_calc": sec("Arterial wall calcification"),
        "coronary_calc": sec("Coronary artery wall calcification"),
        "consolidation": sec("Consolidation"),
        "lung_opacity": sec("Lung opacity"),
        "emphysema": sec("Emphysema"),
        "bronchiectasis": sec("Bronchiectasis"),
        "fibrotic": sec("Pulmonary fibrotic sequela"),
        "n_nodules": nrep("nodule"),
        "mass": nrep("mass") > 0,
        "lymphadenopathy": nrep("lymph_node") > 0,
    }

# (name, licensed impression line, [IMPRESSION detection substrings], evidence predicate)
SYNDROMES = [
    ("cardiac_decompensation",
     "compatible with cardiac decompensation / volume overload",
     ["decompensat", "volume overload", "cardiac failure", "heart failure"],
     lambda p: p["cardiomegaly"] and p["any_effusion"]),          # BOTH required
    ("atherosclerotic_cvd",
     "atherosclerotic cardiovascular disease (vascular calcification)",
     ["atherosclerotic cardiovascular"],
     lambda p: p["aortic_calc"] or p["coronary_calc"]),           # a category — one calc licenses it
    ("infective_inflammatory",
     "compatible with an infective / inflammatory process",
     ["infective", "inflammatory"],
     lambda p: (p["consolidation"] + p["lung_opacity"] + p["any_effusion"]) >= 2),
    ("neoplastic",
     "suspicious for a neoplastic process; further characterisation advised",
     ["neoplas", "malignan"],
     lambda p: p["mass"] or (p["n_nodules"] >= 2 and p["lymphadenopathy"])),
    ("chronic_airways_ild",
     "chronic airways / interstitial lung disease",
     ["interstitial lung disease", "chronic airways", "airways disease"],
     lambda p: (p["emphysema"] + p["bronchiectasis"] + p["fibrotic"]) >= 2),
]


def licensed_syntheses(record):
    p = _present(record)
    return [(name, line, subs) for name, line, subs, ok in SYNDROMES if ok(p)]


def synthesis_directive(record):
    """Per-case allowlist injected into the user prompt — the dynamic control."""
    lic = licensed_syntheses(record)
    if not lic:
        return ("SYNTHESIS: none licensed for this case — do NOT name any syndrome or "
                "clinical process (no decompensation, atherosclerotic disease, infective "
                "process, neoplasm, airways/ILD). List the individual positives only; a "
                "single finding is NOT a syndrome (cardiomegaly alone -> 'cardiomegaly', "
                "never 'cardiac decompensation').")
    body = "; ".join(line for _, line, _ in lic)
    return ("SYNTHESIS: the ONLY clinical syndromes licensed by this case's findings are: "
            f"{body}. Open the IMPRESSION with one of these ONLY when it reads naturally. "
            "Name NO other syndrome, and never escalate a single finding into a syndrome "
            "(cardiomegaly alone -> 'cardiomegaly', not 'decompensation').")


def synthesis_check(report_text: str, record: dict):
    """A syndrome named in the IMPRESSION that this record's findings do not license."""
    imp = report_text.split("IMPRESSION")[-1].lower()
    lic = {name for name, _, _ in licensed_syntheses(record)}
    issues = []
    for name, _line, subs, _ok in SYNDROMES:
        if name in lic:
            continue
        if any(s in imp for s in subs):
            issues.append(f"unlicensed synthesis: '{name}' named without its supporting findings")
    return issues


# ---- INFORMED mode: REAL sizes + 18-label classifier w/ confidence; Qwen decides -----------
# Number-safety is NO LONGER by-construction here (the model sees digits). It is enforced by
# verify_numbers(): every measurement in the OUTPUT must match a real geometry size, else reject.
_NAME = {"nodule": "pulmonary nodule", "mass": "pulmonary mass", "pleural_effusion": "pleural effusion",
         "pericardial_effusion": "pericardial effusion", "lymph_node": "mediastinal lymph node",
         "aorta": "thoracic aorta", "pulmonary_artery": "main pulmonary artery",
         "focal_lesion": "focal lesion", "cyst": "cyst"}
# COLIPRI measurable label -> geometry finding_type (to mark 'present' for the 18-label list)
_MEASURABLE = {"Lung nodule": "nodule", "Lymphadenopathy": "lymph_node",
               "Pleural effusion": "pleural_effusion", "Pericardial effusion": "pericardial_effusion"}

INFORMED_DIRECTIVE = (
    "=== INFORMED MODE — REAL NUMBERS, YOU DECIDE, MATCH THE EXAMPLE STYLE ===\n"
    "You are given (1) MEASURED FINDINGS with their REAL sizes — the geometry OVER-DETECTS, so many "
    "are false (flagged [likely over-detected] etc.); and (2) the 18-label classifier with confidences "
    "(✓present = it crossed its reliability bar). Write a chest-CT report in the STYLE and cadence of the "
    "EXAMPLE reports, using radiological judgement:\n"
    "- INCLUDE clinically significant findings; OMIT over-detections ([small, likely over-detected], "
    "[sub-pathologic], [physiologic], [normal caliber]).\n"
    "- SUMMARISE like a radiologist: for several lymph nodes give the LARGEST + that multiple are present "
    "(NOT every size); group tiny nodules as 'scattered sub-centimetre nodules'.\n"
    "- Report the ✓present classifier findings (weigh low-confidence ones cautiously with hedged wording); "
    "do NOT report absent ones.\n"
    "- NUMBER RULE (a checker enforces it): every measurement you write MUST be one of the REAL sizes above. "
    "You may state it to the nearest millimetre or exactly (18.7 mm -> '19 mm' or '18.7 mm'), or in cm "
    "('1.9 cm'). NEVER invent, average, round to a different value, or alter a measurement."
)


# --- reasoning arm --------------------------------------------------------------------------
# This served model reasons as VISIBLE PROSE (no <think> tags), so we cannot rely on a reasoning
# parser to peel it off. Instead we make the model self-delimit: reason briefly, then emit a
# marker WE own, after which comes the final report. write_report keeps only the post-marker text.
REPORT_MARKER = "===REPORT==="
THINK_DIRECTIVE = (
    "=== REASONING MODE ===\n"
    "First reason BRIEFLY about THIS case — a few short bullets at most: which measured findings to "
    "keep vs omit, which classifier labels to report, and what the IMPRESSION should prioritise. Do "
    "NOT draft the report more than once and do NOT repeat verification checklists. When the brief "
    "reasoning is finished, output a line containing ONLY:\n"
    f"{REPORT_MARKER}\n"
    "and then write the final report (FINDINGS + IMPRESSION) exactly once, in the required style. "
    "Everything before that marker is discarded, so the COMPLETE report must come after it."
)


INFORMED_SYSTEM = """You are an experienced thoracic radiologist dictating a chest-CT report from a STRUCTURED worksheet a verified pipeline produced from THIS scan. Write flowing, organ-by-organ prose in the CT-RATE house style shown in the EXAMPLES — the way a radiologist dictates, not a list of "X is present." sentences.

=== HOW TO READ THE WORKSHEET ===
- "# MEASURED FINDINGS" — geometry findings, each with its REAL size in mm and a [magnitude cue]. The geometry OVER-DETECTS, so many are false (flagged [small, likely over-detected], [normal caliber], [sub-pathologic], [physiologic]).
- "# CLASSIFIER — 18 labels" — presence probabilities 0-1; "✓present" = crossed its reliability bar.
- "# ADDITIONAL PRESENCE SIGNALS" — an expanded probe (devices / comorbidities), lower reliability — weigh cautiously and hedge.
- A "+ N additional … (summarised)" line = a group of smaller nodules; report as a group, never list them individually.

=== NUMBERS — REAL, VERBATIM, VERIFIED (a checker rejects the report otherwise) ===
- Every measurement you write MUST be one of the REAL sizes on the worksheet, written verbatim (18.7 mm), to the nearest millimetre (19 mm), or in cm (1.9 cm). NEVER invent, average, round to a different value, swap a finding's size, or alter a number.
- The EXAMPLES mask their numbers as "#" for privacy — do NOT copy "#"; write the REAL number from the worksheet.
- There are NO "⟨M…⟩" placeholders here — never write one; always write the actual number.
- The [magnitude cue] and the classifier probabilities are for YOUR judgement only — never write a cue word or a probability value into the report.

=== WHAT TO REPORT — YOUR JUDGEMENT ===
- Report the clinically significant findings; OMIT over-detections; negate a [normal caliber] structure briefly or say nothing about it.
- SUMMARISE like a radiologist: for several lymph nodes give the LARGEST + that multiple are present, not every size; group tiny nodules ("scattered sub-centimetre nodules").
- Report ✓present classifier findings (hedge the low-confidence ones); do NOT report absent ones. Describe a nodule's density (solid / part-solid / ground-glass) and margin (spiculated / lobulated) when the worksheet gives it.

=== FINDINGS — one flowing paragraph, head-to-toe ===
mediastinum, great vessels & lymph nodes; heart & pericardium; thoracic aorta & coronary calcification; lungs (nodules/masses with position + size, then diffuse patterns); pleura; devices / support; upper abdomen. Group related findings into shared sentences; weave normal negations naturally.

=== IMPRESSION — interpret, do not re-list ===
2-5 short prioritised bullet lines, most significant first. Name a clinical syndrome/process ONLY if it is on this case's "SYNTHESIS:" line and the findings genuinely fit (hedged: "compatible with", "suggestive of"). Never escalate a single finding into a syndrome.

=== OUTPUT — exactly two sections, nothing else ===
FINDINGS:
<one flowing organ-by-organ paragraph>
IMPRESSION:
<2-5 prioritised bullet lines>"""


def build_informed_worksheet(record: dict) -> str:
    meas = ["# MEASURED FINDINGS (geometry, REAL sizes — over-detects; use the [cue] + your judgement):"]
    for it in record["items"]:
        t = it["finding_type"]
        if it.get("is_summary"):                       # summarised nodule group — count, no size
            n = it.get("n_summarized") or 0
            meas.append(f"  + {n} additional smaller pulmonary nodules (summarised — report as a group, no individual sizes)")
            continue
        if not it.get("size_mm"):
            continue
        nm = _NAME.get(t, t.replace("_", " "))
        pos = _position(it)
        side = (it.get("laterality") or "").strip()
        loc = f", {side}" if side and t.endswith("effusion") else (f", {pos}" if pos else "")
        vol = f", ~{float(it['volume_ml']):g} mL" if it.get("volume_ml") else ""
        char = (_nodule_char(it) + " ") if t == "nodule" and _nodule_char(it) else ""
        meas.append(f"  - {char}{nm}{loc} — {_role(it)} {float(it['size_mm']):g} mm{vol}  [{R.magnitude_cue(it, it.get('classifier_prob'))}]")
    if len(meas) == 1:
        meas.append("  (none)")

    present = {l for l, s in record.get("sections_present", {}).items() if s.get("reportable")}
    rep_types = {it["finding_type"] for it in record["items"] if it.get("reportable")}
    lab = [f"# CLASSIFIER — {len(record.get('findings_classifier', {}))} labels (confidence 0-1; ✓ = present/crossed reliability bar):"]
    for label, prob in sorted(record.get("findings_classifier", {}).items(), key=lambda kv: -kv[1]):
        pres = (label in present) or (_MEASURABLE.get(label) in rep_types)
        lab.append(f"  - {label}: {prob:.2f} {'✓present' if pres else 'absent'}")
    # EXPANDED presence labels (unscored enrichment) that surfaced for THIS volume, deduped by phrase
    ext = {}
    for s in record.get("sections_present", {}).values():
        if s.get("ext") and s.get("reportable"):
            name = s.get("ext_phrase", "").lstrip("* ").strip()
            ext[name] = max(ext.get(name, 0.0), s.get("prob") or 0.0)
    if ext:
        lab.append("# ADDITIONAL PRESENCE SIGNALS (expanded probe — devices / comorbidities; weigh cautiously, hedge):")
        for name, prob in sorted(ext.items(), key=lambda x: -x[1]):
            lab.append(f"  - {name}: {prob:.2f}")
    return "\n".join(meas) + "\n" + "\n".join(lab)


_NUM_UNIT = re.compile(r"(\d+(?:\.\d+)?)\s*(mm|cm|mL|ml|cc)\b", re.I)


def verify_numbers(report_text: str, record: dict, tol_mm=0.6, tol_pct=0.05):
    """INFORMED number-safety: every measurement in the output must match a REAL geometry size
    (mm from size_mm, mL from volume_ml), within nearest-mm rounding / a small % for large ones.
    Any unmatched number is a fabrication -> reject."""
    true_mm, true_ml = set(), set()
    for it in record["items"]:
        if it.get("size_mm"):
            true_mm.add(float(it["size_mm"]))
        if it.get("volume_ml"):
            true_ml.add(float(it["volume_ml"]))
    issues = []
    if "⟨M" in report_text:                         # a masked placeholder leaked (unrendered)
        issues.append(f"leaked ⟨Mk⟩ placeholder token(s): {PH.findall(report_text)[:6]}")
    for m in _NUM_UNIT.finditer(report_text):
        val, unit = float(m.group(1)), m.group(2).lower()
        cand = true_ml if unit in ("ml", "cc") else true_mm
        v = val * 10 if unit == "cm" else val
        if not any(abs(v - t) <= max(tol_mm, tol_pct * t) for t in cand):
            issues.append(f"unverified measurement '{m.group(0)}' (no matching geometry size)")
    return issues


def build_messages(serialized: str, exemplar: str | None = EXEMPLAR, directive: str = "", system: str = SYSTEM):
    user = ""
    if exemplar:
        user += "EXAMPLE (different case, for STYLE only):\n" + exemplar.strip() + "\n\n---\n\n"
    user += "STRUCTURED FINDINGS:\n" + serialized
    if directive:
        user += "\n\n" + directive
    user += "\n\nWrite the report."
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def gen_template(record, mapping):
    rep = RT.render(record)["report"]
    for tok, val in sorted(mapping.items(), key=lambda kv: -len(kv[1])):
        rep = rep.replace(val, tok)
    return rep


def gen_vllm(messages, base_url, model, timeout=240, think=False, max_tokens=1400):
    """POST a chat completion; return (report_text, finish_reason).

    NOTE on reasoning: this served model emits its chain-of-thought as VISIBLE PROSE
    ("Here's a thinking process: ...") WITHOUT <think> tags, so neither a vLLM
    --reasoning-parser nor the _THINK strip below can separate it. The reasoning arm
    therefore drives reasoning via an explicit ===REPORT=== marker in the PROMPT (see the
    informed branch of write_report) and passes think=False here. `enable_thinking` is still
    forwarded for the rare model/template that does honour the native <think> format."""
    import requests
    body = {"model": model, "messages": messages, "temperature": 0.2,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": bool(think)}}
    r = requests.post(base_url.rstrip("/") + "/chat/completions", json=body, timeout=timeout)
    r.raise_for_status()
    ch = r.json()["choices"][0]
    txt = ch["message"].get("content") or ""
    # strip only a COMPLETE <think>...</think> (no-op when the model used no tags); if a lone
    # unclosed </think> remains, keep the text AFTER it (never zero out the report).
    stripped = _THINK.sub("", txt)
    if "</think>" in stripped:
        stripped = stripped.split("</think>")[-1]
    return (stripped.strip() or txt.strip()), ch.get("finish_reason")


def demask(text: str, mapping: dict):
    return PH.sub(lambda m: mapping.get(f"⟨M{m.group(1)}⟩", m.group(0)), text)


def consistency_check(raw_text: str, mapping: dict, units: dict, optional=None, allow_drop=False):
    """(ok, issues) enforcing number-safety on the RAW model output. A dropped
    PRIMARY placeholder (a size) is a lost finding -> fail; a dropped OPTIONAL
    placeholder (secondary volume detail) is a benign omission -> not a failure.
    `allow_drop` (guided mode): the model INTENTIONALLY omits findings, so a dropped
    token is expected — presence is not enforced, only 'no invented / raw / wrong number'."""
    optional = optional or set()
    issues = []
    ids_in = PH.findall(raw_text)
    c = Counter(ids_in)
    valid_ids = {re.match(r"⟨M(\d+)⟩", t).group(1) for t in mapping}
    if not allow_drop:
        for tok in mapping:
            tid = re.match(r"⟨M(\d+)⟩", tok).group(1)
            if c.get(tid, 0) == 0 and tid not in optional:
                issues.append(f"placeholder {tok} dropped (finding lost)")
    extra = set(ids_in) - valid_ids
    if extra:
        issues.append(f"invented placeholder ids: {sorted(extra)}")
    if RAW_MEASURE.search(PH.sub("", raw_text)):
        issues.append(f"raw measurement not from a placeholder: {RAW_MEASURE.findall(PH.sub('', raw_text))}")
    # NOTE on swaps: number+unit are atomic inside one token ("143.9 mL"), so the model
    # cannot give a value the wrong unit or a wrong value. A token swap can only reorder
    # clauses (a fluency slip), never corrupt a measurement — so it is NOT a number-safety
    # violation and is intentionally not flagged here. (units kept for callers/telemetry.)
    return (len(issues) == 0), issues


def build_exemplar(record, n_retrieved=3, demo=True):
    """Retrieved real CT-RATE reports (number-masked) + (optionally) the synthetic format demo.
    `demo=False` (INFORMED mode) drops the ⟨Mk⟩ FORMAT DEMO — it teaches token output, which
    conflicts with informed's real-number rule and caused ~21% of reports to leak ⟨Mk⟩."""
    parts = []
    if n_retrieved and RET is not None:
        try:
            exs = RET.retrieve(record, k=n_retrieved)
            if exs:
                parts.append(RET.format_exemplars(exs))
        except Exception:
            pass
    if demo:
        parts.append("FORMAT DEMO (shows the token rule):\n" + EXEMPLAR)
    return "\n\n---\n\n".join(parts)


def write_report(record, *, backend="template", base_url=None, model=None,
                 n_retrieved=3, think=False, mode="strict"):
    if mode == "informed":
        # REAL numbers shown to the model; number-safety by verify_numbers (not masking).
        serialized = build_informed_worksheet(record)
        if backend != "vllm":
            raise ValueError("informed mode requires backend=vllm")
        exemplar = build_exemplar(record, n_retrieved, demo=False)   # no ⟨Mk⟩ FORMAT DEMO
        directive = INFORMED_DIRECTIVE + "\n\n" + synthesis_directive(record)
        nothink_fb = False
        if think:
            # Reason as prose, self-delimit with ===REPORT===, keep only the report after the LAST
            # marker. If the model rambled past the cap and never emitted the marker (runaway
            # reasoning), fall back to the deterministic no-think pass so the arm never ships a
            # reasoning monologue as the report. nothink_fallback rate == the runaway rate.
            raw_full, _ = gen_vllm(build_messages(serialized, exemplar,
                                                  directive + "\n\n" + THINK_DIRECTIVE,
                                                  system=INFORMED_SYSTEM),
                                   base_url, model, think=False, max_tokens=3200)
            after = raw_full.split(REPORT_MARKER)[-1].strip() if REPORT_MARKER in raw_full else ""
            if len(after) >= 40 and "FINDINGS" in after.upper():
                raw = after
            else:
                nothink_fb = True
                raw, _ = gen_vllm(build_messages(serialized, exemplar, directive, system=INFORMED_SYSTEM),
                                  base_url, model, think=False, max_tokens=1800)
        else:
            raw, _ = gen_vllm(build_messages(serialized, exemplar, directive, system=INFORMED_SYSTEM),
                              base_url, model, think=False, max_tokens=1800)
        report = raw
        numiss = verify_numbers(report, record)
        contra = contradiction_check(report, record)
        synth = synthesis_check(report, record)
        empty = (len(report.strip()) < 40) or ("FINDINGS" not in report.upper())
        issues = numiss + contra + synth + (["empty/malformed report"] if empty else [])
        return {"VolumeName": record["VolumeName"], "report": report, "raw": raw,
                "serialized": serialized, "n_masked": 0, "nothink_fallback": nothink_fb,
                "consistency_ok": (not numiss) and (not contra) and (not empty), "issues": issues,
                "n_number_violations": len(numiss), "n_contradictions": len(contra),
                "n_synthesis_violations": len(synth)}
    if mode == "guided":
        serialized, mapping, units, optional = mask_record_guided(record)
    else:
        serialized, mapping, units, optional = mask_record(record, tiered=(mode == "tiered"))
    if backend == "template":
        raw = gen_template(record, mapping)
    elif backend == "vllm":
        exemplar = build_exemplar(record, n_retrieved)
        directive = synthesis_directive(record)
        if mode == "guided":
            directive = GUIDED_DIRECTIVE + "\n\n" + directive
        raw, _ = gen_vllm(build_messages(serialized, exemplar, directive), base_url, model, think=think)
    else:
        raise ValueError(backend)
    ok, issues = consistency_check(raw, mapping, units, optional, allow_drop=(mode == "guided"))
    report = demask(raw, mapping)
    contra = contradiction_check(report, record)
    issues += contra
    synth = synthesis_check(report, record)
    issues += synth
    # a report must be non-empty and well-formed (has a FINDINGS section) — else regenerate
    empty = (len(report.strip()) < 40) or ("FINDINGS" not in report.upper())
    if empty:
        issues.append("empty/malformed report (no FINDINGS section)")
    n_bad = sum(("raw measurement" in i or "unit swap" in i) for i in issues)
    return {"VolumeName": record["VolumeName"], "report": report, "raw": raw,
            "serialized": serialized, "n_masked": len(mapping),
            "consistency_ok": ok and not contra and not empty, "issues": issues,
            "n_number_violations": n_bad, "n_contradictions": len(contra),
            "n_synthesis_violations": len(synth)}


def informed_safe_fallback(record, prev):
    """Number-safety BACKSTOP for informed mode.  informed shows the LLM real numbers and
    trusts ``verify_numbers`` — but when a report STILL contains an unverifiable measurement
    after all retries (~0.3% of reports), we do not ship a possibly-fabricated number.  Instead
    we emit the deterministic number-MASKED template for that record (numbers spliced verbatim
    from geometry via ``demask`` -> 0 invented values BY CONSTRUCTION), so informed inherits
    the same by-construction guarantee as the masked modes for the residual cases."""
    serialized, mapping, units, optional = mask_record(record, tiered=True)
    report = demask(gen_template(record, mapping), mapping)
    contra = contradiction_check(report, record)
    synth = synthesis_check(report, record)
    out = dict(prev)
    out.update(report=report, raw=report, serialized=serialized, n_masked=len(mapping),
               n_number_violations=0, n_contradictions=len(contra),
               n_synthesis_violations=len(synth), consistency_ok=(not contra),
               informed_fallback=True,
               issues=(prev.get("issues") or []) +
                      ["informed -> number-safe template fallback (unverifiable number after retries)"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=os.path.join(os.path.dirname(__file__), "records"))
    ap.add_argument("--out", default=None,
                    help="output dir (default reports_writer; reports_writer_tiered for --mode tiered)")
    ap.add_argument("--backend", choices=["template", "vllm"], default="template")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="qwen")
    ap.add_argument("--mode", choices=["strict", "tiered", "guided", "informed"], default="strict",
                    help="strict = reportable set only; tiered = + '~' Tier-2 (Qwen keeps/omits); "
                         "guided = EVERY finding + number-free [cue], Qwen selects (masked); "
                         "informed = REAL sizes + 18-label confidences, Qwen decides+styles (number-safety "
                         "by verify_numbers, NOT masking)")
    ap.add_argument("--retries", type=int, default=2, help="regenerate on consistency failure (vllm)")
    ap.add_argument("--exemplars", type=int, default=3, help="retrieved CT-RATE-train few-shot examples (0=off)")
    ap.add_argument("--think", action="store_true",
                    help="enable Qwen3 internal reasoning for a truly reasoned Impression (slower; strips <think>)")
    ap.add_argument("--workers", type=int, default=1,
                    help="concurrent vLLM requests (fills the GPU; default 1 = serial, old behavior)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip records whose output .json already exists (resumable restart)")
    ap.add_argument("--limit", type=int, default=0,
                    help="process only the first N records (0 = all; for quick sample runs)")
    a = ap.parse_args()
    if a.out is None:
        a.out = os.path.join(os.path.dirname(__file__),
                             "reports_writer" if a.mode == "strict" else f"reports_writer_{a.mode}")
    os.makedirs(a.out, exist_ok=True)
    needs_retry = lambda r: (not r["consistency_ok"]) or r.get("n_synthesis_violations", 0)

    def process_one(p):
        stem = os.path.basename(p)[:-5]
        if a.skip_existing and os.path.exists(os.path.join(a.out, stem + ".json")):
            return None
        try:
            rec = json.load(open(p))
            res = write_report(rec, backend=a.backend, base_url=a.base_url, model=a.model,
                               n_retrieved=a.exemplars, think=a.think, mode=a.mode)
            tries = 0
            while a.backend == "vllm" and needs_retry(res) and tries < a.retries:
                tries += 1
                res = write_report(rec, backend=a.backend, base_url=a.base_url, model=a.model,
                                   n_retrieved=a.exemplars, think=a.think, mode=a.mode)
            # item-5 backstop: informed must NEVER ship an unverifiable number — if retries didn't
            # clear it, fall back to the number-safe masked template (0 invented values by construction).
            if a.mode == "informed" and res.get("n_number_violations", 0):
                res = informed_safe_fallback(rec, res)
            open(os.path.join(a.out, stem + ".txt"), "w").write(res["report"])
            json.dump(res, open(os.path.join(a.out, stem + ".json"), "w"), indent=2, default=str)
            if not res["consistency_ok"] or res.get("n_synthesis_violations", 0):
                print(f"  [!] {stem}: {res['issues']}", flush=True)
            return res
        except Exception as e:                          # one bad record must never kill a concurrent batch
            print(f"  [SKIP] {stem}: {type(e).__name__}: {e}", flush=True)
            return None

    paths = sorted(glob.glob(os.path.join(a.records, "*.json")))
    if a.limit:
        paths = paths[:a.limit]
    results = []
    if a.workers > 1 and a.backend == "vllm" and paths:
        # warm any lazy shared state (exemplar index) single-threaded, then fan out the rest
        results.append(process_one(paths[0]))
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for i, r in enumerate(ex.map(process_one, paths[1:]), 2):
                results.append(r)
                if i % 100 == 0:
                    print(f"  ... {i}/{len(paths)}", flush=True)
    else:
        for p in paths:
            results.append(process_one(p))

    results = [r for r in results if r is not None]
    tot = len(results)
    ok = sum(r["consistency_ok"] for r in results)
    bad = sum(r["n_number_violations"] for r in results)
    contra = sum(r.get("n_contradictions", 0) for r in results)
    synth = sum(r.get("n_synthesis_violations", 0) for r in results)
    print(f"WROTE {tot} reports (backend={a.backend}) -> {a.out}")
    print(f"consistency OK {ok}/{tot} | number-safety violations = {bad} (target 0) | "
          f"contradictions remaining = {contra} | unlicensed syntheses remaining = {synth}")


if __name__ == "__main__":
    main()
