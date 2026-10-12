"""Deterministic finding-localization extractor for chest CT reports: English (CT-RATE style) and German
(in-house cohort). Like the measurement metric, the SAME extractor runs on the reference and on the generated
report, so reference-vs-reference scores 100 by construction (no extractor-vs-native-gold ceiling).

    extract(text) -> Extraction(tuples, present)
      tuples   {(cls, level, code)}: level 'side' (R, L), 'lobe' (RUL RML RLL LUL LLL),
               'seg' (R1..R10, L1+2, L3, L4, L5, L6, L7+8, L9, L10)
      present  finding classes asserted (non-negated) in a lung-context clause

Pipeline: sentences -> clauses -> finding mentions (+ NegEx-style negation) and location units
(side / lobe / segment / zone tokens, side resolved per language) -> each unit attached to the nearest
finding group -> codes. Pleural classes (PLEFF, PTX, PLTH) are localized to the side only; lymph nodes are
recognised (so they do not absorb lung locations) but not scored.

    python loc_extract.py "text ..."     # debug print
"""
from __future__ import annotations

import re
import sys
from bisect import bisect_right
from dataclasses import dataclass, field

PARENCHYMA = ("NOD", "OPAC", "ATF", "EMPH", "BRON", "OTHER")
PLEURAL = ("PLEFF", "PTX", "PLTH")
SCORED = PARENCHYMA + PLEURAL

# ---------------------------------------------------------------- findings (lower-cased text)
_FINDINGS = [  # (class, regex); earlier entries win overlaps
    ("LN", r"\b\w*lymph\s*nod\w*|\b\w*lymphknoten\w*|\blymphaden\w*|\blk\b|\blymphom\w*"),
    ("PLEFF", r"\b(?:pleural\s+)?effusions?\b|\b\w*erg(?:u|ü|ue)ss\w*|\bhydrothora\w*"),
    ("PTX", r"\b\w*pneumothora\w*"),
    ("PLTH", r"\bpleural\s+(?:thickening|plaques?|calcifications?)\b|\b\w*pleura(?:verdickung|plaque|schwiele|"
             r"verkalkung)\w*|\bpleurale?[nrs]?\s+(?:verdickung|plaque|schwiele|verkalkung)\w*"),
    ("NOD", r"\b\w*nodul\w*|\bnoduli\b|\bmass(?:es)?\b|\btumou?r\w*|\bneoplas\w*|\b\w*metasta\w*|\b\w*granulom\w*|"
            r"\bspace[- ]occupying\b|\bmalignan\w*|\b\w*rundherd\w*|\bherd(?:e|en|es|befund\w*|f(?:ö|o)rmig\w*)?\b|"
            r"\b\w*knoten\b|\b\w*kn(?:ö|o)tchen\w*|\braumforderung\w*|\b\w*karzinom\w*|\bcarcinom\w*"),
    ("OPAC", r"\bconsolidat\w*|\bground[- ]?glass\w*|\bggo\b|\b\w*infiltrat\w*|\b\w*pneumoni\w*|\bcrazy[- ]paving\b|"
             r"\bpneumonitis\b|\binflammat\w*|\binfect\w*|\b\w*konsolid\w*|\b\w*milchglas\w*|\bentz(?:ü|u|ue)ndl\w*|"
             r"\binfekt\w*|\bfl(?:ä|a|ae)chig\w*\s+verdichtung\w*|\b(?:alveolar|air[- ]?space)\s+(?:opacit\w*|disease|"
             r"filling)"),
    ("ATF", r"\b\w*telecta\w*|\b\w*telekta\w*|\bhypoventilat\w*|\bhypoaerat\w*|\bminderbel(?:ü|u|ue)ft\w*|"
            r"\bbel(?:ü|u|ue)ftungsst(?:ö|o|oe)rung\w*|\bfibro\w*|\b\w*fibros\w*|\bfibrotisch\w*|\bscar\w*|\bsequel\w*|"
            r"\breticul\w*|\bhoneycomb\w*|\binterstitial\b|\bseptal\s+thicken\w*|\b\w*narb\w*|\bresidu\w*|\bstreifig\w*|"
            r"\bstr(?:ä|a|ae)ng\w*|\bretikul\w*|\bhonigwab\w*|\binterstitiell\w*|\b(?:linear|band[- ]like|plate[- ]like)\s+"
            r"(?:densit\w*|opacit\w*|bands?|changes?)|\bbands?\b"),
    ("EMPH", r"\b\w*emphysem\w*|\bbull(?:a|ae|ous|(?:ö|o|oe)s\w*)\b|\bblebs?\b|\bcysts?\b|\bcystic\b|\b\w*zyst\w*|"
             r"\bpneumatoc[ae]le\w*|\bpneumatozele\w*"),
    ("BRON", r"\bbronchiect\w*|\bbronchiolect\w*|\b\w*bronchiekt\w*|\b\w*bronchiolekt\w*|\bperibronch\w*|"
             r"\bbronch\w*\s+wall\s+thicken\w*|\b\w*bronchialwand\w*|\bmucus\b|\bmucoid\b|\bmucous\s+plug\w*|"
             r"\b\w*mukus\w*|\bschleim\w*|\bsekretverhalt\w*|\btree[- ]in[- ]bud\w*|\bbronchiolitis\b|\bbronchitis\b|"
             r"\bair[- ]trapping\b|\bmosai\w*"),
    ("OTHER", r"\blesions?\b|\bopacit(?:y|ies)\b|\bdensit(?:y|ies)\b|\b\w*l(?:ä|a|ae)sion\w*|\b\w*verdichtung\w*|"
              r"\bverschattung\w*|\bdichteanhebung\w*|\bdichtevermehrung\w*|\btr(?:ü|u|ue)bung\w*|\bcavit\w*|\b\w*kavern\w*"),
]
_FINDINGS = [(c, re.compile(p)) for c, p in _FINDINGS]
_NOT_PLEFF = re.compile(r"peri[ck]ard|gelenk|joint")

# ---------------------------------------------------------------- context gating
_LUNG_CTX = re.compile(
    r"\blungs?\b|\bpulmon\w*|\blob(?:e|es|ar)\b|\bsegment\w*|\blingul\w*|\b\w*pleura\w*|\bhemithora\w*|\bparenchym\w*|"
    r"\bsubpleural\w*|\bperihil\w*|\bfissur\w*|\bapex\b|\bapices\b|\bbases\b|\bbasal\w*|\bbasilar\b|\bbronch\w*|"
    r"\bairways?\b|\b\w*lunge\w*|\b\w*lungen\w*|\b\w*lappen\w*|\binterlob\w*|\blappenspalt\w*|\bapikal\w*|"
    r"\brul\b|\brml\b|\brll\b|\blul\b|\blll\b|\bintrapulmon\w*")
_ORGAN = re.compile(
    r"liver|hepat|leber|kidney|renal|niere|adrenal|spleen|splen|milz|pancrea|pankrea|thyroid|schilddr|struma|"
    r"breast|mamma|mammar|vertebra|wirbel|spine|spinal|\bbws\b|\blws\b|\bhws\b|\bbones?\b|osseous|knoch|oss(?:ä|a|ae)r|"
    r"\bribs?\b|rippe|sternum|clavic|klavik|scapul|skapul|humer|gallbladder|gallenblase|stomach|gastric|magen|"
    r"esophag|oesophag|(?:ö|o)sophag|bowel|colon|kolon|darm|\bheart\b|cardiac|herz|pericard|perikard|aort|coronar|"
    r"koronar|atri(?:um|al)|vorhof|ventric|ventrik|valv|klappe|thymus|axill|\bneck\b|\bhals|shoulder|schulter|"
    r"soft tissue|weichteil|muscle|muskel|subcutan|subkutan|chest wall|thoraxwand|brustwand")

# ---------------------------------------------------------------- negation (NegEx-style)
_PRE_NEG = re.compile(r"\b(?:no|not|without|none|neither|nor|absence of|negative for|free of|kein\w*|ohne|nicht|"
                      r"weder|frei von|ausschluss)\b")
_POST_NEG = re.compile(
    r"\b(?:not (?:been |be )?(?:observed|detected|seen|identified|noted|present|evident|visuali[sz]ed|demonstrated|"
    r"found|apparent|appreciated|shown|recogni[sz]ed)|nicht (?:mehr )?(?:sicher )?(?:nachweisbar|abgrenzbar|"
    r"erkennbar|darstellbar|nachzuweisen|abzugrenzen|sichtbar|vorhanden|zu sehen)|ausgeschlossen|no longer)\b")
_PSEUDO = re.compile(
    r"\b(?:no (?:significant |marked |substantial |relevant |interval )?(?:change|increase|progression|growth|"
    r"difference|enlargement)s?|not (?:significantly )?(?:changed|increased|progressed|enlarged)|keine?[nrs]? "
    r"(?:wesentliche[nrs]? |relevante[nrs]? |signifikante[nrs]? )?(?:befund)?(?:(?:ä|a|ae)nderung|ver(?:ä|a|ae)nderung|"
    r"gr(?:ö|o|oe)(?:ß|ss)enprogredienz|progredienz|gr(?:ö|o|oe)(?:ß|ss)enzunahme|zunahme)\w*|nicht (?:wesentlich |"
    r"relevant )?(?:ver(?:ä|a|ae)ndert|progredient|gr(?:ö|o|oe)(?:ß|ss)enprogredient)\w*|cannot be (?:excluded|ruled out)|"
    r"not (?:be )?(?:excluded|ruled out)|nicht (?:sicher )?auszuschlie\w*)")
_NEG_STOP = re.compile(  # an existence predicate closes a pre-negation scope
    r"\b(?:(?:is|are|was|were) (?:observed|detected|seen|noted|present|evident|identified|found)|there (?:is|are)|"
    r"(?:findet|finden|zeigt|zeigen) sich|imponier\w*|bestehen|besteht)\b")

# ---------------------------------------------------------------- location tokens
_SIDE_VAL = {"right": "R", "left": "L", "both": "B", "bilateral": "B", "bilaterally": "B"}
_SIDE_EN = re.compile(r"\b(right|left|both|bilateral|bilaterally)\b(?!-(?:hand|expan))")
_SIDE_DE_FWD = re.compile(r"\b(recht(?:e|en|er|es|em)|link(?:e|en|er|es|em)|(?:rechts|links|beid)seitig(?:e|en|er|es|em)|"
                          r"beide[nrs]?|bilateral(?:e|en|er|es|em))\b")
_SIDE_DE_BWD = re.compile(r"\b(rechts|links|re|li|rechtsseitig|linksseitig|beidseits|beidseitig|bds)\b(?!-)")
_LOBE_EN = re.compile(r"\b((?:upper|middle|lower|superior|inferior)(?:(?:\s*,\s*|\s+and\s+|\s+or\s+|\s*/\s*|\s*-\s*|"
                      r"\s*&\s*)(?:upper|middle|lower|superior|inferior))*)[\s-]+lob(?:e|es|ar)\b")
_LOBE_DE = re.compile(r"\b(?:lungen)?((?:ober|mittel|unter)(?:-?\s*(?:,|und|bzw|oder|sowie|/)\s*(?:lungen)?"
                      r"(?:ober|mittel|unter))*)-?\s?lappen\w*")
# split German forms ('im rechten oberen Lappen', 'unteren Lobe', 'oberen und unteren Lappen') and '-lobus/-lobe'
# compounds ('Mittellobus'); added 2026-10-11 (story_checks/E1_extractor_fix), same rule on reference and report
_ADJ_DE = r"(?:ober|unter|mittler|mittel)(?:e|en|er|es|em|ste|sten|ster|stem|eren)?"
_LOBE_DE_SPLIT = re.compile(rf"\b({_ADJ_DE}(?:\s*(?:,|und|bzw\.?|oder|sowie|/)\s*{_ADJ_DE})*)\s+(?:lungen)?"
                            r"(?:lappens?|lob(?:e|en|es|us|er|ar\w*))\b")
_LOBE_DE_LOB = re.compile(r"\b(?:lungen)?((?:ober|mittel|unter)(?:-?\s*(?:,|und|bzw|oder|sowie|/)\s*(?:lungen)?"
                          r"(?:ober|mittel|unter))*)-?\s?lob(?:e|en|es|us)\b")
_LOBE_ABBR = re.compile(r"\b(RUL|RML|RLL|LUL|LLL|OL|ML|UL)\b")          # case-sensitive, original text
_LING = re.compile(r"\blingul\w*")
_ALL_LOBES = re.compile(r"\b(?:allen|s(?:ä|a|ae)mtlichen|all(?:\s+the)?|all\s+lung)\s+(?:lungen)?(?:lappen|lobes)\b")
_ZONE = re.compile(r"\b(?:(rechts|links)(basal|apikal)\w*|bi(basilar|basal|apical|apikal)\w*|(apex|apices|apical|"
                   r"apically|apikal\w*|lungenspitze\w*)|(bases|base|basal\w*|basilar|basally|lungenbas\w*)|"
                   r"(upper|lower)\s+zones?)\b")
_SEGN_EN = (r"apicoposterior|anteromedial(?:[\s-]+basal)?|medial[\s-]+basal|mediobasal|anterior[\s-]+basal|anterobasal|"
            r"lateral[\s-]+basal|laterobasal|posterior[\s-]+basal|posterobasal|superior[\s-]+lingular|"
            r"inferior[\s-]+lingular|apical|posterior|anterior|lateral|medial|superior")
_SEG_EN = re.compile(rf"\b((?:{_SEGN_EN})(?:(?:\s*,\s*|\s+and\s+|\s+or\s+|\s*/\s*)(?:{_SEGN_EN}))*)\s+(?:sub)?segments?\b")
_SEG_DE = re.compile(r"\b(apikoposterior|anteromedial|mediobasal|anterobasal|ventrobasal|laterobasal|posterobasal|"
                     r"dorsobasal|apikal|spitzen|posterior|anterior|lateral|medial|superior|inferior|dorsal|ventral)"
                     r"\w*\s*-?(?:(?:ober|mittel|unter)lappen|lingula)?segment\w*")
_SEG_WORD = re.compile(r"\b(apicoposterior|apikoposterior|posterobasal|dorsobasal|laterobasal|anterobasal|ventrobasal|"
                       r"mediobasal|spitzensegment)\w*")
_SEG_LING_SUB = re.compile(r"\blingul\w*\s+segments?\s+(superior|inferior)\b")
_SEG_NUM = re.compile(r"\bS\s?(10|[1-9])(?:\s?(?:\+|/|-|und|and)\s?S?(10|[1-9]))?\b")   # case-sensitive
_SEG_NUM2 = re.compile(r"\bsegments?\s?(10|[1-9])\b")

_SEG_CANON = [  # (regex on the matched name, canonical name)
    (r"apicoposterior|apikoposterior", "apicoposterior"), (r"anteromedial", "anteromedial_basal"),
    (r"medial[\s-]+basal|mediobasal", "medial_basal"), (r"anterior[\s-]+basal|anterobasal|ventrobasal", "anterior_basal"),
    (r"lateral[\s-]+basal|laterobasal", "lateral_basal"), (r"posterior[\s-]+basal|posterobasal|dorsobasal",
                                                             "posterior_basal"),
    (r"superior[\s-]+lingular", "sup_lingular"), (r"inferior[\s-]+lingular", "inf_lingular"),
    (r"apical|apikal|spitzen", "apical"), (r"posterior|dorsal", "posterior"), (r"anterior|ventral", "anterior"),
    (r"lateral", "lateral"), (r"medial", "medial"), (r"superior", "superior"), (r"inferior", "inferior"),
]
_SEG_CANON = [(re.compile(p), n) for p, n in _SEG_CANON]
_EN_MODIFIES = re.compile(r"\s*(?:-?\s*sided\s+)?(?:lung'?s?\s+)?(?:upper|middle|lower|superior|inferior|lobes?\b|lingul|"
                          r"apical|apex|apices|basal|bases?\b|basilar|hilar|perihilar)")
_SEG_FWD = re.compile(r"\s*(?:of|des|der)\b")       # 'X segment of the Y lobe' / 'Segment 6 des Unterlappens'
_COMPAT = {"UL": {"apical", "posterior", "anterior", "apicoposterior"}, "ML": {"lateral", "medial"},
           "LL": {"superior", "apical", "medial", "anterior", "lateral", "posterior", "medial_basal", "anterior_basal",
                  "anteromedial_basal", "lateral_basal", "posterior_basal"},
           "LING": {"sup_lingular", "inf_lingular", "superior", "inferior"}}
_COMPAT_NUM = {"UL": {1, 2, 3}, "ML": {4, 5}, "LL": {6, 7, 8, 9, 10}, "LING": {4, 5}}
_DEFAULT_LOBE = {"apical": "UL", "posterior": "UL", "anterior": "UL", "apicoposterior": "UL", "lateral": "ML",
                 "medial": "ML", "superior": "LL", "medial_basal": "LL", "anterior_basal": "LL",
                 "anteromedial_basal": "LL", "lateral_basal": "LL", "posterior_basal": "LL",
                 "sup_lingular": "LING", "inf_lingular": "LING"}
_LOBE_CODE = {("R", "UL"): "RUL", ("R", "ML"): "RML", ("R", "LL"): "RLL", ("L", "UL"): "LUL", ("L", "LL"): "LLL",
              ("L", "LING"): "LUL"}


def _canon_seg(name: str) -> str | None:
    for rx, n in _SEG_CANON:
        if rx.match(name):
            return n
    return None


def seg_code(side: str, lobe: str | None, name: str) -> str | None:
    """Named segment -> code, given the side and (explicit or default) lobe."""
    if name in ("sup_lingular", "inf_lingular") or lobe == "LING":
        if side != "L":
            return None
        return {"sup_lingular": "L4", "superior": "L4", "inf_lingular": "L5", "inferior": "L5"}.get(name)
    lobe = lobe or _DEFAULT_LOBE.get(name)
    if lobe == "UL":
        n = {"apical": 1, "posterior": 2, "anterior": 3, "apicoposterior": 12}.get(name)
        if n is None:
            return None
        if side == "R":
            return None if n == 12 else f"R{n}"
        return "L3" if n == 3 else "L1+2"
    if lobe == "ML":
        return {"lateral": "R4", "medial": "R5"}.get(name) if side == "R" else None
    if lobe == "LL":
        n = {"superior": 6, "apical": 6, "medial_basal": 7, "medial": 7, "anterior_basal": 8, "anterior": 8,
             "anteromedial_basal": 78, "lateral_basal": 9, "lateral": 9, "posterior_basal": 10, "posterior": 10}.get(name)
        if n is None:
            return None
        if side == "R":
            return None if n == 78 else f"R{n}"
        return "L7+8" if n in (7, 8, 78) else f"L{n}"
    return None


def num_seg_code(side: str, n: int) -> str:
    if side == "R":
        return f"R{n}"
    return {1: "L1+2", 2: "L1+2", 7: "L7+8", 8: "L7+8"}.get(n, f"L{n}")


def seg_lobe(code: str) -> str:
    side, rest = code[0], code[1:]
    n = int(rest.split("+")[0])
    if side == "R":
        return "RUL" if n <= 3 else ("RML" if n <= 5 else "RLL")
    return "LUL" if n <= 5 else "LLL"


# ---------------------------------------------------------------- text -> clauses
_ABBR = re.compile(r"\b(?:ca|bzw|ggf|inkl|max|min|sog|vs|evtl|approx|dd|z\.\s?b|a\.\s?e|v\.\s?a|z\.\s?n|d\.\s?h|u\.\s?a|"
                   r"i\.\s?v|e\.\s?g|i\.\s?e)\.", re.I)
_ABBR_SIDE = re.compile(r"\b(re|li|bds)\.(?=\s*[a-zäöü0-9(,])")
_SENT = re.compile(r"(?<=[.!?;])\s+|\n+|(?<=[a-zäöü)][.!?;])(?=[A-ZÄÖÜ])")
_CLAUSE = re.compile(r"\s*,?\s*\b(?:but|however|whereas|although|except|aber|jedoch|allerdings|wohingegen|hingegen)\b\s*|"
                     r",\s*(?=(?:no|not|without|kein\w*|ohne|nicht)\b)|\s+(?:and|und)\s+(?=(?:no|kein\w*)\b)",
                     re.I)
_TOK = re.compile(r"\w+|[^\w\s]")


def _clauses(text: str):
    t = _ABBR.sub(lambda m: m.group(0).replace(".", "") + " ", text or "")
    t = _ABBR_SIDE.sub(lambda m: m.group(1), t)
    for sent in _SENT.split(t):
        for cl in _CLAUSE.split(sent):
            if cl and cl.strip():
                yield sent, cl


# ---------------------------------------------------------------- data classes
@dataclass
class Unit:
    pos: int                    # token index
    lobe: str | None = None     # UL ML LL LING
    seg: str | None = None      # canonical segment name
    segnum: tuple = ()          # numeric segments
    side: str | None = None     # R L B (fixed or resolved)
    fixed: bool = False
    fwd: bool = False           # segment phrase continues 'of the ...' -> bind to a following lobe
    bound: "Unit | None" = None  # explicit lobe unit this segment belongs to


@dataclass
class Extraction:
    tuples: set = field(default_factory=set)
    present: set = field(default_factory=set)


def _find_mentions(cl: str):
    raw = []
    for pri, (cls, rx) in enumerate(_FINDINGS):
        for m in rx.finditer(cl):
            if cls == "PLEFF" and (_NOT_PLEFF.search(m.group(0)) or _NOT_PLEFF.search(cl[max(0, m.start() - 25):m.start()])):
                continue
            raw.append((m.start(), m.end(), pri, cls))
    raw.sort(key=lambda x: (x[0], x[2]))
    out = []
    for s, e, pri, cls in raw:   # drop overlaps, keeping the higher-priority (earlier-listed) class
        clash = [o for o in out if s < o[1] and o[0] < e]
        if clash:
            if all(pri < o[2] for o in clash):
                out = [o for o in out if o not in clash]
            else:
                continue
        out.append((s, e, pri, cls))
    return sorted(out)


def _neg_spans(cl: str):
    pseudo = [(m.start(), m.end()) for m in _PSEUDO.finditer(cl)]
    inp = lambda s: any(a <= s < b for a, b in pseudo)  # noqa: E731
    spans = []
    for m in _PRE_NEG.finditer(cl):
        if inp(m.start()):
            continue
        stop = _NEG_STOP.search(cl, m.end())
        spans.append((m.start(), stop.end() if stop else len(cl)))
    for m in _POST_NEG.finditer(cl):
        if not inp(m.start()):
            spans.append((0, m.end()))
    return spans


def _loc_tokens(cl: str, orig: str):
    """-> list of (start, end, kind, payload, direction); kind in SIDE LOBE SEG ZONE COMP."""
    toks = []
    for m in _SIDE_EN.finditer(cl):
        # 'of the right lung' / 'on the right' point back; a side directly before a lobe word modifies it
        before = cl[max(0, m.start() - 9):m.start()]
        if _EN_MODIFIES.match(cl, m.end()):
            d = "F"
        elif re.search(r"\b(?:of|on)\s+(?:the\s+)?$", before) or m.group(1) == "bilaterally":
            d = "B"
        else:
            d = "F"
        toks.append((m.start(), m.end(), "SIDE", _SIDE_VAL[m.group(1)], d))
    for m in _SIDE_DE_FWD.finditer(cl):
        w = m.group(1)
        toks.append((m.start(), m.end(), "SIDE", "R" if w.startswith("recht") else "L" if w.startswith("link") else "B", "F"))
    for m in _SIDE_DE_BWD.finditer(cl):
        w = m.group(1)
        toks.append((m.start(), m.end(), "SIDE", "R" if w.startswith("re") else "L" if w.startswith("li") else "B", "B"))
    for m in _LOBE_EN.finditer(cl):
        vals = [{"upper": "UL", "superior": "UL", "middle": "ML", "lower": "LL", "inferior": "LL"}[v]
                for v in re.findall(r"upper|middle|lower|superior|inferior", m.group(1))]
        toks.append((m.start(), m.end(), "LOBE", vals, None))
    for m in _LOBE_DE.finditer(cl):
        vals = [{"ober": "UL", "mittel": "ML", "unter": "LL"}[v] for v in re.findall(r"ober|mittel|unter", m.group(1))]
        toks.append((m.start(), m.end(), "LOBE", vals, None))
    for rx in (_LOBE_DE_SPLIT, _LOBE_DE_LOB):
        for m in rx.finditer(cl):
            vals = [{"ober": "UL", "mittler": "ML", "mittel": "ML", "unter": "LL"}[v]
                    for v in re.findall(r"ober|mittler|mittel|unter", m.group(1))]
            toks.append((m.start(), m.end(), "LOBE", vals, None))
    for m in _LOBE_ABBR.finditer(orig):
        a = m.group(1)
        if len(a) == 3:
            toks.append((m.start(), m.end(), "COMP", (a[0], {"U": "UL", "M": "ML", "L": "LL"}[a[1]]), "X"))
        else:
            toks.append((m.start(), m.end(), "LOBE", [{"O": "UL", "M": "ML", "U": "LL"}[a[0]]], None))
    for m in _LING.finditer(cl):
        toks.append((m.start(), m.end(), "COMP", ("L", "LING"), "X"))
    for m in _ALL_LOBES.finditer(cl):
        toks.append((m.start(), m.end(), "COMP", ("B", "ALL"), "X"))
    for m in _ZONE.finditer(cl):
        side_w, zone_w, bi_w, apex_w, base_w, ul_w = m.groups()
        if side_w:
            toks.append((m.start(), m.end(), "COMP", ("R" if side_w == "rechts" else "L",
                                                      "LL" if zone_w == "basal" else "UL"), None))
        elif bi_w:
            toks.append((m.start(), m.end(), "COMP", ("B", "LL" if bi_w.startswith("bas") else "UL"), None))
        else:
            z = "UL" if apex_w or ul_w == "upper" else "LL"
            toks.append((m.start(), m.end(), "ZONE", z, None))
    fw = lambda m: "F" if _SEG_FWD.match(cl, m.end()) else None  # noqa: E731
    for m in _SEG_EN.finditer(cl):
        names = [n for n in (_canon_seg(x) for x in re.findall(_SEGN_EN, m.group(1))) if n]
        toks.append((m.start(), m.end(), "SEG", names, fw(m)))
    for rx in (_SEG_DE, _SEG_WORD):
        for m in rx.finditer(cl):
            n = _canon_seg(m.group(1))
            if n:
                toks.append((m.start(), m.end(), "SEG", [n], fw(m)))
    for m in _SEG_LING_SUB.finditer(cl):
        toks.append((m.start(), m.end(), "SEG", ["sup_lingular" if m.group(1) == "superior" else "inf_lingular"], None))
    for m in _SEG_NUM.finditer(orig):
        a, b = int(m.group(1)), int(m.group(2)) if m.group(2) else None
        toks.append((m.start(), m.end(), "SEG", [("num", a)] + ([("num", b)] if b else []), fw(m)))
    for m in _SEG_NUM2.finditer(cl):
        toks.append((m.start(), m.end(), "SEG", [("num", int(m.group(1)))], fw(m)))
    # overlap removal: SEG > COMP > LOBE > ZONE > SIDE
    rank = {"SEG": 0, "COMP": 1, "LOBE": 2, "ZONE": 3, "SIDE": 4}
    toks.sort(key=lambda t: (rank[t[2]], t[0]))
    kept = []
    for t in toks:
        if any(t[0] < k[1] and k[0] < t[1] for k in kept):
            # a SEG inside a LOBE compound (e.g. 'unterlappensegment') keeps both
            if not any(t[0] < k[1] and k[0] < t[1] and not ({t[2], k[2]} == {"SEG", "LOBE"}) for k in kept):
                kept.append(t)
            continue
        kept.append(t)
    return sorted(kept)


def extract(text: str, debug: bool = False) -> Extraction:
    ex = Extraction()
    for sent, orig in _clauses(text):
        cl = orig.lower()
        if _ORGAN.search(cl) and not _LUNG_CTX.search(cl):
            continue
        ment = _find_mentions(cl)
        if not ment:
            continue
        tstarts = [m.start() for m in _TOK.finditer(cl)]
        ti = lambda c: max(0, bisect_right(tstarts, c) - 1)  # noqa: E731
        negs = _neg_spans(cl)
        mentions = [(ti(s), ti(max(s, e - 1)), cls, any(a <= s < b for a, b in negs)) for s, e, _, cls in ment]
        # generic OTHER next to a specific term ('ground glass density', 'noduläre Verdichtung') is absorbed
        mentions = [m for m in mentions if m[2] != "OTHER" or not any(
            o[2] != "OTHER" and -3 <= m[0] - o[1] <= 3 for o in mentions)]
        for _, _, cls, neg in mentions:
            if not neg and cls != "LN":
                ex.present.add(cls)
        toks = _loc_tokens(cl, orig)
        if not toks:
            if debug:
                print(f"  [{cl.strip()[:110]}] mentions={[(c, n) for _, _, c, n in mentions]} (no location)")
            continue
        # ---- units
        units, sides = [], []
        explicit = [ti(s) for s, e, kind, val, d in toks if kind == "LOBE" or (kind == "COMP" and d == "X")]
        for s, e, kind, val, d in toks:
            p = ti(s)
            if kind == "ZONE" and any(-2 <= q - p <= 3 for q in explicit):
                continue    # 'im linken basalen Oberlappen', 'lower lobe basal': the explicit lobe wins
            if kind == "SIDE":
                sides.append([p, val, d, False])
            elif kind == "LOBE":
                units += [Unit(p, lobe=v) for v in val]
            elif kind == "ZONE":
                units.append(Unit(p, lobe=val))
            elif kind == "COMP":
                units.append(Unit(p, lobe=val[1], side=val[0], fixed=True))
            elif kind == "SEG":
                for v in val:
                    if isinstance(v, tuple):
                        units.append(Unit(p, segnum=(v[1],), fwd=d == "F"))
                    else:
                        units.append(Unit(p, seg=v, fwd=d == "F"))
        # bind each segment to the nearest anatomically compatible explicit lobe within 6 tokens
        lobes = [u for u in units if u.lobe and not u.seg and not u.segnum]
        for u in units:
            if not (u.seg or u.segnum) or u.lobe is not None:
                continue
            cand = [L for L in lobes if abs(L.pos - u.pos) <= 6 and (
                u.segnum[0] in _COMPAT_NUM.get(L.lobe, ()) if u.segnum else u.seg in _COMPAT.get(L.lobe, ()))]
            if u.fwd and any(L.pos > u.pos for L in cand):
                cand = [L for L in cand if L.pos > u.pos]
            if cand:
                u.bound = min(cand, key=lambda L: abs(L.pos - u.pos))
                u.lobe = u.bound.lobe
        # resolve sides (lobes first; a bound segment shares its lobe's side)
        for u in sorted(units, key=lambda x: x.bound is not None):
            if u.fixed:
                continue
            if u.bound is not None and u.bound.side:
                u.side = u.bound.side
                continue
            fwd = [sd for sd in sides if sd[2] == "F" and sd[0] <= u.pos]
            bwd = [sd for sd in sides if sd[2] == "B" and sd[0] >= u.pos]
            cand = []
            if fwd:
                f = max(fwd, key=lambda sd: sd[0]); cand.append((u.pos - f[0], 1, f))
            if bwd:
                b = min(bwd, key=lambda sd: sd[0]); cand.append((b[0] - u.pos, 0, b))
            if not cand and sides:
                cand = [(abs(sd[0] - u.pos), 0, sd) for sd in sides]
            if cand:
                _, _, sd = min(cand, key=lambda c: (c[0], c[1]))
                u.side = sd[1]; sd[3] = True
            elif u.lobe == "ML":
                u.side = "R"
        units += [Unit(sd[0], side=sd[1], fixed=True) for sd in sides if not sd[3]]
        # attach units to the nearest finding group (mentions with no location token between them)
        loc_pos = sorted({u.pos for u in units} | {sd[0] for sd in sides})
        groups, cur = [], [mentions[0]]
        for m in mentions[1:]:
            if any(cur[-1][1] < p < m[0] for p in loc_pos):
                groups.append(cur); cur = [m]
            else:
                cur.append(m)
        groups.append(cur)
        span = [(g[0][0], g[-1][1]) for g in groups]
        for u in units:
            def dist(i):
                a, b = span[i]
                return (0 if a <= u.pos <= b else min(abs(u.pos - a), abs(u.pos - b)), 0 if b <= u.pos else 1)
            g = groups[min(range(len(groups)), key=dist)]
            for _, _, cls, neg in g:
                if neg or cls not in SCORED:
                    continue
                for s in ({"R": ("R",), "L": ("L",), "B": ("R", "L")}.get(u.side or "", ())):
                    ex.tuples.add((cls, "side", s))
                    if cls in PLEURAL:
                        continue
                    if u.lobe == "ALL":
                        for lc in (("RUL", "RML", "RLL") if s == "R" else ("LUL", "LLL")):
                            ex.tuples.add((cls, "lobe", lc))
                        continue
                    lobe = _LOBE_CODE.get((s, u.lobe)) if u.lobe else None
                    seg = None
                    if u.seg:
                        seg = seg_code(s, u.lobe, u.seg)
                    elif u.segnum:
                        seg = num_seg_code(s, u.segnum[0])
                    if seg:
                        lobe = seg_lobe(seg)
                    if lobe:
                        ex.tuples.add((cls, "lobe", lobe))
                    if seg:
                        ex.tuples.add((cls, "seg", seg))
        if debug:
            print(f"  [{cl.strip()[:110]}]\n      mentions={[(c, 'NEG' if n else '+') for _, _, c, n in mentions]} "
                  f"units={[(u.side, u.lobe, u.seg or u.segnum or '') for u in units]}")
    return ex


if __name__ == "__main__":
    e = extract(" ".join(sys.argv[1:]), debug=True)
    print("present:", sorted(e.present))
    for t in sorted(e.tuples, key=lambda x: (x[1], x[0], x[2])):
        print("  ", t)
