#!/usr/bin/env python3
"""CT ontology for the RadStrucVQA→CT adaptation (QBA-CT).

Two controlled string vocabularies drive the metric's valid tag axes (entity / region / category /
entity_region). The SAME normalizers are applied to BOTH the RadGenome-native gold AND the extracted
prediction, which is the load-bearing fairness fix (a shared label space — otherwise region/entity
precision silently collapses to zero and the metric degenerates to text-only).

- ENTITY: a deterministic keyword lexicon maps a free-text abnormality phrase -> one of the 18 CT-RATE
  abnormality labels (the same closed spine as CT-FineBench / our 18-label eval). Unmatched phrases keep
  a normalized surface form (lossless; still matchable when both sides say the same thing). No model.
- REGION: the RadGenome anatomy PATH (e.g. 'lung/lung/lung upper lobe/left lung upper lobe') is
  canonicalized to (leaf, parents, laterality). Region tags are RadGenome's own leaves on both sides.

Everything here is deterministic + CPU-only, so it is built and validated in Claude's sandbox; only the
NLI scoring pass needs a GPU. Category assignment is coarse (the metric's Category enum has 5 values).
"""
import re

# ---- the 18 CT-RATE abnormality labels (the closed entity spine) ----------------
CT18 = ["Medical material", "Arterial wall calcification", "Cardiomegaly", "Pericardial effusion",
        "Coronary artery wall calcification", "Hiatal hernia", "Lymphadenopathy", "Emphysema",
        "Atelectasis", "Lung nodule", "Lung opacity", "Pulmonary fibrotic sequela",
        "Mosaic attenuation", "Peribronchial thickening", "Consolidation", "Bronchiectasis",
        "Interlobular septal thickening", "Pleural effusion"]

# metric Category enum (report_observations.Category): DEVICE / ANATOMICAL_FINDING / DISEASE / ...
CATEGORY = {
    "Medical material": "DEVICE",
    "Arterial wall calcification": "DISEASE", "Coronary artery wall calcification": "DISEASE",
    "Cardiomegaly": "ANATOMICAL_FINDING", "Pericardial effusion": "ANATOMICAL_FINDING",
    "Pleural effusion": "ANATOMICAL_FINDING", "Hiatal hernia": "ANATOMICAL_FINDING",
    "Lymphadenopathy": "ANATOMICAL_FINDING", "Emphysema": "DISEASE", "Atelectasis": "DISEASE",
    "Lung nodule": "ANATOMICAL_FINDING", "Lung opacity": "ANATOMICAL_FINDING",
    "Pulmonary fibrotic sequela": "DISEASE", "Mosaic attenuation": "ANATOMICAL_FINDING",
    "Peribronchial thickening": "DISEASE", "Consolidation": "DISEASE", "Bronchiectasis": "DISEASE",
    "Interlobular septal thickening": "ANATOMICAL_FINDING",
}

# ordered (regex -> label): SPECIFIC patterns first (coronary before arterial, ggo->opacity, ...).
_ENTITY_RULES = [
    (r"coronary.*(calcif|athero|plaque)", "Coronary artery wall calcification"),
    (r"(aort|arter|athero|atheromatous|calcific plaque|calcified atherosclerot|calcific atheroma|"
     r"vascular calcif|wall calcif)", "Arterial wall calcification"),
    (r"(stent|catheter|pacemaker|prosthes|suture|port[- ]?a?[- ]?cath|valve replacement|"
     r"\bport\b|nasogastric|\btube\b|surgical (clip|material)|device|foreign material|"
     r"metallic (material|densit)|implant)", "Medical material"),
    (r"cardiomegal|cardiac enlarge|enlarged heart|cardiothoracic", "Cardiomegaly"),
    (r"pericard.*(effusion|fluid)", "Pericardial effusion"),
    (r"pleural.*(effusion|fluid)|\beffusion\b.*pleur", "Pleural effusion"),
    (r"hiatal hernia|hernia", "Hiatal hernia"),
    (r"lymph[ ]?node|lymphadenopath|lymphadenomegal|pathological.*node", "Lymphadenopathy"),
    (r"emphysemat|emphysema|air trapping|bull(a|ae)", "Emphysema"),
    (r"bronchiectasi|bronchiectatic", "Bronchiectasis"),
    (r"peribronchial", "Peribronchial thickening"),
    (r"mosaic", "Mosaic attenuation"),
    (r"interlobular|septal thicken", "Interlobular septal thickening"),
    (r"consolidat", "Consolidation"),
    (r"atelectas|atelectatic|fibroatelecta", "Atelectasis"),
    (r"nodul", "Lung nodule"),
    (r"(fibrotic|fibrosis|sequela|pleuroparenchymal|scar|reticular|honeycomb|traction bronch)",
     "Pulmonary fibrotic sequela"),
    (r"(ground[- ]?glass|\bggo\b|opacit|density increase|air bronchogram|infiltrat|"
     r"crazy[- ]?paving|tree[- ]?in[- ]?bud|patchy densit)", "Lung opacity"),
]
_ENTITY_RE = [(re.compile(p, re.I), lbl) for p, lbl in _ENTITY_RULES]


def map_entity(phrase):
    """free-text abnormality -> (canonical_entity, category). Unmatched -> (normalized_phrase, 'OTHER')."""
    p = (phrase or "").strip().lower()
    if not p or p in ("no findings", "none", "no abnormality", "normal"):
        return None, None
    for rx, lbl in _ENTITY_RE:
        if rx.search(p):
            return lbl, CATEGORY[lbl]
    return re.sub(r"\s+", " ", p)[:60], "OTHER"   # lossless fallback (shared surface form)


def split_abnormality(cell):
    """RadGenome Abnormality cell is a comma-list of phrases; yield non-empty phrases."""
    for part in re.split(r",(?![^()]*\))", str(cell or "")):
        part = part.strip()
        if part:
            yield part


# ---- regions -------------------------------------------------------------------
_LEFT = re.compile(r"\bleft\b", re.I)
_RIGHT = re.compile(r"\bright\b", re.I)
_BIL = re.compile(r"\b(bilateral|both|biatrial)\b", re.I)


def laterality_of(text):
    t = (text or "").lower()
    if _BIL.search(t) or (_LEFT.search(t) and _RIGHT.search(t)):
        return "bilateral"
    if _LEFT.search(t):
        return "left"
    if _RIGHT.search(t):
        return "right"
    return "unknown"


def canon_region(anatomy_path):
    """RadGenome path 'lung/lung/lung upper lobe/left lung upper lobe' ->
       (leaf, parents_deduped, laterality). Empty path -> (None, [], 'unknown')."""
    segs = [s.strip() for s in str(anatomy_path or "").split("/") if s.strip()]
    if not segs:
        return None, [], "unknown"
    leaf = segs[-1]
    parents = []
    for s in segs[:-1]:
        if s != leaf and s not in parents:
            parents.append(s)
    return leaf, parents, laterality_of(leaf)


# curated RadGenome region leaves offered to the pred tagger as the CLOSED region vocab (both sides
# then live in the same region space). lobe-level first so a report phrase snaps to the finest region.
REGION_VOCAB = [
    "left lung upper lobe", "left lung lower lobe", "right lung upper lobe", "right lung middle lobe",
    "right lung lower lobe", "lung upper lobe", "lung middle lobe", "lung lower lobe",
    "left lung", "right lung", "lung", "pleura", "mediastinum", "mediastinal tissue", "heart",
    "heart tissue", "aorta", "trachea", "bronchie", "trachea and bronchie", "esophagus",
    "thyroid", "breast", "vertebrae", "thoracic vertebrae", "bone", "liver", "adrenal gland",
    "kidney", "abdomen",
]
# report-phrasing synonyms -> canonical leaf (checked before the leaf-name substring pass)
_REGION_SYN = [
    (r"upper lobe.*right|right.*upper lobe", "right lung upper lobe"),
    (r"middle lobe.*right|right.*middle lobe|middle lobe", "right lung middle lobe"),
    (r"lower lobe.*right|right.*lower lobe", "right lung lower lobe"),
    (r"upper lobe.*left|left.*upper lobe", "left lung upper lobe"),
    (r"lower lobe.*left|left.*lower lobe", "left lung lower lobe"),
    (r"upper lobes.*both|both.*upper lobes|bilateral upper", "lung upper lobe"),
    (r"lower lobes.*both|both.*lower lobes|bilateral lower", "lung lower lobe"),
    (r"pericard", "heart tissue"), (r"coronary|cardiac|ventric|atri", "heart"),
    (r"thoracic aorta|ascending aorta|aortic arch|descending aorta|\baorta\b", "aorta"),
    (r"main bronch|bronchial|bronchus", "bronchie"),
    (r"paratracheal|prevascular|subcarinal|mediastinal|hilar|hilum", "mediastinum"),
    (r"pleural|pleura", "pleura"), (r"esophag", "esophagus"),
    (r"both lungs|bilateral|parenchyma", "lung"),
]
_REGION_SYN_RE = [(re.compile(p, re.I), leaf) for p, leaf in _REGION_SYN]
_LEAF_RE = [(re.compile(r"\b" + re.escape(leaf) + r"\b", re.I), leaf)
            for leaf in sorted(REGION_VOCAB, key=len, reverse=True)]


def snap_region(phrase):
    """map a free region phrase (from the pred tagger or a report sentence) -> a canonical RadGenome
       leaf, or None. Longest leaf names + report synonyms are tried first."""
    p = (phrase or "").strip()
    if not p:
        return None
    for rx, leaf in _LEAF_RE:          # exact leaf-name mention wins
        if rx.search(p):
            return leaf
    for rx, leaf in _REGION_SYN_RE:    # then report-phrasing synonyms
        if rx.search(p):
            return leaf
    return None


if __name__ == "__main__":   # quick self-check on the real RadGenome vocab
    import csv, os, collections
    D = os.path.join(os.path.dirname(__file__), "data")
    ent = collections.Counter()
    n = mapped = 0
    with open(os.path.join(D, "validation_vqa_abnormality.csv"), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for ph in split_abnormality(r["Abnormality"]):
                e, c = map_entity(ph)
                n += 1
                if e in CT18:
                    mapped += 1
                    ent[e] += 1
    print(f"abnormality phrases: {n} | mapped to one of 18: {mapped} ({100*mapped/n:.0f}%)")
    print("per-label counts:", dict(ent.most_common()))
    print("sample region canon:", canon_region("lung/lung/lung upper lobe/left lung upper lobe"))
    print("sample region canon:", canon_region("mediastinum/aorta"))
