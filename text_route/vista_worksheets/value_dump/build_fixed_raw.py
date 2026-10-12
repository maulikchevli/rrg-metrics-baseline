#!/usr/bin/env python3
"""FIXED raw template on CPU: reimplements render_template.render() on the real
records, but recomputes diffuse-section reportability with the tuned per-class
thresholds (no hard-kill, no 0.85 ladder) and fixes the two RadBERT-invisible
strings. Geometry items (measurements) untouched. Two variants:
  MIN  = faithful FIX.md patch (template structure preserved).
  FULL = also emit RadBERT-name phrasing for every classifier-positive section
         (incl. lymphadenopathy the template drops) -> classification-complete."""
import sys, os, json, glob, time
sys.path.insert(0, "/workspace/code/evaluation/metrics")
import numpy as np
from radbert_f1 import load_radbert_classifier, predict_labels, CT_RATE_LABELS
from sklearn.metrics import f1_score

RG = "/workspace/code"
RECS = f"{RG}/text_route/report_writer/records_vista_val"
CKPT = "/workspace/checkpoints/RadBertClassifier.pth"
OUT = "/workspace/code/text_route/vista_worksheets/value_dump"

THR = {"Medical material":0.76,"Arterial wall calcification":0.57,"Cardiomegaly":0.74,
 "Pericardial effusion":0.78,"Coronary artery wall calcification":0.57,"Hiatal hernia":0.59,
 "Lymphadenopathy":0.53,"Emphysema":0.54,"Atelectasis":0.57,"Lung nodule":0.37,"Lung opacity":0.50,
 "Pulmonary fibrotic sequela":0.46,"Pleural effusion":0.72,"Mosaic attenuation pattern":0.72,
 "Peribronchial thickening":0.66,"Consolidation":0.66,"Bronchiectasis":0.69,
 "Interlobular septal thickening":0.66}

NEG = {"aorta":"The thoracic aorta is normal in caliber.","pulmonary_artery":"The pulmonary artery is normal in caliber.",
 "heart":"The heart size is normal.","pleural_effusion":"No pleural effusion.","pericardial_effusion":"No pericardial effusion.",
 "lymph_node":"No pathologically enlarged mediastinal lymph nodes.","nodule":"No suspicious pulmonary nodule.",
 "parenchyma":"The lung parenchyma is clear."}

# MIN keeps original clinical strings but fixes the 2 broken ones (cardiomegaly, opacity)
SS_MIN = {"Emphysema":"Emphysematous changes are present.","Atelectasis":"Atelectasis is noted.",
 "Lung opacity":"Ground-glass opacity is present.","Consolidation":"Consolidation is present.",
 "Pulmonary fibrotic sequela":"Fibrotic sequelae are noted.","Bronchiectasis":"Bronchiectasis is present.",
 "Peribronchial thickening":"Peribronchial thickening is noted.","Mosaic attenuation pattern":"Mosaic attenuation is present.",
 "Interlobular septal thickening":"Interlobular septal thickening is noted.","Arterial wall calcification":"Aortic wall calcification is present.",
 "Coronary artery wall calcification":"Coronary artery calcification is present.",
 "Cardiomegaly":"Cardiomegaly is present; the cardiac silhouette is enlarged.","Hiatal hernia":"A hiatal hernia is present.",
 "Medical material":"Medical material is present."}
# FULL uses RadBERT's exact label name for every section
def ss_full(l): return "Ground-glass opacity is present." if l=="Lung opacity" else f"{l} is present."

def _mm(x): return "an indeterminate size" if x is None else f"{float(x):g} mm"
def _lobe(it): return " ".join(p for p in [it.get("laterality") or "", it.get("location") or ""] if p) or "lung"
def _item_sentence(it):
    t,s=it["finding_type"],it.get("size_mm")
    if t=="nodule":
        ex=it.get("peripheral_central") or ""; tail=f", {ex}" if ex else ""
        return f"A pulmonary nodule measuring {_mm(s)} is seen in the {_lobe(it)}{tail}."
    if t=="mass": return f"A pulmonary mass measuring {_mm(s)} is seen in the {_lobe(it)}."
    if t=="lymph_node": return f"An enlarged mediastinal lymph node measuring {_mm(s)} in short axis is present."
    if t=="pleural_effusion":
        vml=it.get("volume_ml"); vol=f" (approximately {float(vml):g} mL)" if vml else ""
        side=(it.get("laterality") or ""); side=f"{side} " if side else ""
        return f"{side.capitalize()}pleural effusion is present, up to {_mm(s)} in thickness{vol}."
    if t=="pericardial_effusion": return f"Pericardial effusion measuring {_mm(s)} in thickness is present."
    if t=="aorta": return f"The thoracic aorta is dilated, measuring {_mm(s)}."
    if t=="pulmonary_artery": return f"The main pulmonary artery is dilated, measuring {_mm(s)}."
    return f"A {t} measuring {_mm(s)} is present."

LUNG=("Emphysema","Atelectasis","Lung opacity","Consolidation","Pulmonary fibrotic sequela",
      "Bronchiectasis","Peribronchial thickening","Mosaic attenuation pattern","Interlobular septal thickening")

def render(rec, full):
    fc=rec["findings_classifier"]; items=rec["items"]
    rep_secs={l for l in CT_RATE_LABELS if fc.get(l,0.0) >= THR[l]}   # tuned thresholds, no hard-kill
    rep_items=[i for i in items if i.get("reportable")]
    have={i["finding_type"] for i in rep_items}
    SS = (lambda l: ss_full(l)) if full else (lambda l: SS_MIN.get(l, f"{l} is present."))
    F,I=[],[]
    lung=[l for l in LUNG if l in rep_secs]
    for it in [i for i in rep_items if i["finding_type"] in ("nodule","mass")]:
        F.append(_item_sentence(it)); I.append(_item_sentence(it))
    for l in lung: F.append(SS(l)); I.append(SS(l))
    if not any(i["finding_type"] in ("nodule","mass") for i in rep_items) and not lung:
        F.append(NEG["parenchyma"])
    if "pleural_effusion" in have:
        for it in [i for i in rep_items if i["finding_type"]=="pleural_effusion"]: F.append(_item_sentence(it)); I.append(_item_sentence(it))
    elif any(i["finding_type"]=="pleural_effusion" for i in items): F.append(NEG["pleural_effusion"])
    for it in [i for i in rep_items if i["finding_type"]=="lymph_node"]: F.append(_item_sentence(it)); I.append(_item_sentence(it))
    if "lymph_node" not in have:
        if full and "Lymphadenopathy" in rep_secs: F.append("Lymphadenopathy is present."); I.append("Lymphadenopathy is present.")
        elif any(i["finding_type"]=="lymph_node" for i in items): F.append(NEG["lymph_node"])
    for it in [i for i in rep_items if i["finding_type"] in ("aorta","pulmonary_artery")]: F.append(_item_sentence(it)); I.append(_item_sentence(it))
    if "aorta" not in have and any(i["finding_type"]=="aorta" for i in items): F.append(NEG["aorta"])
    for l in ("Arterial wall calcification","Coronary artery wall calcification","Cardiomegaly"):
        if l in rep_secs: F.append(SS(l)); I.append(SS(l))
    if "Cardiomegaly" not in rep_secs: F.append(NEG["heart"])
    if "pericardial_effusion" in have:
        for it in [i for i in rep_items if i["finding_type"]=="pericardial_effusion"]: F.append(_item_sentence(it)); I.append(_item_sentence(it))
    elif any(i["finding_type"]=="pericardial_effusion" for i in items): F.append(NEG["pericardial_effusion"])
    for l in ("Hiatal hernia","Medical material"):
        if l in rep_secs: F.append(SS(l)); I.append(SS(l))
    if not I: I.append("No acute cardiopulmonary abnormality.")
    return f"FINDINGS:\n{' '.join(F)}\n\nIMPRESSION:\n" + "\n".join(f"- {s}" for s in I) + "\n"

# GT from npz
z=np.load(f"{RG}/text_route/probes/results/probe_pooled_colipri-crm.npz", allow_pickle=True)
ids=[str(x) for x in z["ids"]]; Y=z["targets"].astype(int)
recs={os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{RECS}/*.json")}
order=[i[:-7] for i in ids]                    # strip .nii.gz
assert all(o in recs for o in order), "missing records"

model,tok=load_radbert_classifier(CKPT,device="cpu")
def score(full,tag,save=None):
    texts=[render(recs[o],full) for o in order]
    if save:
        os.makedirs(f"{OUT}/{save}",exist_ok=True)
        for o,t in zip(order,texts): open(f"{OUT}/{save}/{o}.txt","w").write(t)
    t0=time.time(); pred,_=predict_labels(texts,model,tok,device="cpu",batch_size=32)
    ma=f1_score(Y,pred,average="macro",zero_division=0); mi=f1_score(Y,pred,average="micro",zero_division=0)
    pc=f1_score(Y,pred,average=None,zero_division=0)
    print(f"{tag:34s} macro {ma:.3f}  micro {mi:.3f}  ({time.time()-t0:.0f}s)")
    return ma,mi,{CT_RATE_LABELS[j]:float(pc[j]) for j in range(18)}

print("Reference: raw 0.335 | prompt 0.385 | imaging 0.443 | value-dump 0.549 | probe 0.531\n")
ma_min,mi_min,pc_min=score(False,"FIXED raw MIN (patch faithful)","reports_fixed_raw_min")
ma_full,mi_full,pc_full=score(True,"FIXED raw FULL (+label phrasing)","reports_fixed_raw_full")
json.dump({"min":{"macro":ma_min,"micro":mi_min,"per_class":pc_min},
           "full":{"macro":ma_full,"micro":mi_full,"per_class":pc_full}},
          open(f"{OUT}/fixed_raw_metrics.json","w"),indent=2)

# per-class vs ORIGINAL raw
orig=json.load(open(f"{RG}/runs/results/metrics/symbolic_vista_raw_metrics.json"))
orig={k[11:]:v for k,v in orig.items() if k.startswith("radbert_f1_") and "vs_gt" not in k}
print(f"\n{'label':32s} {'origRaw':>7s} {'MINfix':>7s} {'FULLfix':>7s}")
for l in CT_RATE_LABELS:
    print(f"{l:32s} {orig.get(l,0):7.3f} {pc_min[l]:7.3f} {pc_full[l]:7.3f}")
