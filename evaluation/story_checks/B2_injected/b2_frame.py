"""B2 frame: mean change per edit type and metric vs the reference scored against itself."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402

R = json.loads((HERE / "b2_injected.json").read_text())
COLS = [("label micro-F1", "label F1", 1), ("CRG", "CRG", 3), ("BLEU-4", "BLEU-4", 1), ("ROUGE-L", "ROUGE-L", 1), ("F1-RadGraph (partial)", "RG-F1", 1),
        ("side F1", "side F1", 1), ("lobe F1", "lobe F1", 1), ("segment F1", "seg F1", 1), ("size R@2", "size R@2", 1),
        ("size P@2", "size P@2", 1), ("size F1@2", "size F1@2", 1)]
rows = []
for e, v in R["edits"].items():
    d = v.get("delta", {})
    cells = [C.cell(d[k]["mean"], *d[k]["ci"], nd=nd) if k in d and d[k]["mean"] == d[k]["mean"] else "-" for k, _, nd in COLS]
    rows.append(" & ".join([e.replace("_", r"\_") + rf" \tiny($n{{=}}{v['applied']}$)", *cells]) + r" \\")
note = (r"300 CT-RATE reference reports with a located finding and a linked size (seed 20261007); each copy carries one "
        r"rule-based edit on a span the extractors found, verified by re-extraction (else skipped; $n$ = copies made). "
        r"Change $=$ metric(edited copy vs.\ unedited reference) $-$ metric(reference vs.\ itself) [95\% CI, report "
        r"bootstrap $B{=}1000$]. Labels: RadBERT-18 on both texts; CRG in its 0--1 units. BLEU-4 with log(1)$=$0 handled "
        r"(the repo bleu\_4 scores a perfect $n$-gram precision as 0; A0). Sizes: all linked classes, B1 matching at 2\,mm.")
tex = C.frame(r"B2 --- injected errors: which metrics react to a known location or size error (CT-RATE)",
              ["edit", *[c for _, c, _ in COLS]], rows, note, height="6.4cm")
C.write_frame("B2_injected", tex)
print("frame written")
