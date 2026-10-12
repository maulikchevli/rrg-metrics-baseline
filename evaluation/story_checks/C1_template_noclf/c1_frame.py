"""C1 frame: template with vs. without the classifier-probe block (CT-RATE)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402

R = json.loads((HERE / "c1_template_noclf.json").read_text())
A2 = json.loads((C.OUT / "A2_label_floors/a2_label_floors.json").read_text())["ctrate"]["control"]
LOC = json.loads((C.SCORES / "loc/bootstrap/loc_ci.json").read_text())["ctrate"]["chance"]
B1c = json.loads((C.OUT / "B1_linked_sizes/b1_linked_sizes.json").read_text())["ctrate"]["control"]["lesion"]


def nc(v, scale=1, nd=1, ns=1):
    """score, and below it the chance-corrected NET (%); in parentheses when its 95% CI includes 0"""
    n = v["net_norm"] * ns
    lo, hi = v["net_norm_ci"][0] * ns, v["net_norm_ci"][1] * ns
    s = f"{n:+.1f}\\%"
    return rf"\makecell{{{v['score'] * scale:.{nd}f}\\\tiny NET {s if not lo <= 0 <= hi else '(' + s + ')'}}}"


rows = []
for name, disp in (("template", "template (worksheet incl.\\ classifier block)"),
                   ("template_noclf", "template without the classifier block")):
    s = R["systems"][name]
    L, lo, sz = s["labels"], s["location"], s["sizes"]["lesion"]
    rows.append(" & ".join([disp, nc(L["macro_f1"], 100, ns=100), nc(L["crg"], 1, 3, ns=100), nc(lo["side"]), nc(lo["lobe"]), nc(lo["seg"]),
                            f"{lo['lobe_det']['score']:.1f}", f"{sz['P2']['score']:.1f}", f"{sz['R2']['score']:.1f}",
                            nc(sz["F2"])]) + r" \\")
d = R["paired_template_minus_noclf"]
cc = lambda k, nd=1: C.cell(d[k]["diff"], *d[k]["ci"], nd=nd)  # noqa: E731
rows.append(" & ".join([r"difference (paired bootstrap)", cc("labels macro_f1"), cc("labels crg", 3), cc("location side"),
                        cc("location lobe"), cc("location seg"), cc("location lobe_det"), "0", "0", "0"]) + r" \\")
rows.append(("control", "Control"))
rows.append(" & ".join([r"\quad{\itshape control row: another study's reference}", f"{100 * A2['macro_f1']['score']:.1f}",
                        f"{A2['crg']['score']:.3f}", f"{LOC['aware_side_F']['point']:.1f}", f"{LOC['aware_lobe_F']['point']:.1f}",
                        f"{LOC['aware_seg_F']['point']:.1f}", f"{LOC['det_lobe_F']['point']:.1f}", f"{B1c['P2']['score']:.1f}",
                        f"{B1c['R2']['score']:.1f}", f"{B1c['F2']['score']:.1f}"]) + r" \\")
note = (r"Both rendered by the lead-table template renderer (build\_fixed\_raw, verbatim) from the same worksheets "
        r"(runs/symbolic\_ofix/ctrate/records\_val); the unchanged render reproduces the lead-table template for 1,564/1,564 "
        r"studies. Without the classifier block $=$ findings\_classifier emptied: no probe-driven sentence; mask-geometry items "
        r"(nodules, effusions, aorta) unchanged. RadBERT-18 labels from our CPU run on both texts. NET $=$ score $-$ per-system "
        r"null ($K{=}100$ derangements), in parentheses when its 95\% CI includes 0. Sizes: pooled lesion classes at 2\,mm (B1).")
tex = C.frame(r"C1 --- what segmentation vs.\ the classifier probes contribute to the template (CT-RATE)",
              ["template", "mac-F1", "CRG", "side F1", "lobe F1", "seg F1", r"lobe$|$det", "size P@2", "size R@2", "size F1@2"],
              rows, note, height="5.0cm")
C.write_frame("C1_template_noclf", tex)
print("frame written")
