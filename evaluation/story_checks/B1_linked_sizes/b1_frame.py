"""B1 frames (one per cohort): pooled-lesion linked sizes with floors, next to the existing size-only recall."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402

D = json.loads((HERE / "b1_linked_sizes.json").read_text())
GROUPS = {"baseline": "Baselines", "image": "Imaging-token arms (this work)", "symbolic": "Symbolic arms (this work)",
          "img_scale": "Training-size series: image arm", "sym_scale": "Training-size series: symbolic LoRA"}
f1 = lambda v, k, nd=1: f"{v[k]['score']:.{nd}f}" if k in v else "-"  # noqa: E731
for i, ds in enumerate(("ctrate", "inhouse")):
    rows, cur = [], None

    def line(disp, r, so=None):
        L, N = r["lesion"], r["NOD"]
        net = C.cell(L["F2"]["net_norm"], *L["F2"]["net_norm_ci"]) if "net_norm" in L.get("F2", {}) else "-"
        return " & ".join([disp, f1(L, "P2"), f1(L, "R2"), C.cell(L["F2"]["score"], *L["F2"]["ci"]),
                           f"{L['F2']['null']:.1f}" if "null" in L["F2"] else "-", net, f1(L, "s_F2"), f1(L, "F20"),
                           f1(L, "MAE", 2), f1(N, "bin"), f"{L['R2']['null']:.1f}" if "null" in L.get("R2", {}) else "-",
                           f"{so['recall']:.1f} / {so['null']:.1f}" if so else "-"]) + r" \\"
    for key, disp, g in C.systems(ds):
        if g != cur:
            rows.append(("group", GROUPS[g])); cur = g
        r = D[ds]["systems"][key]
        rows.append(line(C.tex_escape(disp) + (" (conc.)" if key in C.CONCURRENT else ""), r, r.get("size_only_existing")))
    rows.append(("control", "Controls"))
    rows.append(line(r"\quad{\itshape control row: another study's reference}", D[ds]["control"]))
    rows.append(line(r"\quad{\itshape reference vs itself}", D[ds]["ref_self"]))
    cnt = D[ds]["reference_size_counts"]
    les = sum(cnt.get(c, 0) for c in ("NOD", "LN", "OPAC"))
    note = (rf"Sizes linked to findings by the clause-level location extractor (same rules on reference and report; "
            rf"cm$\to$mm, decimal comma, largest of A$\times$B, upper bound of ranges). Pooled lesion classes "
            rf"(nodule/mass, lymph node, opacity) $=$ {les} reference sizes; all reference sizes by class in "
            rf"b1\_linked\_sizes.json. One-to-one matching per study and class by smallest difference; P/R/F1@2 $=$ "
            rf"matched within 2\,mm over emitted / reference sizes; F1@20\% relative tolerance; strict $=$ side must agree "
            rf"when both state one; MAE over matched pairs; bin $=$ reference nodules whose matched nodule falls in the "
            rf"same bin ($<$6, 6--8, 8--15, $\geq$15\,mm). null $=$ per-system null ($K{{=}}100$ derangements); " + C.NET_DEF.replace("{", "{{").replace("}", "}}") + rf" [95\% CI, "
            rf"patient bootstrap]. Last column: the existing size-only recall and its null (A3).")
    title = (r"B1 --- sizes linked to findings, CT-RATE (pooled lesion classes)" if ds == "ctrate"
             else r"B1 --- sizes linked to findings, in-house (pooled lesion classes)")
    tex = C.frame(title, ["system", "P@2", "R@2", "F1@2", "null", "NET\\%", "strict F1", "F1@20\\%", "MAE", "bin",
                          "R@2 null", "size-only R / null"], rows, note, height="7.4cm")
    C.write_frame("B1_linked_sizes", tex, f"frame{i + 1}.tex")
print("frames written")
