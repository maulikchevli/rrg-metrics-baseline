"""A3 frames: per-system NET for measurement recall and localization (reads a3_meas.json, a3_loc.json, loc_ci.json)."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402

M = json.loads((HERE / "a3_meas.json").read_text())
L = json.loads((HERE / "a3_loc.json").read_text())
E2 = json.loads((C.OUT / "E2_report_measurement/e2_report_measurement.json").read_text())["systems"]
LOCCI = json.loads((C.SCORES / "loc/bootstrap/loc_ci.json").read_text())
GROUPS = {"baseline": "Baselines", "image": "Imaging-token arms (this work)", "symbolic": "Symbolic arms (this work)",
          "img_scale": "Training-size series: image arm", "sym_scale": "Training-size series: symbolic LoRA"}
net = lambda v: C.cell(v["net_norm"], *v["net_norm_ci"])  # noqa: E731  (chance-corrected NET, %)
for i, (ds, title) in enumerate((("ctrate", r"A3 --- per-system floors: measurement recall and localization, CT-RATE"),
                                 ("inhouse", r"A3 --- per-system floors: measurement recall and localization, in-house"))):
    rows, cur = [], None
    for key, disp, g in C.systems(ds):
        if g != cur:
            rows.append(("group", GROUPS[g])); cur = g
        m, l = M[ds][key], L[ds][key]
        if ds == "inhouse":       # in-house recall against the radiologist report (E2), not the worksheet
            e = E2[f"{key}_imgfix"] if (C.USE_IMGFIX and key in C.IMGFIX) else E2.get(f"{key}_prefix", E2.get(key))
            m = {"obs_recall": e["mR"]["point"], "null_recall_mean": e["mR_null"]["mean"], "net": e["mR_null"]["net"],
                 "net_ci": e["mR_null"]["net_ci"],
                 "net_norm": e["mR_null"]["net_norm"], "net_norm_ci": e["mR_null"]["net_norm_ci"]}
        rows.append(" & ".join([C.tex_escape(disp) + (" (conc.)" if key in C.CONCURRENT else ""),
                                f"{m['obs_recall']:.1f}", f"{m['null_recall_mean']:.1f}", net(m), net(l["side"]),
                                f"{l['lobe']['score']:.1f}", f"{l['lobe']['null']:.1f}", net(l["lobe"]), net(l["seg"]),
                                net(l["lobe_det"]), net(l["lobe_any"])]) + r" \\")
    ch = LOCCI[ds]["chance"]
    rows.append(("control", "Control"))
    rows.append(" & ".join([r"\quad{\itshape control row: another study's reference (score)}", "", "", "",
                            f"{ch['aware_side_F']['point']:.1f}", f"{ch['aware_lobe_F']['point']:.1f}", "", "",
                            f"{ch['aware_seg_F']['point']:.1f}", f"{ch['det_lobe_F']['point']:.1f}",
                            f"{ch['agn_lobe_F']['point']:.1f}"]) + r" \\")
    meas = (r"mR $=$ lead-table measurement recall (CT-RATE: type-matched recall vs.\ the reference size list; in-house: "
            r"mask recall vs.\ the fixed worksheets); null $=$ mean of $K{=}500$ study permutations (reviewer\_controls "
            r"code path, seed 20261007)" if ds == "ctrate" else
            r"mR $=$ in-house lead-table recall against the radiologist report (numbers matched one-to-one within "
            r"$\max(1\,$mm$, 10\%)$, E2); null $=$ mean of $K{=}500$ study permutations")
    note = (meas + r". Localization (unchanged extractor/scorer): finding-aware side, lobe, segment F1, lobe F1$\,|\,$det., "
            r"lobe F1 any; null $=$ the system's reports against other studies' references, mean of $K{=}100$ random "
            r"derangements. " + C.NET_DEF + r" [95\% CI, patient bootstrap $B{=}1000$]. Control row: the localization tables' chance row (scores, one per cohort)."
            + (C.INHOUSE_IMG_NOTE if ds == "inhouse" else ""))
    tex = C.frame(title, ["system", "mR", "null", "mR NET\\%", "side NET\\%", "lobe F1", "null", "lobe NET\\%", "seg NET\\%",
                          r"lobe$|$det NET\%", "lobe any NET\\%"], rows, note, height="7.4cm")
    C.write_frame("A3_system_floors", tex, f"frame{i + 1}.tex")
print("frames written")
