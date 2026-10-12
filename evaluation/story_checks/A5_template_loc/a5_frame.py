"""A4/A5 frame (reads A4_worksheet/a4_worksheet.json and A5_template_loc/a5_template_loc.json)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402

a4 = json.loads((C.OUT / "A4_worksheet/a4_worksheet.json").read_text())
a5 = json.loads((HERE / "a5_template_loc.json").read_text())
t, m = a5["ctrate_template"], a5["inhouse_prompt"]
L = json.loads((C.SCORES / "loc/bootstrap/loc_ci.json").read_text())["inhouse"]["symbolic_prompt_fixed_s_ofix"]
pc = lambda ds, c, k: a4[ds]["per_class_mean_per_worksheet"].get(c, {}).get(k, 0)  # noqa: E731
r = [("group", "A4 --- worksheet contents (mean per worksheet)")]
r.append(r"nodule items (with side and lobe code) & %.1f (%.1f) & %.1f (%.1f) \\" % (pc("ctrate", "nodule", "items"), pc("ctrate", "nodule", "with_lobe"), pc("inhouse", "nodule", "items"), pc("inhouse", "nodule", "with_lobe")))
r.append(r"\quad reportable nodules with a location & %.2f & %.2f \\" % (pc("ctrate", "nodule", "reportable_located"), pc("inhouse", "nodule", "reportable_located")))
r.append(r"pleural effusion items (side only) & %.2f & %.2f \\" % (pc("ctrate", "pleural_effusion", "items"), pc("inhouse", "pleural_effusion", "items")))
r.append(r"aorta / pericardial items (no lung location) & %.2f / %.2f & %.2f / %.2f \\" % (pc("ctrate", "aorta", "items"), pc("ctrate", "pericardial_effusion", "items"), pc("inhouse", "aorta", "items"), pc("inhouse", "pericardial_effusion", "items")))
r.append(r"classifier probes, label / external (no location) & %.0f / %.0f & %.1f / %.0f \\" % (pc("ctrate", "classifier: label", "probes"), pc("ctrate", "classifier: ext (radchest)", "probes"), pc("inhouse", "classifier: label", "probes"), pc("inhouse", "classifier: ext (radchest)", "probes")))
r.append(r"bronchopulmonary segments / lymph-node items & none / none & none / none \\")
r.append(("group", "A5 --- why the CT-RATE template localizes at chance (\\%)"))
f, a, g, cv = (t["rendering_fidelity_reportable_items"], t["worksheet_vs_reference_agreement"],
               t["agreement_given_reference_localizes_a_nodule"], t["reference_tuples_covered_by_worksheet"])
r.append(r"rendering fidelity: located item read back from the template (nodule side / lobe / effusion side) & %.0f / %.0f / %.0f & \\" % (f["NOD/side"]["pct"], f["NOD/lobe"]["pct"], f["PLEFF/side"]["pct"]))
r.append(r"worksheet item found in the reference (nodule side / lobe / effusion side) & %.1f / %.1f / %.1f & \\" % (a["NOD/side"]["pct"], a["NOD/lobe"]["pct"], a["PLEFF/side"]["pct"]))
r.append(r"\quad the same, studies whose reference localizes a nodule (side / lobe) & %.1f / %.1f & \\" % (g["side"]["pct"], g["lobe"]["pct"]))
r.append(r"reference tuples covered by the worksheet (nodule side / lobe / effusion side) & %.1f / %.1f / %.1f & \\" % (cv["NOD/side"]["pct"], cv["NOD/lobe"]["pct"], cv["PLEFF/side"]["pct"]))
r.append(r"reference lobe tuples in classes the template localizes (nodule only) & %.1f & \\" % t["share_reference_lobe_tuples_in_classes_template_localizes"])
r.append(("group", "A5 --- in-house prompt arm: split German lobe forms, before / after the extractor fix (E1)"))
lf = m["lobe_phrase_forms"]
r.append(r"split-form lobe phrase (`im rechten oberen Lobe/Lappen'): prompt / reference (\%%) & & %.1f / %.1f \\" % (lf["prompt"]["pct_split_form_lobe_phrase"], lf["reference"]["pct_split_form_lobe_phrase"]))
r.append(r"reports with an extracted lobe tuple (\%%): CT-RATE prompt; in-house prompt before $\to$ after fix & %.1f & %.1f $\to$ %.1f \\" % (m["ctrate_prompt_pct_reports_with_lobe_tuple"], m["before_split_form_fix_pct_reports_with_lobe_tuple"], m["pct_reports_with_lobe_tuple"]))
r.append(r"in-house prompt lobe F1 before $\to$ after fix (chance row 10.7) & & 1.6 $\to$ %.1f \\" % L["aware_lobe_F"]["point"])
r.append(r"worksheets with a reportable nodule carrying a lobe (\%%) & %.1f & %.1f \\" % (m["ctrate_worksheets_with_reportable_lobed_nodule"], m["pct_worksheets_with_reportable_lobed_nodule"]))
note = (r"Worksheets: runs/symbolic\_ofix (CT-RATE records\_val for the template, records\_val\_fixed and in-house records\_test\_fixed "
        r"otherwise; item fields identical). Location fields: items[].laterality and items[].location (lobe code for nodules). "
        r"The template is rendered with build\_fixed\_raw (\texttt{--no-lobes}): classifier-probe findings get no location. "
        r"Extractor: the loc extractor; E1 added split German lobe forms and -lobus compounds (CT-RATE output unchanged, "
        r"in-house only the prompt arms change). Side-by-side files (30 cases each) in story\_checks/A5\_template\_loc/.")
C.write_frame("A5_template_loc", C.frame(r"A4/A5 --- what the worksheet localizes, and why the template does not",
                                         ["quantity", "CT-RATE", "in-house"], r, note, height="7.2cm", colspec="p{9.2cm} c c"))
print("A4/A5 frame written")
