"""Output arms this launcher produces (single source of truth for runners, scoring and status).

key: arm stem = output dir name = RATE arm name (rate_de/arms/<stem>.csv). Never reuse a stem after changing a recipe or its
inputs (RATE silently reuses rate_out/rate_<stem> once >= 90% complete, and runners resume from existing parts/).
merge_job: the job whose success means <out>/reports.csv (and, in-house, rate_arm.csv) is final.
"""
from pathlib import Path

RUNS = Path(__file__).resolve().parents[2] / "runs/external_baselines"

ARMS = {
    # in-house (n = 2,953; German references; English reports)
    "medgemma15_4b":          dict(dataset="inhouse", display="MedGemma 1.5 4B", module="medgemma", merge_job="medgemma.merge"),
    "clinfusion_8b_pvseed":   dict(dataset="inhouse", display="ClinFusion-8B", module="clinfusion", merge_job="clinfusion.merge_inhouse"),
    "reg2rg_vistamask":       dict(dataset="inhouse", display="Reg2RG", module="reg2rg", merge_job="reg2rg.merge_inhouse"),
    "adaragct_8b":            dict(dataset="inhouse", display="AdaRAG-CT (8B)", module="adaragct", merge_job="adaragct.merge_inhouse"),
    # CT-RATE (n = 1,564 val)
    "clinfusion_8b_pvseed@ct": dict(dataset="ctrate", stem="clinfusion_8b_pvseed", display="ClinFusion-8B (seed per volume)",
                                    module="clinfusion", merge_job="clinfusion.merge_ct", paper_row=True),
    "reg2rg_pvseed@ct":        dict(dataset="ctrate", stem="reg2rg_pvseed", display="Reg2RG ours, RadGenome masks (calibration)",
                                    module="reg2rg", merge_job="reg2rg.merge_ct_radgenome"),
    "reg2rg_pvseed_vistamask@ct": dict(dataset="ctrate", stem="reg2rg_pvseed_vistamask",
                                       display="Reg2RG ours, VISTA-mapped masks (calibration)", module="reg2rg",
                                       merge_job="reg2rg.merge_ct_vista"),
    "adaragct_8b_ours@ct":     dict(dataset="ctrate", stem="adaragct_8b_ours", display="AdaRAG-CT ours, re-extracted features (calibration)",
                                    module="adaragct", merge_job="adaragct.merge_ct"),
}

# Orientation re-runs, phase 1 (2026-11-23; components and READMEs in zfix/, arms modules symlinked into arms/). Each
# replaces a stored in-house row that read the 2,449 L,P,I-header test scans upside down (orientation/summary.txt):
#   replaces    stored arm stem (rate_de/arms/<stem>.csv)
#   stored_key  its system key in evaluation/story_checks/common.py (summary.py: stored-vs-corrected table)
#   paper       (t3_results_ih group, System cell, FT cell) of the row it replaces
# Phase 2 (train-cohort orientation fix, COLIPRI ft12 + symbolic in-house LoRA re-trains) comes later.
_ZFIX = [
    # stem, display, module, merge_job, replaces, stored_key, paper
    ("ct_chat_zfix", "CT-CHAT [zfix]", "zfix_base_ctchat_nvreason", "zfix_base.ctchat.merge", "ct_chat", "inhouse_ct_chat",
     ("Published systems", "CT-CHAT", "--")),
    ("ker_vljepa_3b_zfix", "Ker-VLJEPA-3B [zfix]", "zfix_base_astra_ker", "zfix_base.ker.merge", "ker_vljepa_3b_size224",
     "inhouse_ker_vljepa", ("Published systems", "Ker-VLJEPA-3B", "--")),
    ("astra_zfix", "Astra [zfix]", "zfix_base_astra_ker", "zfix_base.astra.merge", "astra", "inhouse_astra",
     ("Concurrent work", "Astra", "--")),
    ("nvreason_ct_zfix", "NV-Reason-CT [zfix, CT-RATE recipe]", "zfix_base_ctchat_nvreason", "zfix_base.nvreason.merge",
     "nvreason_ct", "inhouse_nvreason", ("Concurrent work", "NV-Reason-CT", "--")),
    ("global_noft_zfix", "Global (Perceiver) no-FT [zfix]", "zfix_img", "zfix_img.merge_global", "global_noft_imgfix",
     "inhouse_global_noft", ("Ours: image-token route", "Global (Perceiver)", "no")),
    ("anat_noft_zfix", "Anatomy pool no-FT [zfix]", "zfix_img", "zfix_img.merge_anat", "anat_noft_imgfix",
     "inhouse_anat_noft", ("Ours: image-token route", "Anatomy pool", "no")),
    ("lesion_noft_zfix", "Lesion pool no-FT [zfix]", "zfix_img", "zfix_img.merge_lesion", "lesion_noft_imgfix",
     "inhouse_lesion_noft", ("Ours: image-token route", "Lesion pool", "no")),
    ("symbolic_raw_zfix", "Template [zfix]", "zfix_sym", "zfix_sym.merge_raw", "symbolic_raw_fixed_ofix",
     "symbolic_raw_fixed_ofix", ("Ours: text route", "Template", "--")),
    ("symbolic_prompt_zfix", "Prompted writer [zfix]", "zfix_sym", "zfix_sym.merge_prompt", "symbolic_prompt_fixed_s_ofix",
     "symbolic_prompt_fixed_s_ofix", ("Ours: text route", "Prompted writer", "no")),
    ("symbolic_ctrate_noft_zfix", "Trained writer no-FT [zfix]", "zfix_sym", "zfix_sym.merge_ctrate",
     "symbolic_ctrate_noft_full_ofix", "symbolic_ctrate_noft_full_ofix", ("Ours: text route", "Trained writer", "no")),
    # phase 2 (2026-11-24): FT rows re-trained on the orientation-corrected train cohort (zfix2/, train_env.py)
    ("global_ft_zfix", "Global (Perceiver) FT [zfix]", "zfix2_img", "zfix2_img.merge_global", "global_ft12_imgfix",
     "inhouse_global_ft", ("Ours: image-token route", "Global (Perceiver)", "yes")),
    ("anat_ft_zfix", "Anatomy pool FT [zfix]", "zfix2_img", "zfix2_img.merge_anat", "anat_ft12_imgfix",
     "inhouse_anat_ft", ("Ours: image-token route", "Anatomy pool", "yes")),
    ("lesion_ft_zfix", "Lesion pool FT [zfix]", "zfix2_img", "zfix2_img.merge_lesion", "lesion_ft12_imgfix",
     "inhouse_lesion_ft", ("Ours: image-token route", "Lesion pool", "yes")),
    ("symbolic_lora_zfix", "Trained writer FT [zfix]", "zfix2_sym", "zfix2_sym.merge_lora", "symbolic_lora_fixed_ofix",
     "symbolic_lora_fixed_ofix", ("Ours: text route", "Trained writer", "yes")),
    # in-house NV-Reason-CT-encoder image-route rows (appendix, not t3): zfix3/registry_nv.py (no stored_key / paper)
    ("nv_global_noft_zfix", "NV Global (Perceiver) no-FT [zfix]", "zfix3_nv", "zfix3_nv.merge_global_noft",
     "nv_global_noft", None, None),
    ("nv_anat_noft_zfix", "NV Anatomy pool no-FT [zfix]", "zfix3_nv", "zfix3_nv.merge_anat_noft",
     "nv_anat_noft", None, None),
    ("nv_lesion_noft_zfix", "NV Lesion pool no-FT [zfix]", "zfix3_nv", "zfix3_nv.merge_lesion_noft",
     "nv_lesion_noft", None, None),
    ("nv_global_ft_zfix", "NV Global (Perceiver) FT [zfix]", "zfix3_nv", "zfix3_nv.merge_global_ft",
     "nv_global_ft12", None, None),
    ("nv_anat_ft_zfix", "NV Anatomy pool FT [zfix]", "zfix3_nv", "zfix3_nv.merge_anat_ft",
     "nv_anat_ft12", None, None),
    ("nv_lesion_ft_zfix", "NV Lesion pool FT [zfix]", "zfix3_nv", "zfix3_nv.merge_lesion_ft",
     "nv_lesion_ft12", None, None),
]
for _s, _disp, _mod, _merge, _rep, _key, _paper in _ZFIX:
    ARMS[_s] = dict(dataset="inhouse", display=_disp, module=_mod, merge_job=_merge, replaces=_rep, stored_key=_key,
                    paper=_paper)


def stem(key):
    return ARMS[key].get("stem", key)


def out_dir(key):
    a = ARMS[key]
    return RUNS / ("inhouse" if a["dataset"] == "inhouse" else "ctrate") / stem(key)
