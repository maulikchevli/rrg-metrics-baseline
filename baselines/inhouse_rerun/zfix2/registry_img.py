"""Registry entries of the zfix2 imaging component (phase 2: the in-house COLIPRI FT12 rows re-trained on the
orientation-corrected train cohort). Same tuple format as inhouse_rerun/registry.py `_ZFIX`:
    (stem, display, module, merge_job, replaces, stored_key, paper)
replaces / stored_key checked against evaluation/story_checks/common.py (2026-11-24): FT12_FINAL = True, so
IMGFIX["inhouse_<arm>_ft"] = "<arm>_ft12_imgfix" for global / anat / lesion. Stems verified unused (no
runs/external_baselines/inhouse/<stem>). The integrator appends ZFIX2_IMG to registry._ZFIX (or ARMS to registry.ARMS).
"""
ZFIX2_IMG = [
    ("global_ft_zfix", "Global (Perceiver) FT [zfix]", "zfix2_img", "zfix2_img.merge_global", "global_ft12_imgfix",
     "inhouse_global_ft", ("Ours: image-token route", "Global (Perceiver)", "yes")),
    ("anat_ft_zfix", "Anatomy pool FT [zfix]", "zfix2_img", "zfix2_img.merge_anat", "anat_ft12_imgfix",
     "inhouse_anat_ft", ("Ours: image-token route", "Anatomy pool", "yes")),
    ("lesion_ft_zfix", "Lesion pool FT [zfix]", "zfix2_img", "zfix2_img.merge_lesion", "lesion_ft12_imgfix",
     "inhouse_lesion_ft", ("Ours: image-token route", "Lesion pool", "yes")),
]
ARMS = {s: dict(dataset="inhouse", display=d, module=m, merge_job=mj, replaces=r, stored_key=k, paper=p)
        for s, d, m, mj, r, k, p in ZFIX2_IMG}
