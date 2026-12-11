"""Registry entries of the zfix3_nv component: the six in-house NV-Reason-CT-encoder image-route rows re-run with the
orientation fix (zfix3/nv/, group zfix3_nv). Same tuple format as inhouse_rerun/registry.py `_ZFIX`:
    (stem, display, module, merge_job, replaces, stored_key, paper)

These are APPENDIX rows (the NV-encoder comparison, runs/nvreason_ct_inhouse/tables.md), not t3 rows. What the launcher
machinery does with the three optional fields (checked 2026-11-24):
  * arms/scoring.py reads none of them: every registry arm with dataset "inhouse" gets the same six scoring jobs
    (scoring.ih_<stem>.{stage,rate87,labels,ctfb,loc,paper}), so these rows are scored exactly like the COLIPRI zfix rows;
  * scoring/summary.py treats an arm WITH stored_key as a t3 re-run: zfix_section reads the stored row through
    D.row_metrics("inhouse", stored_key) and pairs it with C.labels(...), and tex_rows unpacks paper = (group, System, FT)
    unconditionally (`grp, name, ft = a["paper"]`). The stored NV arms have no key in evaluation/story_checks/
    common.py, and paper=None would raise in tex_rows (caught there, but it replaces the whole RESULTS_rows.tex with a
    "% failed" line). So stored_key is NOT supported for these rows;
  * replaces is informational only (summary.py prints it for stored_key rows).
Chosen: replaces = the stored NV stem (env.sh OUTPUTS / results.json system key: nv_<arm>_noft, nv_<arm>_ft12),
stored_key = None, paper = None. Consequence in summary.py: the rows appear in RESULTS.md's in-house section as new rows
(scored, with gates) and, like any new in-house arm without stored_key, in RESULTS_rows.tex's "Published systems"
comment block and registration hints, which must be ignored for them. NV vs COLIPRI comes from zfix3_nv.compare.
Stems verified unused (no runs/external_baselines/inhouse/<stem>, no rate_de/arms/<stem>.csv, 2026-11-24).
The integrator merges ARMS into registry.ARMS (or appends ZFIX3_NV to registry._ZFIX: the loop there copies the
tuple fields as they are).
"""
ZFIX3_NV = [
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
ARMS = {s: dict(dataset="inhouse", display=d, module=m, merge_job=mj, replaces=r, stored_key=k, paper=p)
        for s, d, m, mj, r, k, p in ZFIX3_NV}
