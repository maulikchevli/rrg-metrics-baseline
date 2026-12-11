"""Registry entries of the zfix imaging component (merge into inhouse_rerun/registry.py ARMS; see zfix/imaging/README.md).

Stems are new (verified unused 2026-11-23: no runs/external_baselines/inhouse/<stem>, rate_de/arms/<stem>.csv or
rate_de/rate_out/rate_<stem>). module = the arms module zfix/arms/zfix_img.py (module name zfix_img); merge_job writes
runs/external_baselines/inhouse/<stem>/{reports.csv, rate_arm.csv, merge_check.json, missing.tsv}.
"""
ARMS = {
    "global_noft_zfix": dict(dataset="inhouse", display="Global (Perceiver) no-FT [zfix]", module="zfix_img",
                             merge_job="zfix_img.merge_global", replaces="global_noft_imgfix"),
    "anat_noft_zfix": dict(dataset="inhouse", display="Anatomical (MedARC) no-FT [zfix]", module="zfix_img",
                           merge_job="zfix_img.merge_anat", replaces="anat_noft_imgfix"),
    "lesion_noft_zfix": dict(dataset="inhouse", display="Lesion v3 (MedARC) no-FT [zfix]", module="zfix_img",
                             merge_job="zfix_img.merge_lesion", replaces="lesion_noft_imgfix"),
}
