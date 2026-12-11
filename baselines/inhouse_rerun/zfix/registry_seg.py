"""Registry entries of the zfix segmentation component (merged into inhouse_rerun/registry.ARMS by the integrator).

zfix_seg produces no report row and therefore no stem: it re-makes the in-house TEST effusion + nodule masks on
orientation-corrected input (arms module zfix/arms/zfix_seg.py, README zfix/seg/README.md). ARMS stays empty so that a
merge into registry.ARMS adds nothing scoring would pick up. PRODUCTS describes what the consumer components use.
"""
ARMS = {}

PRODUCTS = {
    "zfix_seg": dict(
        dataset="inhouse", module="zfix_seg", group="zfix_seg",
        gate_job="zfix_seg.sanity",            # imaging (lesion arms) and symbolic depend on this job
        interface="inhouse_rerun/zfix/seg/paths.py: lung_mask_dir(acc), LUNG_MASK_FILES, complete(acc)",
        replaces="/workspace/data/inhouse/<acc>/{pleural_effusion,pericardial_effusion,lung_nodules}"
                 ".nii.gz + luna_detections.json (test cohort, header-oriented input)",
        record="runs/external_baselines/inhouse_rerun/zfix_seg/sanity.json",
    ),
}
