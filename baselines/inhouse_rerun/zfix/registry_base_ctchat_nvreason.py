"""Registry entries of the zfix base_ctchat_nvreason component (merged into inhouse_rerun/registry.ARMS by the integrator).

Same format as registry.ARMS: key = stem = output dir name (runs/external_baselines/inhouse/<stem>) = RATE arm name. Both stems
are new (never used before; checked 2026-11-23: no runs/external_baselines/inhouse/<stem>, no rate_de/arms/<stem>.csv).
replaces = the stored in-house row this re-run supersedes (orientation fix only; NV-Reason-CT also takes the paper's
CT-RATE generation recipe, user decision 2026-11-23).
"""

ARMS = {
    "ct_chat_zfix": dict(dataset="inhouse", display="CT-CHAT", module="zfix_base_ctchat_nvreason", merge_job="zfix_base.ctchat.merge",
                         replaces="ct_chat",
                         recipe="our run_ct_chat_inhouse.py unchanged (CTViT -> CT-CHAT llama_3.1_8b LoRA, batch 4, greedy, "
                                "512 new tokens); NPZ affine through orient.fix_affine"),
    "nvreason_ct_zfix": dict(dataset="inhouse", display="NV-Reason-CT", module="zfix_base_ctchat_nvreason",
                             merge_job="zfix_base.nvreason.merge", replaces="nvreason_ct",
                             recipe="lexpert nvreasonct_report_gen, config nvreasonct_report_ctrate_think + "
                                    "++max_new_tokens=2048 (thinking on) with nvreasonct_report_inhouse's dataset; Findings + "
                                    "Impression extraction of rerun_fix/run_all.sh merge_nv; _LoadMRINpz affine through "
                                    "orient.fix_affine"),
}
