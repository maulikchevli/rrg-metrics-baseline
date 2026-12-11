"""Registry entries of the zfix symbolic component (merge into inhouse_rerun/registry.py ARMS).

Stems are new (never used before: checked against rate_de/arms, rate_out, runs/external_baselines/inhouse, runs/symbolic_*).
`replaces` names the stored row each one supersedes; `lang` is the output language (paper_metrics.py decides BLEU/ROUGE
by detecting the report language itself: only symbolic_prompt_zfix, German, gets lexical scores; nothing to set).
"""
ARMS = {
    "symbolic_raw_zfix": dict(dataset="inhouse", display="Template", module="zfix_sym", merge_job="zfix_sym.merge_raw",
                              replaces="symbolic_raw_fixed_ofix", lang="en"),
    "symbolic_prompt_zfix": dict(dataset="inhouse", display="Prompted writer", module="zfix_sym",
                                 merge_job="zfix_sym.merge_prompt", replaces="symbolic_prompt_fixed_s_ofix", lang="de"),
    "symbolic_ctrate_noft_zfix": dict(dataset="inhouse", display="Trained writer (CT-RATE adapter, no in-house FT)",
                                      module="zfix_sym", merge_job="zfix_sym.merge_ctrate",
                                      replaces="symbolic_ctrate_noft_full_ofix", lang="en"),
}
