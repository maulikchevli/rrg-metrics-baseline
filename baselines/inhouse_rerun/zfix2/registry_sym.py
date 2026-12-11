"""Registry row of the zfix2 symbolic component (merge into inhouse_rerun/registry.py `_ZFIX`; same tuple format:
stem, display, module, merge_job, replaces, stored_key, paper).

Stem is new (never used before: checked against rate_de/arms, rate_out, runs/external_baselines/inhouse, runs/symbolic_*).
stored_key symbolic_lora_fixed_ofix resolves in evaluation/story_checks/common.py INHOUSE_SYSTEMS ("lora-fixed (2B FT)");
the paper row is t3_results_ih.tex "Ours: text route" / "Trained writer" / FT "yes". Output language: German
(paper_metrics.py detects it and computes BLEU-4 / ROUGE-L, as for the stored row; nothing to set).
"""
ROWS = [
    ("symbolic_lora_zfix", "Trained writer FT [zfix]", "zfix2_sym", "zfix2_sym.merge_lora", "symbolic_lora_fixed_ofix",
     "symbolic_lora_fixed_ofix", ("Ours: text route", "Trained writer", "yes")),
]

# the same entries as registry.py builds them from _ZFIX (for registry.ARMS.update(...) in tests / shims)
ARMS = {s: dict(dataset="inhouse", display=d, module=m, merge_job=mj, replaces=r, stored_key=k, paper=p)
        for s, d, m, mj, r, k, p in ROWS}
