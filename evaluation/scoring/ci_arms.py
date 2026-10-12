"""Arm manifest for CI computation.

Every arm in the paper's CT-RATE tables that uses a LoRA-2B writer or is a
reported baseline. 9B / 27B / 30B rows are intentionally skipped.

Each arm points to its source prediction file plus the format tag used by
``ci_normalize`` to produce a canonical jsonl at ``normalized_path``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


REPO = Path("/workspace/code")
SRC_EVAL = Path("/workspace/code/runs/legacy_eval")
SRC_RW = SRC_EVAL / "report_writer"
SRC_BASELINES = SRC_EVAL / "results" / "experiment_validation"

# Ported into the original tree: outputs (normalized / per_scan / bootstrap) live
# here, but arm `source` paths + the vlm_rrg package still resolve under REPO
# (the repo, read-only to us).
CI_CACHE = Path("/workspace/code/runs/ci")
NORMALIZED_DIR = CI_CACHE / "normalized"
PERSCAN_DIR = CI_CACHE / "per_scan"
BOOTSTRAP_DIR = CI_CACHE / "bootstrap"

CT_RATE_REFERENCE_CSV = Path("/workspace/data/ct_rate/reports/validation_reports.csv")
CT_RATE_GT_LABELS = Path("/workspace/data/ct_rate/reports/valid_predicted_labels.csv")
RADBERT_WEIGHTS = Path("/workspace/checkpoints/RadBertClassifier.pth")
MEASUREMENT_GT_CSV = SRC_EVAL / "measurement_benchmark" / "merged_size_reference.csv"

# in-house (in-house cohort) resources — all under the original vlm-v-novtoken-rrg tree.
INHOUSE_ROOT = Path("/workspace/code/shared/segmentation_inhouse")
INHOUSE_PRED_DIR = INHOUSE_ROOT / "inhouse_image" / "out"
INHOUSE_RATE_GT_LABELS = Path("/workspace/code/runs/results/experiment_inhouse/gt_labels.csv")
INHOUSE_RATE_Q2L = Path("/workspace/code/runs/results/experiment_inhouse/inhouse_chest_ct_question_to_label.json")
INHOUSE_RATE_OUT = INHOUSE_ROOT / "rate_de" / "rate_out"   # <arm>/questions.csv or final_results.json per arm
INHOUSE_RECORDS_DIR = INHOUSE_ROOT / "symbolic" / "data" / "records_inhouse_test"


@dataclass
class Arm:
    name: str              # short slug used in filenames + table rows
    display: str           # pretty name for the final table
    group: str             # 'baseline' | 'image_ours' | 'symbolic'
    source: Path           # original prediction file / dir
    format: str            # 'jsonl_ours' | 'csv_baseline' | 'per_file_json'
    dataset: str = "ct_rate"
    skip_lexical: bool = False       # 'raw(template)' had no re-scorable text
    skip_measurement: bool = False
    skip_classification: bool = False
    # CTFB-only override: if the shared judge cache was populated against a
    # DIFFERENT prediction text (e.g. we scored arm2_perceiver from another tree,
    # we re-ran inference later and got different text), point CTFB at the
    # version we scored so we hit the cache without re-invoking the judge.
    # Other metrics (RadBERT, measurement, lexical) still use `source`.
    ctfb_source: Path | None = None
    ctfb_format: str | None = None   # 'csv_baseline' | 'per_file_json' | 'per_file_txt'
    ctfb_skip: bool = False           # mark CTFB as not applicable in the table

    @property
    def normalized_path(self) -> Path:
        return NORMALIZED_DIR / f"{self.name}.jsonl"

    @property
    def ctfb_normalized_path(self) -> Path:
        return NORMALIZED_DIR / f"{self.name}_ctfbsrc.jsonl"


ARMS: list[Arm] = [
    # ------------------------------------------------------------- baselines
    # ct_chat_a + ct_chat_b together — the original CTFB cache was built against the
    # union of both runs via `_base([ct_chat_a, ct_chat_b])`. Our RadBERT etc.
    # earlier used ct_chat_a only; we extend the source to a list so all
    # metrics use the union, matching the original reported numbers.
    Arm("ct_chat", "CT-CHAT", "baseline",
        [SRC_BASELINES / "ct_chat_a" / "reports.csv",
         SRC_BASELINES / "ct_chat_b" / "reports.csv"],
        "csv_baseline_list"),
    Arm("merlin", "Merlin", "baseline",
        SRC_BASELINES / "merlin" / "reports.csv", "csv_baseline"),
    Arm("radagent", "RadAgent", "baseline",
        SRC_BASELINES / "radagent" / "reports.csv", "csv_baseline"),
    Arm("nvreason_ct", "NV-Reason-CT", "baseline",
        SRC_BASELINES / "nvreason_ct" / "reports.csv", "csv_baseline"),

    # ------------------------------------------------------------ our image
    # CTFB override: we cached a different Perceiver run (Sep 21 /
    # arm2_perceiver/reports.csv). Point CTFB at his version so we hit the
    # cache; RadBERT/measurement/lexical still use our latest predictions.
    Arm("perceiver", "Perceiver (K=1728)", "image_ours",
        REPO / "runs" / "eval_perceiver_qwen3vl_2b_anatomical_split_ddp4_fullval.jsonl",
        "jsonl_ours",
        ctfb_source=SRC_EVAL / "arm2_perceiver" / "reports.csv", ctfb_format="csv_baseline"),
    # New arm; we never scored it, so CTFB cache has no coverage.
    Arm("medarc_anatomical_v3", "MedARC anatomical (v3)", "image_ours",
        REPO / "runs" / "eval_anatomical_medarc_selectmerge_qwen3_5_2b_v3_anatomy_fullval.jsonl",
        "jsonl_ours",
        ctfb_skip=True),
    Arm("medarc_lesion_v3", "MedARC lesion v3", "image_ours",
        REPO / "runs" / "eval_anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion_fullval.jsonl",
        "jsonl_ours"),
    # OLD anatomical (K=63 select-merge) + OLD lesion — present in the original deck
    # (tables_only.tex) alongside the v3 arms, so we re-score them for their own
    # CIs. No CTFB judge cache exists for these, so their CTFB cell stays a bare
    # point estimate (no CI) in the final table.
    # CTFB override: the judge cache was built against the original arm2_selectmerge /
    # arm2_lesion reports (CTFB 34.52 / 32.78 in the deck). Point CTFB at those
    # so we hit the cache (CPU, no judge); RadBERT/measurement/lexical still use
    # the runs jsonl above.
    Arm("medarc_anatomical", "MedARC anatomical", "image_ours",
        REPO / "runs" / "eval_anatomical_medarc_selectmerge_qwen3_5_2b_fullval.jsonl",
        "jsonl_ours",
        ctfb_source=SRC_EVAL / "arm2_selectmerge" / "reports.csv", ctfb_format="csv_baseline"),
    Arm("medarc_lesion", "MedARC lesion", "image_ours",
        REPO / "runs" / "eval_anatomical_medarc_selectmerge_qwen3_5_2b_lesion_fullval.jsonl",
        "jsonl_ours",
        ctfb_source=SRC_EVAL / "arm2_lesion" / "reports.csv", ctfb_format="csv_baseline"),
    # Hybrid v1 was re-eval'd with fixed infer.py on 2026-10-07; text differs
    # from the cached version. Point CTFB at the pre-fix cached run.
    Arm("medarc_lesion_v3_hybrid", "MedARC lesion v3 hybrid", "image_ours",
        REPO / "runs" / "eval_anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion_hybrid_fullval.jsonl",
        "jsonl_ours",
        ctfb_source=REPO / "runs" / "arm2_v3_lesion_hybrid" / "reports.csv",
        ctfb_format="csv_baseline"),

    # ------------------------------------------------------- symbolic LoRA-2B
    Arm("sym_raw", "raw (template) +thr-fix", "symbolic",
        Path("/workspace/code/text_route/vista_worksheets/value_dump/reports_fixed_raw_full"),
        "per_file_txt",
        skip_lexical=False, skip_measurement=False,
        ctfb_source=SRC_RW / "reports_symbolic_vista_raw", ctfb_format="per_file_json"),
    Arm("sym_prompt_2b", "prompt (2B) +thr-fix", "symbolic",
        SRC_RW / "reports_symbolic_vista_prompt_fixed", "per_file_json"),
    Arm("sym_lora2b_fullsft", "lora2b (+clf, full SFT)", "symbolic",
        SRC_RW / "reports_symbolic_vista_lora2b_clf_n22914", "per_file_json"),
    Arm("sym_lora2b_scoped", "lora2b (+clf, scoped)", "symbolic",
        SRC_RW / "reports_symbolic_vista_lora2b_clf_scoped", "per_file_json"),
]


def iter_ct_rate_arms() -> list[Arm]:
    return [a for a in ARMS if a.dataset == "ct_rate"]


# ---------------------------------------------------------------- in-house arms


@dataclass
class InhouseArm:
    """in-house arm: predictions + the original cached RATE-87 output + whether FT."""
    name: str
    display: str
    group: str            # 'image_ours' | 'symbolic'
    jsonl_source: Path    # predictions (the original tree, same schema as our CT-RATE jsonls)
    rate_arm_dir: Path    # the original rate_de/rate_out/<rate_X> dir with questions.csv
    ft: str = "no"        # 'no' | 'yes' | '--' (symbolic has no FT split)


INHOUSE_ARMS: list[InhouseArm] = [
    # ------------------------------------------------- image arms (no-FT / FT)
    InhouseArm("inhouse_global_noft", "Global (Perceiver) no-FT", "image_ours",
           INHOUSE_PRED_DIR / "global_noft.jsonl", INHOUSE_RATE_OUT / "rate_global_noft", ft="no"),
    InhouseArm("inhouse_global_ft",   "Global (Perceiver) FT",   "image_ours",
           INHOUSE_PRED_DIR / "global_ft.jsonl",   INHOUSE_RATE_OUT / "rate_global_ft",   ft="yes"),
    InhouseArm("inhouse_anat_noft",   "Anatomical (MedARC) no-FT", "image_ours",
           INHOUSE_PRED_DIR / "anat_noft.jsonl",   INHOUSE_RATE_OUT / "rate_anat_noft",   ft="no"),
    InhouseArm("inhouse_anat_ft",     "Anatomical (MedARC) FT",   "image_ours",
           INHOUSE_PRED_DIR / "anat_ft.jsonl",     INHOUSE_RATE_OUT / "rate_anat_ft",     ft="yes"),
    InhouseArm("inhouse_lesion_noft", "Lesion v3 (MedARC) no-FT", "image_ours",
           INHOUSE_PRED_DIR / "lesion_noft.jsonl", INHOUSE_RATE_OUT / "rate_lesion_noft", ft="no"),
    InhouseArm("inhouse_lesion_ft",   "Lesion v3 (MedARC) FT",   "image_ours",
           INHOUSE_PRED_DIR / "lesion_ft.jsonl",   INHOUSE_RATE_OUT / "rate_lesion_ft",   ft="yes"),
    InhouseArm("inhouse_hybrid_noft", "Lesion v3 hybrid",         "image_ours",
           INHOUSE_PRED_DIR / "hybrid_noft.jsonl", INHOUSE_RATE_OUT / "rate_hybrid_noft", ft="no"),
    # ------------------------------------------------- baselines on in-house (reports
    # pre-generated at rate_de/arms/<arm>.csv; RATE-87 + CTFB scored by
    # run_inhouse_baselines.sh). group='baseline'; jsonl_source points at the csv.
    InhouseArm("inhouse_ct_chat",  "CT-CHAT",      "baseline",
           INHOUSE_ROOT / "rate_de" / "arms" / "ct_chat.csv",     INHOUSE_RATE_OUT / "rate_ct_chat",     ft="--"),
    InhouseArm("inhouse_merlin",   "Merlin",       "baseline",
           INHOUSE_ROOT / "rate_de" / "arms" / "merlin.csv",      INHOUSE_RATE_OUT / "rate_merlin",      ft="--"),
    InhouseArm("inhouse_nvreason", "NV-Reason-CT", "baseline",
           INHOUSE_ROOT / "rate_de" / "arms" / "nvreason_ct.csv", INHOUSE_RATE_OUT / "rate_nvreason_ct", ft="--"),
    # ------------------------------------------------- symbolic arms
    InhouseArm("inhouse_sym_raw",     "raw-fixed (template)",     "symbolic",
           Path("/dev/null"), INHOUSE_RATE_OUT / "rate_symbolic_raw_fixed", ft="--"),
    InhouseArm("inhouse_sym_lora_ctrate", "lora (CT-RATE transfer, EN out)", "symbolic",
           Path("/dev/null"), INHOUSE_RATE_OUT / "rate_symbolic_ctrate_noft_full", ft="no"),
    InhouseArm("inhouse_sym_prompt",  "prompt-fixed (2B, sampled)", "symbolic",
           Path("/dev/null"), INHOUSE_RATE_OUT / "rate_symbolic_prompt_fixed_s", ft="no"),
    InhouseArm("inhouse_sym_lora",    "lora-fixed (2B FT)",       "symbolic",
           Path("/dev/null"), INHOUSE_RATE_OUT / "rate_symbolic_lora_fixed", ft="yes"),
]
