"""The one system list for the paper tables, counts, macros and figures.

Systems are the story checks' list (evaluation/story_checks/common.py: CT_SYSTEMS / INHOUSE_SYSTEMS through
common.systems(), which also hides the in-house fine-tuned image rows until FT12_FINAL). Every result file the paper
reads (A2, A3, B1, CT-FineBench CIs) is produced from that same list, so a newly scored system (Ker-VLJEPA: add it
there, score it) shows up in every table, count and macro with no edit here. This file only adds paper names, row
groups, the in-house FT column and the appendix-only systems; a system missing from NAMES keeps its common.py name,
its group follows common.py (baseline -> earlier, or concurrent if listed in common.CONCURRENT).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "evaluation/story_checks"))
import common as C  # noqa: E402

COHORTS = {"ctrate": "CT-RATE", "inhouse": "In-house (German)"}
PREFIX = {"ctrate": "ct", "inhouse": "ih"}            # macro prefixes in numbers.tex
APPENDIX_ONLY = {"merlin", "inhouse_merlin"}          # Merlin: appendix tables only, never in main tables or counts
CONTROL = "Report of another patient"

GROUPS = {"earlier": "Published systems", "concurrent": "Concurrent work", "image": "Ours: image-token route",
          "text": "Ours: text route"}
PUBLISHED = ("earlier", "concurrent")

# key -> paper name; the order here is the row order inside a group (unlisted systems go last in their group)
NAMES = {
    "ct_chat": "CT-CHAT", "merlin": "Merlin", "radagent": "RadAgent", "medgemma15_4b": "MedGemma 1.5 4B",
    "clinfusion_8b": "ClinFusion-8B", "medarc": "MedARC (4B)", "reg2rg_authors": "Reg2RG",
    "adaragct_8b": "AdaRAG-CT (8B)", "ker_vljepa_3b": "Ker-VLJEPA-3B", "astra": "Astra", "nvreason_ct": "NV-Reason-CT",
    "perceiver": "Global (Perceiver)", "medarc_anatomical": "Anatomy pool", "medarc_lesion_v3": "Lesion pool",
    "sym_raw_ofix": "Template", "sym_prompt_2b_ofix": "Prompted writer", "sym_lora2b_clf_n22914_ofix": "Trained writer",
    "inhouse_ct_chat": "CT-CHAT", "inhouse_merlin": "Merlin", "inhouse_medarc": "MedARC (4B)", "inhouse_ker_vljepa": "Ker-VLJEPA-3B",
    "inhouse_astra": "Astra",
    "inhouse_nvreason": "NV-Reason-CT",
    "inhouse_global_noft": "Global (Perceiver)", "inhouse_global_ft": "Global (Perceiver)",
    "inhouse_anat_noft": "Anatomy pool", "inhouse_anat_ft": "Anatomy pool",
    "inhouse_lesion_noft": "Lesion pool", "inhouse_lesion_ft": "Lesion pool",
    "symbolic_raw_fixed_ofix": "Template", "symbolic_prompt_fixed_s_ofix": "Prompted writer",
    "symbolic_ctrate_noft_full_ofix": "Trained writer", "symbolic_lora_fixed_ofix": "Trained writer",
}
# in-house only: was the report writer fine-tuned on in-house reports? Mirrors the FT column of the deck's in-house lead
# table (checked against it by data.check_ft); published systems and the template: "--" (nothing we fine-tune there)
FT_INHOUSE = {"inhouse_global_noft": "no", "inhouse_anat_noft": "no", "inhouse_lesion_noft": "no",
              "inhouse_global_ft": "yes", "inhouse_anat_ft": "yes", "inhouse_lesion_ft": "yes",
              "symbolic_ctrate_noft_full_ofix": "no", "symbolic_prompt_fixed_s_ofix": "no", "symbolic_lora_fixed_ofix": "yes"}


def group(key: str, g: str) -> str:
    if g == "baseline":
        return "concurrent" if key in C.CONCURRENT else "earlier"
    return {"symbolic": "text"}.get(g, g)


def ft(ds: str, key: str) -> str | None:
    return FT_INHOUSE.get(key, "--") if ds == "inhouse" else None


def systems(ds: str, main: bool = True) -> list[dict]:
    """Rows in paper order: [{key, name, group, ds, ft}]. main=True leaves out the appendix-only systems."""
    order = {k: i for i, k in enumerate(NAMES)}
    rows = [{"key": k, "name": NAMES.get(k, d), "group": group(k, g), "ds": ds} for k, d, g in
            C.systems(ds, ("baseline", "image", "symbolic"))]
    rows = [dict(r, ft=ft(ds, r["key"])) for r in rows if not (main and r["key"] in APPENDIX_ONLY)]
    return sorted(rows, key=lambda r: (list(GROUPS).index(r["group"]), order.get(r["key"], len(order))))


def published(ds: str) -> list[dict]:
    return [r for r in systems(ds) if r["group"] in PUBLISHED]


def scale_series() -> dict[str, list[tuple[str, int]]]:
    """CT-RATE training-size series {route: [(key, training pairs)]}; pairs parsed from the common.py names."""
    out = {}
    for route, g in (("image", "img_scale"), ("text", "sym_scale")):
        out[route] = [(k, int(re.search(r"(\d[\d,]*)", d.split(",", 1)[1]).group(1).replace(",", "")))
                      for k, d, _ in C.systems("ctrate", (g,))]
    return out
