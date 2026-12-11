"""Shared loaders for the story checks. Read-only on every existing file; outputs go under story_checks/<exp>/.

Systems = every row of the current lead tables (combine_out/tables.tex) plus the two CT-RATE training-size series.
Report texts are loaded exactly as ci/scores/loc/score_loc.py loads them (same study keys, same first-volume rule),
so location numbers reproduce the tables. Per-study labels: CT-RATE RadBERT-18 per_scan files (lowest-recon dedup,
as ci_bootstrap / ci_crg), chunk-union labels for the symbolic prompt / LoRA as in the lead table; in-house RATE-87.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path("/workspace/code")
OUT = REPO / "evaluation/story_checks"
SRC_CI = Path("/workspace/code/runs/ci")
SRC_PS = SRC_CI / "per_scan"
SCORES = REPO / "evaluation/scores"
OFIX = REPO / "runs/symbolic_ofix"
INHOUSE_ROOT = Path("/workspace/code/shared/segmentation_inhouse")
SEED, B = 20261007, 1000
csv.field_size_limit(10 ** 9)
for p in (SCORES / "loc", SRC_CI / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

IMG_SCALE = REPO / "runs/eval_anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion_scaleN{}_fullval.jsonl"

# key, display, group. Groups: baseline | image | symbolic | img_scale | sym_scale | control
CT_SYSTEMS = [
    ("ct_chat", "CT-CHAT", "baseline"), ("merlin", "Merlin", "baseline"), ("radagent", "RadAgent", "baseline"),
    ("nvreason_ct", "NV-Reason-CT", "baseline"), ("medgemma15_4b", "MedGemma 1.5 4B", "baseline"),
    ("astra", "Astra", "baseline"), ("clinfusion_8b", "ClinFusion-8B", "baseline"), ("medarc", "MedARC (4B)", "baseline"),
    ("reg2rg_authors", "Reg2RG", "baseline"), ("adaragct_8b", "AdaRAG-CT (8B)", "baseline"),
    ("ker_vljepa_3b", "Ker-VLJEPA-3B", "baseline"),
    ("perceiver", "Perceiver (K=1728)", "image"), ("medarc_anatomical", "MedARC anatomical", "image"),
    ("medarc_lesion_v3", "MedARC lesion v3", "image"),
    ("sym_raw_ofix", "raw (template)", "symbolic"), ("sym_prompt_2b_ofix", "prompt (2B)", "symbolic"),
    ("sym_lora2b_clf_n22914_ofix", "lora2b (+clf, full SFT)", "symbolic"),
    ("img_n736", "image v3, 736 pairs", "img_scale"), ("img_n2884", "image v3, 2,884", "img_scale"),
    ("img_n6000", "image v3, 6,000", "img_scale"), ("img_n12000", "image v3, 12,000", "img_scale"),
    ("img_full", "image v3, 23,985 (full)", "img_scale"),
    ("sym_lora2b_clf_ofix", "sym. LoRA, 736 pairs", "sym_scale"), ("sym_lora2b_clf_n2884_ofix", "sym. LoRA, 2,884", "sym_scale"),
    ("sym_lora2b_clf_n6000_ofix", "sym. LoRA, 6,000", "sym_scale"),
    ("sym_lora2b_clf_n12000_ofix", "sym. LoRA, 12,000", "sym_scale"),
    ("sym_full", "sym. LoRA, 22,914 (full)", "sym_scale"),
]
ALIAS = {"img_full": "medarc_lesion_v3", "sym_full": "sym_lora2b_clf_n22914_ofix"}   # same reports, scaling rows
INHOUSE_SYSTEMS = [
    ("inhouse_ct_chat", "CT-CHAT", "baseline"), ("inhouse_merlin", "Merlin", "baseline"),
    ("inhouse_nvreason", "NV-Reason-CT", "baseline"), ("inhouse_astra", "Astra", "baseline"),
    ("inhouse_medarc", "MedARC (4B)", "baseline"), ("inhouse_ker_vljepa", "Ker-VLJEPA-3B", "baseline"),
    ("inhouse_global_noft", "Global (Perceiver) no-FT", "image"), ("inhouse_global_ft", "Global (Perceiver) FT", "image"),
    ("inhouse_anat_noft", "Anatomical (MedARC) no-FT", "image"), ("inhouse_anat_ft", "Anatomical (MedARC) FT", "image"),
    ("inhouse_lesion_noft", "Lesion v3 (MedARC) no-FT", "image"), ("inhouse_lesion_ft", "Lesion v3 (MedARC) FT", "image"),
    ("symbolic_raw_fixed_ofix", "raw-fixed (template)", "symbolic"),
    ("symbolic_ctrate_noft_full_ofix", "lora (CT-RATE transfer, EN out)", "symbolic"),
    ("symbolic_prompt_fixed_s_ofix", "prompt-fixed (2B, sampled)", "symbolic"),
    ("symbolic_lora_fixed_ofix", "lora-fixed (2B FT)", "symbolic"),
]
CONCURRENT = {"astra", "nvreason_ct", "inhouse_astra", "inhouse_nvreason"}
# 2026-10-12 baseline fix (runs/external_baselines/rerun_fix): CT-RATE NV-Reason-CT re-run with correctly oriented
# inputs, CT-CHAT re-run without the second HU intercept, Ker-VLJEPA-3B at 224 px (as trained). These keys read the
# re-runs (reports, RadBERT labels, CT-FineBench); the in-house rows are unchanged.
EB_RUNS = REPO / "runs/external_baselines"
FIXED_CT = {"nvreason_ct": "nvreason_ct_fix", "ct_chat": "ct_chat_fix", "ker_vljepa_3b": "ker_vljepa_3b_size224"}
FIXED_CT_SCORES = {"nvreason_ct": "fix1012", "ct_chat": "fix1012", "ker_vljepa_3b": "fix1012_jepact"}
FIXED_CTFB = {k: (EB_RUNS / f"ci/ctfb_{FIXED_CT_SCORES[k]}/bootstrap", v) for k, v in FIXED_CT.items()}
# in-house Ker-VLJEPA-3B (224 px, reoriented to L,P,S): reports and score dir/slug of score_inhouse_arms.py
FIXED_INHOUSE = {"inhouse_ker_vljepa": ("ker_vljepa_3b_size224", "inhouse_fix1012_jepa_inhouse")}
# In-house imaging-token arms re-run on correctly oriented tokens (image_route/inhouse). No-FT re-runs are final
# (vlm-rrg-68, 2026-10-11 ~16:00 UTC). The 4-epoch FT re-runs (*_ft_imgfix) loop and are NOT used; the FT arms are
# retrained with the 12-epoch recipe (*_ft12_imgfix): set FT12_FINAL = True when vlm-rrg-68 confirms them. Until then the
# FT image rows stay on the original (mirrored-token) runs.
FT12_FINAL = True          # vlm-rrg-68, 2026-10-11 ~21:50 UTC: 12-epoch FT re-runs final
IMGFIX = {f"inhouse_{a}_noft": f"{a}_noft_imgfix" for a in ("global", "anat", "lesion")}
if FT12_FINAL:
    IMGFIX.update({f"inhouse_{a}_ft": f"{a}_ft12_imgfix" for a in ("global", "anat", "lesion")})
IMGFIX_REPORTS = INHOUSE_ROOT / "rate_de/arms"
IMGFIX_CI = REPO / "image_route/inhouse/ci_inhouse"


def imgfix_ready() -> bool:
    return all((IMGFIX_REPORTS / f"{v}.csv").exists() and (IMGFIX_CI / v / f"per_scan/inhouse_{v}_rate87.json").exists()
               for v in IMGFIX.values())


USE_IMGFIX = imgfix_ready()
INHOUSE_IMG_NOTE = ((" In-house image rows: re-run on correctly oriented tokens (runs/imaging\\_ofix, *\\_imgfix)." if FT12_FINAL
                 else " In-house image rows: no-FT re-run on correctly oriented tokens (*\\_imgfix); FT rows still the "
                      "pre-fix (mirrored-token) runs (12-epoch FT re-run pending).") if USE_IMGFIX
                else " In-house image rows: pre-fix (mirrored-token) runs as in tables.tex.")
NET_DEF = (r"NET\% $=100\cdot($score$-$null$)/($max$-$null$)$: the share of the headroom above the system's own null that "
           r"it reaches (chance-corrected, comparable across systems with different nulls; max $=100$, CRG $=1$; the "
           r"subtractive score$-$null is in the JSON)")
CONTROL = "control row"          # another study's reference scored as the report (one per cohort)
NULL = "per-system null"         # a system's own reports scored against other studies' references


def study_key(v: str) -> str:
    v = v.replace(".nii.gz", "")
    return re.sub(r"_\d+$", "", v) if v.startswith("valid_") else v


def _csv_preds(path, kcol):
    return {study_key(r[kcol]): r["generated_report"] or "" for r in csv.DictReader(open(path, newline=""))}


def _jsonl_preds(path):
    out = {}
    for line in open(path):
        if line.strip():
            d = json.loads(line)
            out.setdefault(study_key(d["volume_name"]), d.get("prediction") or "")
    return out


# ------------------------------------------------------------------ reports
@lru_cache(None)
def reports(ds: str) -> tuple[dict, dict]:
    """-> (reference {study: text}, {system key: {study: text}}) for ds in ('ctrate', 'inhouse')."""
    import score_loc as SL
    if ds == "ctrate":
        ref = SL.ctrate_reference()
        have = {n: p for n, _, _, p in SL.ctrate_arms()}
        out = {}
        for k, _, g in CT_SYSTEMS:
            if k in ALIAS:
                continue
            if k in FIXED_CT:
                out[k] = _csv_preds(EB_RUNS / "ctrate" / FIXED_CT[k] / "reports.csv", "VolumeName")
            elif k in have:
                out[k] = have[k]
            elif k.startswith("img_n"):
                out[k] = _jsonl_preds(str(IMG_SCALE).format(k[5:]))
            elif k.endswith("_ofix"):
                out[k] = _csv_preds(OFIX / "reports/ctrate" / f"{k}.csv", "VolumeName")
        for a, b in ALIAS.items():
            out[a] = out[b]
    else:
        ref = SL.inhouse_reference()
        have = {n: p for n, _, _, p in SL.inhouse_arms()}
        out = {}
        for k, _, g in INHOUSE_SYSTEMS:
            if k in FIXED_INHOUSE:
                out[k] = _csv_preds(INHOUSE_ROOT / f"rate_de/arms/{FIXED_INHOUSE[k][0]}.csv", "accnr")
            elif USE_IMGFIX and k in IMGFIX:
                out[k] = _csv_preds(IMGFIX_REPORTS / f"{IMGFIX[k]}.csv", "accnr")
            else:
                out[k] = have[k] if k in have else _csv_preds(OFIX / "reports/inhouse" / f"{k}.csv", "accnr")
    return ref, out


def systems(ds: str, groups=None):
    S = CT_SYSTEMS if ds == "ctrate" else INHOUSE_SYSTEMS
    if ds == "inhouse" and not FT12_FINAL:      # in-house FT image arms: pre-fix only, support no claim -> not shown
        S = [s for s in S if not (s[2] == "image" and s[0].endswith("_ft"))]
    return [s for s in S if groups is None or s[2] in groups]


def display(ds: str, key: str) -> str:
    return {k: d for k, d, _ in (CT_SYSTEMS if ds == "ctrate" else INHOUSE_SYSTEMS)}.get(key, key)


def chance_pairing(keys: list[str]) -> dict[str, str]:
    """score_loc.py's control-row pairing: study -> the study whose reference stands in as its report."""
    keys = sorted(keys)
    perm = np.random.default_rng(SEED).permutation(len(keys))
    return {keys[perm[i]]: keys[perm[(i + 1) % len(keys)]] for i in range(len(keys))}


def derangements(n: int, K: int, seed: int = SEED) -> np.ndarray:
    """K random derangements of range(n) (rejection sampling) -> (K, n): study i is paired with study d[k, i]."""
    rng = np.random.default_rng(seed)
    out = np.empty((K, n), dtype=np.int64)
    ar = np.arange(n)
    for k in range(K):
        p = rng.permutation(n)
        while (p == ar).any():
            p = rng.permutation(n)
        out[k] = p
    return out


# ------------------------------------------------------------------ bootstrap (patient level since 2026-12-02)
# Every CI is a patient-level bootstrap: draw the cohort's patients with replacement (B = 1000, seed 20261007, patients
# in sorted order); each drawn patient brings all of their studies; the metric is computed on that resample. Paired
# comparisons use the same draws for both systems (the same study keys -> the same weights). Study -> patient:
#   CT-RATE   valid_123_a (study; volume valid_123_a_1.nii.gz) -> valid_123   (1,564 test studies, 1,304 patients)
#   in-house  accnr -> PatientID of the patients_test.csv                   (2,953 test CTs, 2,064 patients)
# The study-level draw (rng.integers(0, n, (B, n))) is retired: boot_idx without keys raises.
INHOUSE_PATIENTS = Path("/workspace/code/shared/segmentation_inhouse/symbolic/data/patients_test.csv")
_CT_PAT = re.compile(r"^((?:valid|train)_\d+)_[A-Za-z]+$")


@lru_cache(None)
def _inhouse_patients() -> dict:
    """accnr -> PatientID (columns accnr, PatientID of patients_test.csv; the label columns are not read)"""
    with open(INHOUSE_PATIENTS, newline="") as f:
        r = csv.reader(f)
        head = next(r)
        ia, ip = head.index("accnr"), head.index("PatientID")
        return {row[ia]: row[ip] for row in r}


def patient_of(key: str) -> str:
    """study (or CT-RATE volume) key -> patient id"""
    k = str(key)
    if k.startswith(("valid_", "train_")):
        m = _CT_PAT.match(study_key(k))
        if not m:
            raise ValueError(f"not a CT-RATE study/volume key: {key!r}")
        return m.group(1)
    p = _inhouse_patients().get(k)
    if p is None:
        raise KeyError(f"in-house study {k!r} has no patient in {INHOUSE_PATIENTS}")
    return "ih:" + p


@lru_cache(64)
def _boot_weights(keys: tuple, b: int, seed: int) -> np.ndarray:
    if len(set(keys)) != len(keys):
        raise ValueError("boot_weights: study keys must be unique")
    pats = [patient_of(k) for k in keys]
    uniq = sorted(set(pats))
    pos = {p: i for i, p in enumerate(uniq)}
    col = np.array([pos[p] for p in pats], dtype=np.int64)
    draws = np.random.default_rng(seed).integers(0, len(uniq), size=(b, len(uniq)))
    mult = np.stack([np.bincount(d, minlength=len(uniq)) for d in draws]).astype(float)     # (B, patients)
    W = mult[:, col]                                                                          # (B, studies)
    W.setflags(write=False)
    return W


def boot_weights(keys, b: int = B, seed: int = SEED) -> np.ndarray:
    """(B, n) multiplicity of each study (in the order of `keys`) in each patient-level resample. A sum over a resample
    is W @ x; a resample's study count is W.sum(1) (it varies: a patient brings all of their studies)."""
    return _boot_weights(tuple(str(k) for k in keys), b, seed)


def n_patients(keys) -> int:
    return len({patient_of(k) for k in keys})


def bsum(W: np.ndarray, x) -> np.ndarray:
    """per-resample sums: x (n, ...) -> (B, ...); equals x[idx].sum(1) of the old index form"""
    return np.tensordot(W, np.asarray(x, float), axes=(1, 0))


def bmean(W: np.ndarray, x) -> np.ndarray:
    """per-resample means over the resampled studies: x (n, ...) -> (B, ...)"""
    s = bsum(W, x)
    return s / W.sum(1).reshape((-1,) + (1,) * (s.ndim - 1))


def boot_idx(n: int, keys=None, b: int = B, seed: int = SEED) -> list:
    """patient-level resamples as a list of B index arrays (ragged: a resample's length varies). Prefer boot_weights
    for sums. Without keys this raises: the study-level draw is retired (2026-12-02)."""
    if keys is None:
        raise TypeError("boot_idx(n) without study keys: the study-level bootstrap is retired; pass keys= (patient level)")
    keys = list(keys)
    if len(keys) != n:
        raise ValueError(f"boot_idx: n={n} but {len(keys)} keys")
    W = boot_weights(keys, b, seed).astype(np.int64)
    ar = np.arange(n)
    return [np.repeat(ar, w) for w in W]


def ci(arr) -> tuple[float, float]:
    a = np.asarray(arr, float)
    a = a[~np.isnan(a)]
    return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))) if a.size else (float("nan"), float("nan"))


# ------------------------------------------------------------------ labels
CT_LABEL_FILES = {
    "ct_chat": SRC_PS / "ct_chat_radbert.json", "merlin": SRC_PS / "merlin_radbert.json",
    "radagent": SRC_PS / "radagent_radbert.json", "nvreason_ct": SRC_PS / "nvreason_ct_radbert.json",
    "medgemma15_4b": SCORES / "ci_newarms/per_scan/medgemma15_4b_radbert.json",
    "astra": SCORES / "ci_newarms/per_scan/astra_radbert.json",
    "clinfusion_8b": SCORES / "ci_clinfusion/per_scan/clinfusion_8b_radbert.json",
    "medarc": SCORES / "ci_medarc/per_scan/medarc_radbert.json",
    "reg2rg_authors": SCORES / "ci_newarms/per_scan/reg2rg_authors_radbert.json",
    "adaragct_8b": SCORES / "ci_adaragct/per_scan/adaragct_8b_radbert.json",
    "perceiver": SRC_PS / "perceiver_radbert.json", "medarc_anatomical": SRC_PS / "medarc_anatomical_radbert.json",
    "medarc_lesion_v3": SRC_PS / "medarc_lesion_v3_radbert.json",
    "sym_raw_ofix": OFIX / "ci/sym_raw_ofix/per_scan/sym_raw_ofix_radbert.json",
    # the lead table labels these two chunk-union (score_chunk_arms.py)
    "sym_prompt_2b_ofix": OFIX / "ci/sym_prompt_2b_ofix/per_scan_chunk/sym_prompt_2b_ofix_radbert.json",
    "sym_lora2b_clf_n22914_ofix": OFIX / "ci/sym_lora2b_clf_n22914_ofix/per_scan_chunk/sym_lora2b_clf_n22914_ofix_radbert.json",
    # scaling rows: the scaling slide uses truncated labels for every size
    "sym_lora2b_clf_ofix": OFIX / "ci/sym_lora2b_clf_ofix/per_scan/sym_lora2b_clf_ofix_radbert.json",
    "sym_lora2b_clf_n2884_ofix": OFIX / "ci/sym_lora2b_clf_n2884_ofix/per_scan/sym_lora2b_clf_n2884_ofix_radbert.json",
    "sym_lora2b_clf_n6000_ofix": OFIX / "ci/sym_lora2b_clf_n6000_ofix/per_scan/sym_lora2b_clf_n6000_ofix_radbert.json",
    "sym_lora2b_clf_n12000_ofix": OFIX / "ci/sym_lora2b_clf_n12000_ofix/per_scan/sym_lora2b_clf_n12000_ofix_radbert.json",
    "sym_full": OFIX / "ci/sym_lora2b_clf_n22914_ofix/per_scan/sym_lora2b_clf_n22914_ofix_radbert.json",
    "img_full": SRC_PS / "medarc_lesion_v3_radbert.json",
}
CT_LABEL_FILES.update({k: SCORES / f"ci_{FIXED_CT_SCORES[k]}/per_scan/{v}_radbert.json" for k, v in FIXED_CT.items()})
INHOUSE_LABEL_FILES = {k: SRC_PS / f"{k}_rate87.json" for k, _, g in INHOUSE_SYSTEMS if g != "symbolic"}
INHOUSE_LABEL_FILES.update({"inhouse_astra": SCORES / "inhouse_baselines/per_scan/inhouse_astra_rate87.json",
                        "inhouse_medarc": SCORES / "inhouse_baselines/per_scan/inhouse_medarc_rate87.json"})
INHOUSE_LABEL_FILES.update({k: OFIX / f"ci_inhouse/{k}/per_scan/inhouse_{k}_rate87.json" for k, _, g in INHOUSE_SYSTEMS if g == "symbolic"})
INHOUSE_LABEL_FILES.update({k: SCORES / f"{d}/per_scan/inhouse_{a}_rate87.json" for k, (a, d) in FIXED_INHOUSE.items()})
if USE_IMGFIX:
    INHOUSE_LABEL_FILES.update({k: IMGFIX_CI / v / f"per_scan/inhouse_{v}_rate87.json" for k, v in IMGFIX.items()})
IMG_SCALE_METRICS = REPO / "runs/eval_anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion_scaleN{}_fullval_metrics.json"


@lru_cache(None)
def labels(ds: str, key: str):
    """-> (label names, studies, y_pred (S, C), y_true (S, C)) or None if no per-study labels exist."""
    p = (CT_LABEL_FILES if ds == "ctrate" else INHOUSE_LABEL_FILES).get(key)
    if p is None or not p.exists():
        return None
    d = json.loads(p.read_text())
    if ds == "ctrate":
        from ci_bootstrap import _dedup_lowest_recon
        ps = d["per_scan"]
        keep = _dedup_lowest_recon(ps["volume_names"])
        studies = [study_key(ps["volume_names"][i]) for i in keep]
        names = list(d["per_class"].keys())
        return names, studies, np.array(ps["y_pred"], np.int8)[keep], np.array(ps["y_true"], np.int8)[keep]
    return d["labels"], list(d["accnrs"]), np.array(d["y_pred"], np.int8), np.array(d["y_true"], np.int8)


def prf_counts(yp: np.ndarray, yt: np.ndarray):
    """per-class tp/fp/fn summed over rows -> arrays (C,)"""
    return ((yp == 1) & (yt == 1)).sum(0), ((yp == 1) & (yt == 0)).sum(0), ((yp == 0) & (yt == 1)).sum(0)


# ------------------------------------------------------------------ tex
def cell(point, lo=None, hi=None, nd=1, bold=False):
    if point is None or point != point:
        return "-"
    p = f"{point:.{nd}f}"
    p = rf"\textbf{{{p}}}" if bold else p
    if lo is None or lo != lo:
        return p
    return rf"\makecell{{{p}\\\tiny[{lo:.{nd}f},{hi:.{nd}f}]}}"


def tex_escape(s: str) -> str:
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")


def frame(title: str, cols: list[str], rows: list[str], note: str, height: str = "6.9cm", colspec: str | None = None) -> str:
    """One results frame in the style of tables.tex. rows: ready tabular lines (with \\\\) or ('group', label)."""
    n = len(cols)
    body = []
    for r in rows:
        if isinstance(r, tuple) and r[0] == "group":
            body.append(rf"\rowcolor{{accent!12}}\multicolumn{{{n}}}{{l}}{{\textbf{{{r[1]}}}}} \\")
        elif isinstance(r, tuple) and r[0] == "control":
            body.append(rf"\rowcolor{{gray!30}}\multicolumn{{{n}}}{{l}}{{\textbf{{{r[1]}}}}} \\")
        else:
            body.append(r)
    head = " & ".join(rf"\textcolor{{white}}{{\textbf{{{c}}}}}" for c in cols)
    return "\n".join([
        r"\begin{frame}[plain]", r"\vspace{-2pt}", r"\begin{center}\scriptsize",
        rf"\textbf{{\color{{accent}}{title}}}\par", r"\vspace{4pt}",
        rf"\adjustbox{{max width=\linewidth,max totalheight={height}}}{{%",
        r"{\rowcolors{2}{gray!8}{white}\renewcommand{\arraystretch}{1.0}",
        rf"\begin{{tabular}}{{{colspec or 'l ' + 'c ' * (n - 1)}}}", r"\toprule", rf"\rowcolor{{accent}}{head} \\",
        r"\midrule", *body, r"\bottomrule", r"\end{tabular}}}", r"\end{center}", r"\vspace{-4pt}",
        rf"{{\tiny\color{{muted}} {note}\par}}", r"\end{frame}", ""])


def write_frame(exp: str, tex: str, name: str = "frame.tex"):
    d = OUT / exp
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(tex)
