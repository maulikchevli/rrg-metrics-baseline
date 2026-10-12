"""SUMMARY.md for the symbolic_ofix run: every re-run arm next to the original (pre-fix) arm, point estimates.

    python summarize_ofix.py <ROOT>      (OFIX_NO_POST=1: skip post_ofix.sh)
Run by the orchestrator's final job, so it first runs post_ofix.sh (end-of-run fix-ups on the then idle GPUs).
"""
import json
import os
import subprocess
import sys

ROOT = sys.argv[1]
REPO = os.path.dirname(os.path.dirname(os.path.abspath(ROOT)))
SRC_ROOT = "/workspace/code/runs/ci/bootstrap"
LOC = f"{REPO}/evaluation/scores/loc/bootstrap/loc_ci.json"


def j(p):
    try:
        return json.load(open(p))
    except Exception:  # noqa: BLE001
        return {}


def pt(d, *ks, scale=1.0):
    for k in ks:
        d = d.get(k, {}) if isinstance(d, dict) else {}
    v = d.get("point") if isinstance(d, dict) else None
    return "-" if v is None or v != v else f"{v * scale:.1f}"


POST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "post_ofix.sh")
if os.path.exists(POST) and not os.environ.get("OFIX_NO_POST"):
    print(f"running {POST} (log: {ROOT}/logs/post_ofix.log)", flush=True)
    subprocess.run(["bash", POST])
loc = j(LOC)
CT = [("sym_raw_ofix", "sym_raw", "raw (template)"), ("sym_prompt_2b_ofix", "sym_prompt_2b", "prompt (2B)"),
      ("sym_lora2b_clf_n22914_ofix", "sym_lora2b_fullsft", "lora2b (+clf, full SFT, 22,914)"),
      ("sym_lora2b_clf_ofix", None, "lora2b (+clf, 736)"), ("sym_lora2b_clf_n2884_ofix", None, "lora2b n=2,884"),
      ("sym_lora2b_clf_n6000_ofix", None, "lora2b n=6,000"), ("sym_lora2b_clf_n12000_ofix", None, "lora2b n=12,000")]
cols = "| arm | version | mac-F1 | mic-F1 | ROUGE-L | CRG | mP | mF1 | CTFB | Lobe F1 | Side F1 | Seg F1 | Lobe F1\\|det |"
out = ["# symbolic_ofix — re-run on orientation-fixed worksheets: old vs fixed (point estimates)", "",
       "Old = the original arm in combine_out/ci (pre-fix worksheets); fixed = runs/symbolic_ofix. CIs in the per-arm JSONs.",
       "", "## CT-RATE", "", cols, "|" + "---|" * 13]


def ct_row(name, arm, old):
    if old:
        c, lx, mp, crg, ctfb = (j(f"{SRC_ROOT}/{f}.json").get(arm, {}) for f in
                                ("classification_ci", "lexical_ci", "mp_total_ci", "crg_ci", "ctfb_ci"))
        if arm == "sym_raw":   # old table scored this arm's CTFB on the pre-thr-fix dir; like-for-like: post_ofix.sh
            ctfb = j(f"{ROOT}/ctfb/sym_raw_old/bootstrap/ctfb_ci.json").get("sym_raw_old", ctfb)
    else:
        d = f"{ROOT}/ci/{arm}/bootstrap"
        c, lx, mp, crg = (j(f"{d}/{f}.json").get(arm, {}) for f in ("classification_ci", "lexical_ci", "mp_total_ci", "crg_ci"))
        ctfb = j(f"{ROOT}/ctfb/{arm}/bootstrap/ctfb_ci.json").get(arm, {})
    L = loc.get("ctrate", {}).get(arm, {})
    crgv = pt(crg, "crg", scale=100) if isinstance(crg.get("crg"), dict) else pt(crg, scale=100)
    return (f"| {name} | {'old' if old else 'fixed'} | {pt(c, 'macro_f1', scale=100)} | {pt(c, 'micro_f1', scale=100)} | "
            f"{pt(lx, 'rouge_l', scale=100)} | {crgv} | {pt(mp, 'mP')} | {pt(mp, 'mF1')} | {pt(ctfb, 'micro')} | "
            f"{pt(L, 'aware_lobe_F')} | {pt(L, 'aware_side_F')} | {pt(L, 'aware_seg_F')} | {pt(L, 'det_lobe_F')} |")


for new, old, name in CT:
    if old:
        out.append(ct_row(name, old, True))
    out.append(ct_row(name, new, False))
IH = [("symbolic_raw_fixed_ofix", "inhouse_sym_raw", "raw-fixed (template)"),
      ("symbolic_prompt_fixed_s_ofix", "inhouse_sym_prompt", "prompt-fixed (2B, sampled)"),
      ("symbolic_prompt_fixed_s_ck_ofix", None, "prompt-fixed (2B, +checklist)"),
      ("symbolic_lora_fixed_ofix", "inhouse_sym_lora", "lora-fixed (2B FT)"),
      ("symbolic_ctrate_noft_full_ofix", "inhouse_sym_lora_ctrate", "lora (CT-RATE transfer, EN out)")]
out += ["", "## In-house (German reference)", "",
        "| arm | version | RATE mac-F1 | RATE mic-F1 | CTFB | fab% | mask-rec | MAE | Lobe F1 | Side F1 | Lobe F1\\|det |", "|" + "---|" * 11]
for new, old, name in IH:
    for arm, d, tag, lk in ((old, SRC_ROOT, "old", old), (f"inhouse_{new}", f"{ROOT}/ci_inhouse/{new}/bootstrap", "fixed", new)):
        if arm is None:
            continue
        R, T, M = (j(f"{d}/{f}.json").get(arm, {}) for f in ("inhouse_rate87_ci", "inhouse_ctfb_ci", "inhouse_measurement_ci"))
        L = loc.get("inhouse", {}).get(lk, {})
        out.append(f"| {name} | {tag} | {pt(R, 'macro_f1', scale=100)} | {pt(R, 'micro_f1', scale=100)} | {pt(T, 'micro')} | "
                   f"{pt(M, 'fab_pct')} | {pt(M, 'mask_rec')} | {pt(M, 'MAE')} | {pt(L, 'aware_lobe_F')} | {pt(L, 'aware_side_F')} | "
                   f"{pt(L, 'det_lobe_F')} |")
st = j(f"{ROOT}/orchestrator_state.json")
bad = [n for n, v in st.items() if v.get("state") in ("failed", "skipped")]
out += ["", f"Jobs: {sum(v.get('state') == 'done' for v in st.values())} done, failed/skipped: {', '.join(bad) or 'none'}"]
open(f"{ROOT}/SUMMARY.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
