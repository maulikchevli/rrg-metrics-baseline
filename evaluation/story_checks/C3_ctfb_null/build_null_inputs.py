"""C3 inputs: the chance level of CT-FineBench (CT-RATE), as the per-system null of A2/A3/B1.

Per system: its own reports scored against other studies' CT-FineBench questions. Study i gets the system's report for
study d[i], where d = common.derangements(n, 100)[0] over the 1,564 sorted study keys (the first derangement of the
A2/B1 nulls). One derangement, because every CTFB call is an LLM judge call. The report texts are exactly those the
observed CTFB judged: each run's normalized JSONL, deduplicated to the lowest reconstruction per study as ci_ctfb does.
Missing reports stay empty, as in the observed runs. Control row: another study's reference (score_loc chance
pairing), as the control row of the other metrics.

Writes runs/external_baselines/ci/ctfb_null_fix1012/inputs/<key>__null.csv (+ control__chance.csv) and manifest.json
(observed per-study CTFB file per system). Judged by baselines/rerun_fix/ctfb_null.sh (GPU).
    python3 build_null_inputs.py
"""
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402

OUT = C.REPO / "runs/external_baselines/ci/ctfb_null_fix1012"
SRC_ROOT = C.SRC_CI
EBCI = C.REPO / "runs/external_baselines/ci"
# key -> (observed per-study CTFB file, the normalized JSONL that run judged)
SRC = {}
for k in ("merlin", "radagent", "perceiver", "medarc_anatomical", "medarc_lesion_v3"):
    SRC[k] = (SRC_ROOT / f"per_scan/{k}_ctfb.json", SRC_ROOT / f"normalized/{k}.jsonl")
for k in ("medgemma15_4b", "astra", "clinfusion_8b", "medarc", "reg2rg_authors", "adaragct_8b"):
    SRC[k] = (EBCI / f"ctfb/per_scan/{k}_ctfb.json", EBCI / f"ctfb/normalized/{k}.jsonl")
for k, v in C.FIXED_CT.items():                     # corrected re-runs + Ker-VLJEPA-3B
    d = C.FIXED_CTFB[k][0].parent
    SRC[k] = (d / f"per_scan/{v}_ctfb.json", d / f"normalized/{v}.jsonl")
for k in ("sym_raw_ofix", "sym_prompt_2b_ofix", "sym_lora2b_clf_n22914_ofix"):
    SRC[k] = (C.OFIX / f"ctfb/{k}/per_scan/{k}_ctfb.json", C.OFIX / f"ctfb/{k}/normalized/{k}.jsonl")


def stem(v):
    return v.replace(".nii.gz", "")


def study(v):
    return re.sub(r"_\d+$", "", stem(v))


def recon(v):
    m = re.search(r"_(\d+)$", stem(v))
    return int(m.group(1)) if m else 0


def lowest_recon(rows):
    """[(volume_name, prediction)] -> {study: (volume_name, prediction)} keeping the lowest reconstruction"""
    out = {}
    for v, p in rows:
        s = study(v)
        if s not in out or recon(v) < recon(out[s][0]):
            out[s] = (v, p)
    return out


def main():
    ref, _ = C.reports("ctrate")
    keys = sorted(ref)
    n = len(keys)
    d = C.derangements(n, 100)[0]
    pair = C.chance_pairing(keys)
    vol_of = {study(v.strip()): v.strip() for v in open(C.REPO / "external_baselines/ctrate_val_1564.txt") if v.strip()}
    assert set(vol_of) == set(keys), (len(vol_of), n)
    (OUT / "inputs").mkdir(parents=True, exist_ok=True)
    manifest = {"derangement": "common.derangements(1564, 100)[0] over sorted study keys", "systems": {}}
    order = [k for k, _, g in C.CT_SYSTEMS if g in ("baseline", "image", "symbolic")]
    assert set(order) == set(SRC), set(order) ^ set(SRC)
    for k in order:
        obs, norm = SRC[k]
        assert obs.exists() and norm.exists(), (k, obs, norm)
        rows = [(r["volume_name"], r.get("prediction") or "") for r in map(json.loads, open(norm)) if r.get("volume_name")]
        pred = {s: p for s, (_, p) in lowest_recon(rows).items()}
        f = OUT / "inputs" / f"{k}__null.csv"
        with open(f, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["VolumeName", "generated_report"])
            for i, s in enumerate(keys):
                w.writerow([vol_of[s], pred.get(keys[d[i]], "")])
        manifest["systems"][k] = {"display": C.display("ctrate", k), "observed": str(obs), "normalized": str(norm),
                                  "null_csv": str(f), "n_pred": len(pred),
                                  "n_nonempty": sum(1 for p in pred.values() if p.strip())}
        print(f"{k:28s} {len(pred):5d} studies ({manifest['systems'][k]['n_nonempty']} non-empty) -> {f.name}")
    f = OUT / "inputs" / "control__chance.csv"
    with open(f, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["VolumeName", "generated_report"])
        for s in keys:
            w.writerow([vol_of[s], ref[pair[s]]])
    manifest["control"] = str(f)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"control -> {f.name}; manifest -> {OUT / 'manifest.json'}")


if __name__ == "__main__":
    main()
