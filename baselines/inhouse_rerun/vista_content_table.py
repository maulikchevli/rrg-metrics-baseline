"""Per in-house test volume: which way raw k runs anatomically, read from its VISTA multilabel (organ positions follow the
tissue even when VISTA saw the scan upside down), next to the header's claim. CPU; readable from the development sandbox.
    python3 vista_content_table.py   -> runs/external_baselines/inhouse_rerun/orientation/vista_content_table.tsv
"""
import csv
import sys
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np

VISTA = Path("/workspace/data/vista_multilabels/inhouse_test")
OUT = Path(__file__).resolve().parents[2] / "runs/external_baselines/inhouse_rerun/orientation/vista_content_table.tsv"
IDS = {"liver": [1], "heart": [115], "trachea": [57], "upper": [28, 30], "lower": [29, 32], "lungs": [28, 29, 30, 31, 32]}


def one(acc):
    p = VISTA / acc / f"{acc}_trans.nii.gz"
    try:
        lab = nib.load(str(p))
        a = np.asarray(lab.dataobj)
        ml = float(np.prod(lab.header.get_zooms()[:3])) / 1000
        r = {"accnr": acc, "header": "".join(nib.aff2axcodes(lab.affine)), "nk": a.shape[2]}
        for n, ids in IDS.items():
            m = np.isin(a, ids)
            c = int(m.sum())
            r[f"{n}_ml"] = round(c * ml, 1)
            r[f"{n}_k"] = round(float(np.nonzero(m)[2].mean()), 1) if c else ""
        votes = []
        for lo, hi in (("liver", "trachea"), ("liver", "lungs"), ("heart", "trachea")):
            if r[f"{lo}_k"] != "" and r[f"{hi}_k"] != "":
                votes.append("S" if r[f"{hi}_k"] > r[f"{lo}_k"] else "I")
        r["content_votes"] = "".join(votes)
        r["content_k_toward"] = votes[0] if votes and len(set(votes)) == 1 else ("?" if votes else "")
        r["header_k_toward"] = r["header"][2]
        return r
    except Exception as e:  # noqa: BLE001
        return {"accnr": acc, "error": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    accs = sorted(p.name for p in VISTA.iterdir() if p.is_dir())
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as pool:
        rows = pool.map(one, accs, chunksize=8)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    print(Counter((r.get("header"), r.get("content_k_toward")) for r in rows))
    print(f"wrote {OUT} ({len(rows)} rows)")
