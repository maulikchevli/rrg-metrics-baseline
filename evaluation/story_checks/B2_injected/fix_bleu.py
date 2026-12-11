"""B2: replace the BLEU-4 change with the corrected function (A0_audit/bleu_check.py: log(p) for p = 1 instead of -1e9).
The repo-function numbers stay in b2_injected.json as 'BLEU-4 (repo fn)'. Same reports, same bootstrap draws as run_b2.py."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "A0_audit"))
import common as C  # noqa: E402
from bleu_check import bleu_4_fixed  # noqa: E402

csv.field_size_limit(10 ** 9)
rows = list(csv.DictReader(open(HERE / "edited_reports.csv", newline="")))
res = json.loads((HERE / "b2_injected.json").read_text())
for e, v in res["edits"].items():
    rr = [r for r in rows if r["edit"] == e]
    if not rr:
        continue
    n = len(rr)
    x = np.array([100 * bleu_4_fixed(r["edited"], r["original"])[0] - 100 * bleu_4_fixed(r["original"], r["original"])[0] for r in rr])
    W = C.boot_weights([r["study"] for r in rr])       # patient level, = run_b2.py's draws for this edit
    if "BLEU-4 (repo fn)" not in v["delta"]:
        v["delta"]["BLEU-4 (repo fn)"] = v["delta"]["BLEU-4"]
    v["delta"]["BLEU-4"] = {"mean": float(x.mean()), "ci": C.ci((W @ x) / W.sum(1))}
    print(f"  {e:15s} BLEU-4 (fixed) {x.mean():+.1f}  [repo fn {v['delta']['BLEU-4 (repo fn)']['mean']:+.1f}]")
(HERE / "b2_injected.json").write_text(json.dumps(res, indent=1))
