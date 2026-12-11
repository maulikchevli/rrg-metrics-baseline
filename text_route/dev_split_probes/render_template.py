#!/usr/bin/env python3
"""The template (text_route/pipeline/build_raw_loc.py --no-lobes, imported unchanged) with its THR replaced by the dev
thresholds at run time (same 18 keys). --thr stored renders with the stored THR (regression).

    <py> render_template.py --thr thresholds.json|stored --records DIR --out DIR
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "symbolic_loc"))
import build_raw_loc as B  # noqa: E402

argv = sys.argv[1:]
i = argv.index("--thr"); thr = argv[i + 1]; del argv[i:i + 2]
if thr != "stored":
    new = json.load(open(thr))
    if set(new) != set(B.THR):
        raise SystemExit(f"threshold keys differ: {sorted(set(new) ^ set(B.THR))}")
    for k in B.THR:
        B.THR[k] = float(new[k])
sys.argv = [B.__file__, "--no-lobes"] + argv
B.main()
