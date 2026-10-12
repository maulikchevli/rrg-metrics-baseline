"""Score arbitrary baseline CSVs (VolumeName,generated_report) with the user's CI scripts,
isolated in a scratch dir (ci_arms paths + arm list patched in memory only).

    python score_csv_arms.py <out_dir> name=path.csv [name=path.csv ...]
"""
import sys
from pathlib import Path

SRC_SCRIPTS = Path("/workspace/code/evaluation/scoring")
REPO = Path("/workspace/code")
sys.path.insert(0, str(SRC_SCRIPTS))
sys.path.insert(0, str(REPO))
OUT = Path(sys.argv[1]).resolve()

import ci_arms  # noqa: E402  (the scoring copy)

ci_arms.CI_CACHE = OUT
ci_arms.NORMALIZED_DIR = OUT / "normalized"
ci_arms.PERSCAN_DIR = OUT / "per_scan"
ci_arms.BOOTSTRAP_DIR = OUT / "bootstrap"
for d in (ci_arms.NORMALIZED_DIR, ci_arms.PERSCAN_DIR, ci_arms.BOOTSTRAP_DIR):
    d.mkdir(parents=True, exist_ok=True)
arms = []
for spec in sys.argv[2:]:
    name, path = spec.split("=", 1)
    arms.append(ci_arms.Arm(name, name, "baseline", Path(path).resolve(), "csv_baseline", ctfb_skip=True))
ci_arms.ARMS[:] = arms                 # in memory only
if hasattr(ci_arms, "INHOUSE_ARMS"):
    ci_arms.INHOUSE_ARMS[:] = []

import ci_normalize, ci_lexical, ci_rescore, ci_bootstrap, ci_mp_total, ci_crg  # noqa: E402,E401

for name, mod, argv in [("normalize", ci_normalize, []), ("lexical", ci_lexical, []),
                        ("rescore", ci_rescore, ["--device", "cpu"]), ("bootstrap", ci_bootstrap, []),
                        ("mp_total", ci_mp_total, []), ("crg", ci_crg, [])]:
    print(f"===== {name} =====", flush=True)
    sys.argv = [f"ci_{name}.py"] + argv
    mod.main()
print("===== all done =====", flush=True)
