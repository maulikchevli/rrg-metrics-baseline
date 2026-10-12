"""The deck's measurement reviewer controls for scored CSV arms, with the deck's own code (combine_out/ci/
reviewer_controls/reviewer_controls.py: emission permutation null K=500, mask-geometry provenance; ci_fab.py: inv-num
against the reference report), written to <out_dir> only (the original outputs are never touched):

    python score_reviewer_controls.py <out_dir> <ci_dir> [<ci_dir> ...]     # ci_dir = runs/symbolic_ofix/ci/<arm>
    -> <out_dir>/{permutation_null,mask_provenance,fab_ci}.json, keyed by arm (emit/study = emit / 1,564 studies)

Mask-geometry reference = the orientation-fixed worksheets (runs/symbolic_ofix/ctrate/records_val_fixed); CT-RATE
sizes are the same as in the pre-fix worksheets.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
SRC_ROOT = Path("/workspace/code/runs/ci")
sys.path[:0] = [str(SRC_ROOT / "reviewer_controls"), str(SRC_ROOT / "scripts"), str(REPO)]
import ci_arms  # noqa: E402

OUT = Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
ARMS = [SimpleNamespace(name=d.name, display=d.name, group="symbolic_ofix", dataset="ct_rate", skip_measurement=False,
                        normalized_path=d / "normalized" / f"{d.name}.jsonl") for d in map(lambda p: Path(p).resolve(),
                                                                                         sys.argv[2:])]
ci_arms.ARMS[:] = ARMS                        # in memory only; both modules below loop over this list
ci_arms.PERSCAN_DIR, ci_arms.BOOTSTRAP_DIR = OUT / "per_scan", OUT
import reviewer_controls as RC  # noqa: E402
import ci_fab  # noqa: E402

RC.WORKSHEET_DIR = REPO / "runs" / "symbolic_ofix" / "ctrate" / "records_val_fixed"
(OUT / "permutation_null.json").write_text(json.dumps(RC.permutation_null(500), indent=2))
(OUT / "mask_provenance.json").write_text(json.dumps(RC.provenance(2.0, 1000), indent=2))
fab = {a.name: {"display": a.display, **ci_fab._bootstrap(ci_fab._per_scan_rates(a.normalized_path, 2.0), 1000, 20261007)}
       for a in ARMS}
(OUT / "fab_ci.json").write_text(json.dumps(fab, indent=2))
for a in ARMS:
    print(f"{a.name:30s} inv-num {fab[a.name]['point']:.1f}", flush=True)
