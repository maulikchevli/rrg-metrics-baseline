#!/usr/bin/env python3
"""the measurement_benchmark/run_effusion_fast.py, unchanged except the in-house orientation fix (zfix/seg/patchrun.py, kind
"eff"). Same CLI as the original; run it with the original's interpreter (.venv_unified). Never from the sandbox on
in-house data (no GPU, no access)."""
import sys
from pathlib import Path

_here = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _here]     # no module of this dir shadows the runner's
sys.path.append(str(next(p for p in _here.parents if (p / "inhouse_rerun" / "jobspec.py").is_file())))
from inhouse_rerun.zfix.seg import patchrun  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(patchrun.run("eff", sys.argv[1:]))
