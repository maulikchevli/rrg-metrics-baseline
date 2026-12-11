"""Train-cohort entry point of the phase-1 VISTA re-run inhouse_rerun/vista_zfix.py (imported, never modified): same
sub-commands (plan / seg --shard i/n / sanity / status, --check / --status), same bundle, shim, validation and gate.

vista_zfix.py reads its cohort from the environment at import (the job exports common.VISTA_ENV): VISTA_ZFIX_MANIFEST
(MANIFEST_TRAIN, 3,038), INHOUSE_ZFIX_TABLE (train table), VISTA_ORIG_DIR (original train labels
/workspace/data/vista_multilabels/inhouse_train), VISTA_ZFIX_DIR (re-segmented train labels .../inhouse_train_zfix),
VISTA_ZFIX_INDEX / VISTA_ZFIX_WORK (runs/.../vista_zfix_train/), VISTA_ZFIX_STAGE (.../inhouse_train_zfix_stage; also its
default for that ZFIX_DIR). No cohort-size constant. One function reads a TEST-cohort file with no override and is
replaced here:
  header_codes(idx)  phase 1: orientation/vista_content_table.tsv next to the table = the TEST content table (train
                     accnrs are not in it, so phase 1 would fall back to reading each NIfTI header: correct but serial);
                     here: the train table's content table (common.content_for), the phase-1 function for any accnr
                     missing there. Used only for sanity.json's by_header_flip breakdown (not a criterion).
Refuses to start unless the env is the train env (common.require_train_env).

    <VISTA venv python> vista_train.py plan|seg|sanity|status ...      (exactly vista_zfix.py's CLI)
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IM = HERE.parents[1]                                    # inhouse_rerun (vista_zfix.py imports orient / vista_labels
EB = IM.parent                                          # as top-level modules from there)
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]
if str(EB) not in sys.path:
    sys.path.append(str(EB))
from inhouse_rerun.zfix2.seg import common as C  # noqa: E402

C.require_train_env(C.VISTA_KEYS, C.VISTA_ENV)          # before vista_zfix / orient / vista_labels read the env

sys.path.insert(0, str(IM))
import vista_zfix as VZ  # noqa: E402

_phase1_header_codes = VZ.header_codes


def header_codes(idx):
    codes = C.header_codes(VZ.orient.TABLE)
    out = {acc: codes[acc] for acc in idx if codes.get(acc)}
    rest = {acc: r for acc, r in idx.items() if acc not in out}
    if rest:
        p1 = _phase1_header_codes(rest)
        out.update({acc: p1.get(acc, "?") for acc in rest})
    return out


VZ.header_codes = header_codes

if __name__ == "__main__":
    sys.exit(VZ.main())
