"""Train-cohort entry point of the phase-1 effusion / LUNA16 driver zfix/seg/seg_zfix.py (imported, never modified):
same sub-commands and flags (plan / smoke / shard / sanity / status, --check / --status), same recipe, runners, gates.

Everything cohort-specific in seg_zfix.py is read from the environment at import (the job exports common.SEG_ENV):
INHOUSE_ZFIX_TABLE (train table), VISTA_* (train VISTA index / dirs: smoke signature + sanity), ZFIX_SEG_WORK /
ZFIX_SEG_ROOT / IM_DERIVED (train work dir and mask root), ZFIX_SEG_SRC_MANIFEST (MANIFEST_TRAIN) and ZFIX_SEG_N (3,038;
seg_zfix.py's default 2953 is the test cohort). Two functions read a TEST-cohort file with no override and are replaced
here (monkeypatch of the imported module):
  header_codes()   phase 1: orientation/vista_content_table.tsv next to the table = the TEST content table (train accnrs
                   -> '' -> sanity.json by_header_flip all '?'); here: the train table's content table
                   (common.content_for(TRAIN_TABLE), written by train_table.py).
  smoke_volumes()  phase 1: pick.smoke_volumes(table) reads header codes from the same test content table (train: no
                   codes -> no odd-header volume, LPI/LPS preference lost); here: pick.smoke_volumes on a temporary view
                   dir {zfix.tsv -> the train table, vista_content_table.tsv -> its content table}, so pick's own rule
                   (flip_z=1 L,P,I preferring a '-' name, flip_z=0 L,P,S, one odd header code) runs on train codes.
The smoke's old-mask comparison uses the train manifest's mask_dir (/workspace/data/inhouse, the
Sept 2026 train run of the same runners). Refuses to start unless the env is the train env (common.require_train_env).

    <recipe.VPY> seg_train.py plan|smoke|shard|sanity|status ...      (exactly seg_zfix.py's CLI)
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EB = HERE.parents[2]
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]
if str(EB) not in sys.path:
    sys.path.append(str(EB))
from inhouse_rerun.zfix2.seg import common as C  # noqa: E402

C.require_train_env(C.SEG_KEYS, C.SEG_ENV)          # before any phase-1 import: they read the env at import time

from inhouse_rerun import orient  # noqa: E402
from inhouse_rerun import pick  # noqa: E402
from inhouse_rerun.zfix.seg import seg_zfix as S  # noqa: E402


def header_codes():
    return C.header_codes(orient.TABLE)


def smoke_volumes():
    with tempfile.TemporaryDirectory(prefix="zfix2_pick_") as d:
        os.symlink(orient.TABLE.resolve(), Path(d) / "zfix.tsv")
        ct = C.content_for(orient.TABLE)
        if ct.is_file():
            os.symlink(ct.resolve(), Path(d) / "vista_content_table.tsv")
        return pick.smoke_volumes(zfix=str(Path(d) / "zfix.tsv"), manifest=S.SRC_MANIFEST)


S.header_codes = header_codes
S.smoke_volumes = smoke_volumes

if __name__ == "__main__":
    sys.exit(S.main())
