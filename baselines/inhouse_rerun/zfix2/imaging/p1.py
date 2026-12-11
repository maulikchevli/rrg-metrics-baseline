"""Run a phase-1 zfix imaging runner UNCHANGED on the train cohort (jobs zfix2_img.smoke_tokens, tok.s<i>, sidecar_v*,
gate_tokens, gate_v*).

    <.venv python> p1.py extract_tokens [--cohort tokens]   -- --work W --derived D (--shard i/n | --smoke) [--gpu 0]
    <.venv python> p1.py gate_tokens                        -- --work W --derived D [--smoke] --stored-tokens <dir> ...
    <.venv python> p1.py build_sidecars --cohort sidecars   -- --work W --derived D --version v2|v3 --workers 24
    <.venv python> p1.py gate_sidecars  --cohort sidecars   -- --work W --derived D --version v2|v3 --zfix T

The runner (inhouse_rerun/zfix/imaging/<runner>.py) is imported and its main(args) called after z2img.patch_train()
redirected the shared phase-1 module zimg to the phase-2 layout (W2/D2 = <work|derived>/zfix2_img, tokens/train,
weights_v*/train, the phase-2 cohort and its coverage allowance). Everything else, i.e. what reaches the encoder (the
orient.fix_affine z fix with the table in INHOUSE_ZFIX_TABLE), the sidecar builder code, the gates and their
thresholds, is phase 1's. Guard: the table orient.py reads must be the one prep.py used (W2/prep.json), so a job started
with the test table (or none) stops before writing anything. Train-side env: train_env.TRAIN_ENV (orient,
vista_labels, zfix/seg/paths.py read it).
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z2img as Z2  # noqa: E402

RUNNERS = {"extract_tokens", "gate_tokens", "build_sidecars", "gate_sidecars"}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        raise SystemExit(__doc__)
    i = argv.index("--")
    head, rest = argv[:i], argv[i + 1:]
    runner = head[0]
    kind = head[head.index("--cohort") + 1] if "--cohort" in head else "tokens"
    if runner not in RUNNERS:
        raise SystemExit(f"unknown runner {runner} (one of {sorted(RUNNERS)})")
    work = rest[rest.index("--work") + 1]
    if str(Z2.EB) not in sys.path:
        sys.path.insert(0, str(Z2.EB))
    from inhouse_rerun import orient
    prep = Z2.read_json(Z2.wdir(work) / "prep.json") or {}
    if not prep.get("ok") or str(Path(prep["zfix"])) != str(orient.TABLE) or Z2.sha256(orient.TABLE) != prep["zfix_sha256"]:
        print(f"[zfix2_img.p1] orientation table {orient.TABLE} is not the one prep.py used ({prep.get('zfix')}, sha "
              f"{str(prep.get('zfix_sha256'))[:12]}): export train_env.TRAIN_ENV / re-run zfix2_img.prep", flush=True)
        return 2
    Z = Z2.patch_train(Z2.phase1(), work, kind)
    mod = importlib.import_module(runner)
    assert Path(mod.__file__).resolve().parent == Z2.P1 and mod.Z is Z, (mod.__file__, "phase-1 runner with patched zimg")
    print(f"[zfix2_img.p1] {runner} (phase 1, unchanged) on the train cohort ({kind}: {Z.N_COHORT} volumes; table "
          f"{orient.TABLE}) {' '.join(rest)}", flush=True)
    return mod.main(rest)


if __name__ == "__main__":
    sys.exit(main())
