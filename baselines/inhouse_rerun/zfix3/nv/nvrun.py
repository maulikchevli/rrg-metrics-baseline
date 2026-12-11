"""Run a phase-1 / phase-2 runner UNCHANGED on the NV layout (jobs zfix3_nv.smoke_<arm>, gen_<arm>_noft,
merge_<arm>_noft, smoke_train_<arm>, train_<arm>, gen_<arm>_ft, merge_<arm>_ft).

    <.venv python> nvrun.py gen_noft --side test  -- --work W --derived D --arm A --batch-size 32 [--smoke]
    <.venv python> nvrun.py merge    --side test  -- --work W --derived D --arm A --out DIR --zfix T
    <.venv python> nvrun.py train_ft --side train -- --work W --derived D --arm A --variant bs8|bs2 [--smoke]
    <.venv python> nvrun.py gen_ft   --side test  -- --work W --derived D --arm A --batch-size 32 [--smoke]
    <.venv python> nvrun.py merge_ft --side test  -- --work W --derived D --arm A --out DIR --zfix T

gen_noft / merge: phase-1 zfix/imaging/{gen_noft,merge}.py after z3nv.patch_side(zimg, "test"): the NV eval twins
(W3/test/configs, written by phase-1 prep.py from runs/nvreason_ct_inhouse/configs/*_inhouse_eval_nvreason_ct.yaml), the
NV CT-RATE checkpoints (env.sh ARM_CKPT), infer.py of THIS repo (cwd = PYTHONPATH = repo, as run_arm.sh: the image_route/inhouse
copy predates the 864-d tokens), greedy, 512 new tokens, batch 32 -> 8 (job loop), the expected-volume check, the
token / sidecar status fingerprint and every merge check.
train_ft / gen_ft / merge_ft: phase-2 zfix2/imaging/{train_ft,gen_ft,merge_ft}.py after z3nv.patch_z2(z2img) (and the
train-side zimg patch for train_ft): the NV train twins (W3/train/configs), clean start, exact training-set check,
completion checks and training record; the FT generation on the NV test eval twin with the FT checkpoint (run_arm.sh
ftev); the merge with training provenance.
Guard: the orientation table orient.py reads must be the one prep used for that side (W3/<side>/prep.json), so a job
started with the wrong table stops before writing anything.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z3nv as N  # noqa: E402

if str(N.EB) not in sys.path:
    sys.path.insert(0, str(N.EB))

RUNNERS = {"gen_noft": ("p1", "test"), "merge": ("p1", "test"), "train_ft": ("p2", "train"),
           "gen_ft": ("p2", "test"), "merge_ft": ("p2", "test")}


def _load(name, where):
    d = N.P1 if where == "p1" else N.P2
    if name in sys.modules and Path(sys.modules[name].__file__).resolve().parent == d:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, d / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def main(argv=None, **kw):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        raise SystemExit(__doc__)
    i = argv.index("--")
    head, rest = argv[:i], argv[i + 1:]
    runner = head[0]
    if runner not in RUNNERS:
        raise SystemExit(f"unknown runner {runner} (one of {sorted(RUNNERS)})")
    where, side = RUNNERS[runner]
    if "--side" in head and head[head.index("--side") + 1] != side:
        raise SystemExit(f"{runner} runs on the {side} side")
    work = rest[rest.index("--work") + 1]
    from inhouse_rerun import orient
    prep = N.read_json(N.wdir(work, side) / "prep.json") or {}
    if not prep.get("ok") or str(Path(prep["zfix"])) != str(orient.TABLE) or N.sha256(orient.TABLE) != prep["zfix_sha256"]:
        print(f"[zfix3_nv.run] orientation table {orient.TABLE} is not the one prep used for the {side} side "
              f"({prep.get('zfix')}): wrong env for {runner}", flush=True)
        return 2
    Z = N.patch_side(N.phase1(), side, work, "tokens")
    if where == "p2":
        Z2 = N.patch_z2(N.phase2())
        if runner == "train_ft":
            N.patch_side(Z, "train", work, "tokens")        # TOKEN_MIN_BYTES, train cohort for ok_items
    mod = _load(runner, where)
    assert mod.__file__ and Path(mod.__file__).resolve().parent == (N.P1 if where == "p1" else N.P2)
    if where == "p1":
        assert mod.Z is Z
    else:
        assert mod.Z2 is Z2 and getattr(Z2, "_zfix3", False)
    print(f"[zfix3_nv.run] {runner} ({'phase 1' if where == 'p1' else 'phase 2'}, unchanged) on the NV {side} layout "
          f"(table {orient.TABLE}) {' '.join(rest)}", flush=True)
    return mod.main(rest, **kw)


if __name__ == "__main__":
    sys.exit(main())
