"""Run a phase-1 zfix imaging runner UNCHANGED for the zfix2_mirror control (jobs zfix2_mirror.smoke_tokens, tok.s<i>,
gen_<arm>, merge_<arm>).

    <.venv python> p1m.py extract_tokens -- --work W --derived D (--shard i/n | --smoke) [--gpu 0]
    <.venv python> p1m.py gen_noft       -- --work W --derived D --arm global|lesion --batch-size 32
    <.venv python> p1m.py merge          -- --work W --derived D --arm global|lesion --out W_m/out/<stem> --zfix T

The runner (inhouse_rerun/zfix/imaging/<runner>.py) is imported and its main(args) called after zm.patch_mirror()
redirected the shared phase-1 module zimg to the mirror layout (W_m / D_m = <work|derived>/zfix2_mirror; phase-1
sidecars; mirror stems / twins / jsonl / records). extract_tokens additionally gets the ONE recipe change of this
control: extract_tokens.RAS_FROM_LPS = identity, so its _affine is orient.fix_affine(NPZ LPS affine, accnr) = the
original extractor's affine (LPS read as RAS: x/y mirrored, as the pre-imgfix tokens) with the z fix of the test table
(flip_z=1 scans upright). Everything else (encoder, preprocessing, provenance, stale guard, failure record, decoding,
merge checks) is phase 1's. A mode record (tokens/mode.json, smoke/tokens/mode.json) states the affine; zm.py
done-tokens requires it. Guard: the table orient.py reads must be the one prep.py used (W_m/prep.json).
"""
from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zm  # noqa: E402

RUNNERS = {"extract_tokens", "gen_noft", "merge"}


def main(argv=None, hook=None):
    """hook(module) is called right before module.main (tests: CPU stand-ins for the encoder / LLM)"""
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        raise SystemExit(__doc__)
    i = argv.index("--")
    head, rest = argv[:i], argv[i + 1:]
    runner = head[0]
    if runner not in RUNNERS:
        raise SystemExit(f"unknown runner {runner} (one of {sorted(RUNNERS)})")
    work = rest[rest.index("--work") + 1]
    if str(zm.EB) not in sys.path:
        sys.path.insert(0, str(zm.EB))
    from inhouse_rerun import orient
    prep = zm.read_json(zm.wdir(work) / "prep.json") or {}
    if not prep.get("ok") or str(Path(prep["zfix"])) != str(orient.TABLE) or zm.sha256(orient.TABLE) != prep["zfix_sha256"]:
        print(f"[zfix2_mirror.p1m] orientation table {orient.TABLE} is not the one prep.py used ({prep.get('zfix')}): "
              f"export the test env / re-run zfix2_mirror.prep", flush=True)
        return 2
    Z = zm.patch_mirror(zm.phase1())
    mod = importlib.import_module(runner)
    assert Path(mod.__file__).resolve().parent == zm.P1 and mod.Z is Z, (mod.__file__, "phase-1 runner with patched zimg")
    if runner == "extract_tokens":
        import numpy as np
        assert np.array_equal(mod.RAS_FROM_LPS, np.diag([-1.0, -1.0, 1.0, 1.0])), "phase-1 extractor changed"
        mod.RAS_FROM_LPS = np.array(zm.TOKEN_MODE["ras_from_lps"], dtype=np.float64)     # the mirror (module doc)
        smoke = "--smoke" in rest
        mf = zm.mode_file(work, smoke)
        old = zm.read_json(mf)
        if old is not None and old.get("ras_from_lps") != zm.TOKEN_MODE["ras_from_lps"]:
            raise SystemExit(f"{mf}: token dir made with another affine mode; move {zm.tokens_dir('<derived>', smoke)} away")
        zm.write_json(mf, {**zm.TOKEN_MODE, "time": time.strftime("%F %T"), "runner": str(mod.__file__)})
    print(f"[zfix2_mirror.p1m] {runner} (phase 1, unchanged{'; RAS_FROM_LPS = identity' if runner == 'extract_tokens' else ''}) "
          f"{' '.join(rest)}", flush=True)
    if hook is not None:
        hook(mod)
    rc = mod.main(rest)
    if runner == "merge" and "--check" not in rest:
        out = Path(rest[rest.index("--out") + 1])
        mp = out / "merge_check.json"
        mc = zm.read_json(mp)
        if mc is not None:
            arm = rest[rest.index("--arm") + 1]
            mc.update(control="image tokens mirrored x+y against the masks (zfix2_mirror)", token_mode=zm.TOKEN_MODE,
                      aligned_stem=zm.ARMS[arm]["aligned"])
            tmp = mp.with_name(f".{mp.name}.tmp")
            tmp.write_text(json.dumps(mc, indent=1, default=str))
            tmp.replace(mp)
    return rc


if __name__ == "__main__":
    sys.exit(main())
