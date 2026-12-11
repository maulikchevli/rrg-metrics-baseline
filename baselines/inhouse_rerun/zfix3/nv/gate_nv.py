"""Gates of the zfix3_nv component: the phase-1 gates (zfix/imaging/gate_tokens.py, gate_sidecars.py) run UNCHANGED on
the NV layout, with the NV token geometry swapped in, plus the stored NV lesion gate.

    <.venv python> gate_nv.py tokens   --side S -- --work W --derived D [--smoke] [--workers 16] [--zfix T]
    <.venv python> gate_nv.py sidecars --side S -- --work W --derived D --version v2|v3 [--smoke] [--zfix T]

tokens: phase-1 gate_tokens.main() (coverage, per flip_z stratum input / token / probe signatures with its thresholds:
  token and probe upright >= 95% per stratum and strata within 4 points, input >= 80%, laterality >= 95%, stored-token
  reproduction: 40 flip_z=0 scans cosine >= 0.99 vs the stored NV tokens, 40 flip_z=1 scans match the stored NV tokens
  z-reversed better than as stored in >= 95%; --smoke: every smoke scan upright by the majority of the 3 signatures and
  flip_z applied == table). What is NV-specific is only the geometry, swapped in here:
    * token grid: NV tokens are the C-order flatten of the (24, 24, 24) grid of the ImageLoader3D output, axes (S, P, L)
      after its transpose (0, 3, 2, 1): z = S = idx // 576 (larger = superior), x = L = idx % 24 (larger = patient's
      left). COLIPRI's is (R, A, S) with z = idx % 24.
    * token z-profile: mean over P and L per S row (24 x 864) vs templates/nv_ctrate_token_zprofile.npy;
    * probe: runs/nvreason_ct_inhouse/align_probe_nv.npz (CT-RATE organ probes on NV tokens, the stored gate's probe):
      lung z-centroid minus liver z-centroid (> 0 upright) and spleen x minus liver x (> 0: liver on the patient's right
      of the spleen; reported in the phase-1 column probe_liver_minus_spleen_x with the same sign meaning);
    * reproduction: flip_z=1 tokens compared with the stored ones reversed along S (axis 0 of the grid);
    * input signature: recorded by extract_nv.py against templates/nv_ctrate_input_bone_zprofile.npy.
sidecars: phase-1 gate_sidecars.main() (coverage vs ok tokens, lungs above liver per stratum >= 97% and strata within 3
  points, liver right of spleen >= 95%, and the stored check_align.py, here runs/nvreason_ct_inhouse/check_align.py
  --n 120: NV tokens vs these sidecars under 8 flips, >= 90% unflipped, AUC >= 0.93). The per-volume organ signature
  comes from sidecars_nv.py's status rows (NV grid, same sign meaning). For v3 (not smoke) also the stored
  runs/nvreason_ct_inhouse/check_lesion.py: lesion slots 61-63 must fire in about as many scans as in the CORRECTED
  COLIPRI v3 sidecars of the same scans (phase-1 zfix_img for test, phase-2 zfix2_img for train; same masks) and <= 2%
  of the non-empty lesion masks may leave no weight on the NV grid; its result is added to the gate JSON.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z3nv as N  # noqa: E402

if str(N.EB) not in sys.path:
    sys.path.insert(0, str(N.EB))

TOKEN_TEMPLATE = HERE / "templates" / "nv_ctrate_token_zprofile.npy"
_P = {}


def _probe():
    if not _P:
        P = dict(np.load(N.ALIGN_PROBE))
        org = list(P["organs"])
        P["_idx"] = {o: org.index(o) for o in ("left_lung", "right_lung", "liver", "spleen")}
        _P.update(P)
    return _P


def probe_signature(t):
    """t (13824, 864) NV tokens -> (lung z - liver z, spleen x - liver x) of the top-200 probe tokens; both > 0 upright"""
    P = _probe()
    sc = ((((t - P["pca_mean"]) @ P["pca_comp"].T) - P["mu"]) / P["sd"]) @ P["coef"].T + P["intercept"]
    idx = np.arange(N.TOKEN_SEQ)
    ZZ, X = idx // 576, idx % 24
    i = P["_idx"]
    top = {o: np.argsort(-sc[:, j])[:200] for o, j in i.items()}
    lung_z = (ZZ[top["left_lung"]].mean() + ZZ[top["right_lung"]].mean()) / 2
    return float(lung_z - ZZ[top["liver"]].mean()), float(X[top["spleen"]].mean() - X[top["liver"]].mean())


def zcorr(p, t):
    p = p - p.mean(0)
    t = t - t.mean(0)
    n = np.linalg.norm(p) * np.linalg.norm(t)
    return float((p * t).sum() / n) if n > 0 else 0.0


def token_signature(t, tmpl):
    """NV twin of phase-1 gate_tokens.token_signature (same keys, same sign meaning)"""
    prof = t.reshape(24, 24, 24, -1).mean(axis=(1, 2))
    dz, dx = probe_signature(t)
    return dict(tok_r_up=zcorr(prof, tmpl), tok_r_flip=zcorr(prof[::-1], tmpl), probe_dz=dz, probe_dx=dx)


def _one(args):
    acc, path, _colipri_template = args
    import gate_tokens as GT
    try:
        return acc, token_signature(GT.load_tokens(path), np.load(TOKEN_TEMPLATE)), None
    except Exception as e:  # noqa: BLE001
        return acc, None, f"{type(e).__name__}: {e}"


def _repro(args):
    acc, new_p, old_p, flip = args
    import gate_tokens as GT
    try:
        n, o = GT.load_tokens(new_p), GT.load_tokens(old_p)
        if not flip:
            return acc, flip, GT._cos(n, o), float(np.abs(n - o).max()), None
        o4 = o.reshape(24, 24, 24, -1)
        return acc, flip, GT._corr(n, o4[::-1].reshape(N.TOKEN_SEQ, -1)), GT._corr(n, o), None
    except Exception as e:  # noqa: BLE001
        return acc, flip, None, None, f"{type(e).__name__}: {e}"


def _load_p1(name):
    """a phase-1 runner module by path (registered under its own name, so its `import zimg` / `from extract_tokens
    import ...` resolve to phase 1)"""
    if name in sys.modules and Path(sys.modules[name].__file__).resolve().parent == N.P1:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, N.P1 / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def gate_tokens(side, rest):
    Z = N.patch_side(N.phase1(), side, rest[rest.index("--work") + 1], "tokens")
    GT = _load_p1("gate_tokens")
    assert GT.Z is Z
    GT.token_signature, GT._one, GT._repro = token_signature, _one, _repro
    GT._P.clear()
    return GT.main(rest)


def gate_sidecars(side, rest):
    work = rest[rest.index("--work") + 1]
    derived = rest[rest.index("--derived") + 1]
    version = rest[rest.index("--version") + 1]
    smoke = "--smoke" in rest
    Z = N.patch_side(N.phase1(), side, work, "sidecars")
    GS = _load_p1("gate_sidecars")
    assert GS.Z is Z
    rc = GS.main(rest + (["--python", sys.executable] if "--python" not in rest else []))
    if version != "v3" or smoke:
        return rc
    dest = Z.gate_json(work, version)
    j = Z.read_json(dest) or {}
    col = Path(derived) / N.COLIPRI_V3[side]
    col_rec = Path(work) / N.COLIPRI_V3[side].split("/")[0] / "sidecars" / "v3" / "status"
    man = N.sc_rec_dir(work, side, "v3") / "manifest.jsonl"
    cmd = [sys.executable, str(N.CHECK_LESION), "--nv-dir", str(Z.sidecar_dir(derived, "v3")), "--colipri-dir", str(col),
           "--manifest", str(man)]
    if os.environ.get("Z3NV_LESION_MIN_COUNT"):         # tests only: the stored default (20 scans per slot) needs a cohort
        cmd += ["--min-count", os.environ["Z3NV_LESION_MIN_COUNT"]]
    if not col.is_dir():
        p_rc, txt = 2, f"corrected COLIPRI v3 sidecars {col} missing"
    else:
        p = subprocess.run(cmd, capture_output=True, text=True)
        p_rc, txt = p.returncode, (p.stdout + p.stderr).strip()
    print(txt, flush=True)
    j["check_lesion"] = dict(cmd=" ".join(cmd), rc=p_rc, output=txt[-2000:])
    if p_rc != 0:
        j.setdefault("reasons", []).append(f"check_lesion.py failed (rc {p_rc}): {txt.splitlines()[-1] if txt else ''}")
        j["passed"] = False
    ins = dict(j.get("inputs") or {})
    for d in (col_rec,):
        if d.is_dir():
            ins.update({str(q): Z.sha256(q) for q in sorted(d.glob("*.tsv"))})
    if man.is_file():
        ins[str(man)] = Z.sha256(man)
    j["inputs"] = ins
    Z.write_json(dest, j)
    print(f"[zfix3_nv.gate_v3 {side}] check_lesion rc {p_rc} -> {'PASS' if j.get('passed') else 'FAIL'}", flush=True)
    return 0 if j.get("passed") else 1


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv or len(argv) < 3:
        raise SystemExit(__doc__)
    i = argv.index("--")
    head, rest = argv[:i], argv[i + 1:]
    what, side = head[0], head[head.index("--side") + 1]
    if "--work" not in rest:
        raise SystemExit("--work is required after --")
    from inhouse_rerun import orient
    prep = N.read_json(N.wdir(rest[rest.index("--work") + 1], side) / "prep.json") or {}
    if not prep.get("ok") or str(Path(prep["zfix"])) != str(orient.TABLE) or N.sha256(orient.TABLE) != prep["zfix_sha256"]:
        print(f"[zfix3_nv.gate] orientation table {orient.TABLE} is not the one prep used for side {side} "
              f"({prep.get('zfix')})", flush=True)
        return 2
    if "--zfix" not in rest:
        rest += ["--zfix", str(orient.TABLE)]
    os.environ.setdefault("INHOUSE_ZFIX_TABLE", str(orient.TABLE))
    if what == "tokens":
        return gate_tokens(side, rest)
    if what == "sidecars":
        return gate_sidecars(side, rest)
    raise SystemExit(f"unknown gate {what}")


if __name__ == "__main__":
    sys.exit(main())
