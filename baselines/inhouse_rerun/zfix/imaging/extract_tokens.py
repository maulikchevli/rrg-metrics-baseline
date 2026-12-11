"""In-house COLIPRI token extraction with the FULL orientation fix (jobs zfix_img.smoke_tokens, zfix_img.tok.s<i>).

Recipe = the stored imgfix extraction (image_route/inhouse/extract_ofix.py = image_route/inhouse/scripts/
extract_inhouse_colipri_embeddings.py with _affine -> diag(-1,-1,1,1) @ _affine, i.e. LPS -> RAS), run through the ORIGINAL
module's main() unchanged (NPZ read, tio.ScalarImage, preprocess_ct 192^3 / 2 mm, frozen ColipriEncoder under bf16
autocast, resume and output contract <accnr>.pt = {"tokens": (13824, 768) bf16}). The single change:

    _affine(z) = orient.fix_affine(diag(-1,-1,1,1) @ _affine_lps(z), accnr)

i.e. the x/y fix of imgfix plus the z fix of inhouse_rerun/orient.py (direction column 3 negated when zfix.tsv says
flip_z=1; for flip_z=0 the affine is exactly imgfix's). The accnr comes from the NpzFile being read (z.fid.name), so the
original main() needs no copy. NPZ axes = NIfTI axes (inhouse_seg/npz_or_dicom_to_nifti.py writes image[X,Y,Z] with the
NPZ direction unchanged), so the NIfTI-based table applies to the NPZ direction column 3.

Around main() (no change to what reaches the encoder):
  * provenance: per volume a line in <rec>/prov/<tag>.tsv (accnr, flip_z applied, table sha256, S-component sign of the
    corrected third axis, and the INPUT ORIENTATION SIGNATURE of the encoder input: correlation of its bone (>= 400 HU)
    z-profile with the CT-RATE template templates/ctrate_input_bone_zprofile.npy, unflipped vs z-flipped);
  * stale guard: before main() every existing token without a provenance line for the current table and flip_z is
    deleted (main() would otherwise skip it as done);
  * failure record: main() prints 'ERR <acc>' / 'MISSING npz <acc>' and goes on; those are captured (module-level print)
    into <rec>/failed/<tag>.tsv with the shard_failures.py rule (a volume failing in 2 completed runs is a recorded
    failure; CUDA OOM never counts);
  * status: <rec>/status/<tag>.tsv (accnr, ok|failed|missing, flip_z, table sha, size, mtime_ns, signature) for the
    done check (zimg.py done-tokens).
Exit: 0 every volume ok (or, for a shard, the rest are tolerated recorded failures <= max(1, 1%)); 1 volumes failed and
are not tolerated yet (the job re-runs once); 3 the table changed during the run.

    <.venv python> extract_tokens.py --work W --derived D (--shard i/n | --smoke) [--gpu 0]
    (PYTHONPATH = image_route/inhouse, INHOUSE_ZFIX_TABLE = the table; NPZ dir /workspace/data/inhouse/preprocessed)
"""
from __future__ import annotations

import argparse
import builtins
import importlib.util
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import zimg as Z  # noqa: E402

if str(Z.EB) not in sys.path:
    sys.path.insert(0, str(Z.EB))
from inhouse_rerun import orient  # noqa: E402

RAS_FROM_LPS = np.diag([-1.0, -1.0, 1.0, 1.0])
INPUT_TEMPLATE = HERE / "templates" / "ctrate_input_bone_zprofile.npy"
BONE_MIN = 0.4                      # >= 400 HU after preprocess_ct's [-1000, 1000] -> [-1, 1] map
PROV_COLS = ["accnr", "flip_z", "zfix_sha256", "axis3_S_sign", "input_r_up", "input_r_flip", "time", "pid"]


def bone_profile(vol):
    """(1, X, Y, Z) or (X, Y, Z) tensor in [-1, 1] -> fraction of bone voxels per z slice (numpy, len Z)"""
    import torch
    v = vol.reshape(-1, vol.shape[-3], vol.shape[-2], vol.shape[-1])[0] if vol.dim() == 4 else vol
    return (v >= BONE_MIN).to(torch.float32).mean(dim=(0, 1)).cpu().numpy()


def zcorr(p, t):
    p = np.asarray(p, float) - np.mean(p)
    t = np.asarray(t, float) - np.mean(t)
    n = np.linalg.norm(p) * np.linalg.norm(t)
    return float(p @ t / n) if n > 0 else 0.0


def input_signature(vol, template):
    """-> (r_up, r_flip): bone z-profile of the encoder input vs the CT-RATE template, as is and z-reversed. Upright
    (CT-RATE layout) iff r_up > r_flip; 597/600 held-out CT-RATE validation inputs are (templates/build_templates.py)."""
    p = bone_profile(vol)
    return zcorr(p, template), zcorr(p[::-1], template)


class Run:
    """State shared by the patched module functions during one main() call."""

    def __init__(self, rec_dir: Path, tag: str, template):
        self.rec, self.tag, self.template = rec_dir, tag, template
        self.zsha = Z.sha256(orient.TABLE)
        self.cur = None                     # accnr being processed
        self.fails = {}                     # accnr -> error text of this run
        self.prov_path = rec_dir / "prov" / f"{tag}.tsv"
        self.prov_path.parent.mkdir(parents=True, exist_ok=True)
        self.pending = {}                   # accnr -> provenance fields (affine stage) until the signature is known

    def write_prov(self, acc, fields):
        new = not self.prov_path.exists()
        with open(self.prov_path, "a", encoding="utf-8") as f:
            if new:
                f.write("\t".join(PROV_COLS) + "\n")
            f.write("\t".join(str(fields[c]) for c in PROV_COLS) + "\n")


def load_extractor(run: Run | None = None):
    """The original extractor module with the zfix affine, provenance + signature hooks and the failure capture."""
    spec = importlib.util.spec_from_file_location("extract_inhouse_colipri_embeddings_zfix", Z.ORIG_EXTRACTOR)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    lps_affine = m._affine
    pp_orig = m.preprocess_ct
    m._zfix_lps_affine = lps_affine

    def _affine_zfix(z):
        fid = getattr(z, "fid", None)
        name = getattr(fid, "name", None)
        if not name:
            raise RuntimeError("zfix: cannot tell which NPZ this is (NpzFile.fid.name missing)")
        acc = Path(name).name[:-4] if str(name).endswith(".npz") else Path(name).name
        A = orient.fix_affine(RAS_FROM_LPS @ lps_affine(z), acc)       # x/y (imgfix) + z (zfix.tsv)
        if m._zfix_run is not None:
            m._zfix_run.cur = acc
            m._zfix_run.pending[acc] = dict(accnr=acc, flip_z=int(orient.flip_z(acc)), zfix_sha256=m._zfix_run.zsha,
                                            axis3_S_sign=int(np.sign(A[2, 2])) if A[2, 2] else 0)
        return A

    def preprocess_ct_sig(*args, **kw):
        out = pp_orig(*args, **kw)
        r = m._zfix_run
        if r is not None and r.cur in r.pending:
            up, fl = input_signature(out.data.float(), r.template)
            f = r.pending.pop(r.cur)
            f.update(input_r_up=f"{up:.4f}", input_r_flip=f"{fl:.4f}", time=time.strftime("%F %T"), pid=os.getpid())
            r.write_prov(r.cur, f)
        return out

    def print_capture(*args, **kw):
        s = " ".join(str(x) for x in args)
        r = m._zfix_run
        if r is not None:
            mm = re.match(r"\[inhouse-extract\] (?:ERR (\S+?): (.*)|MISSING npz (\S+))", s)
            if mm:
                acc = mm.group(1) or mm.group(3)
                r.fails[acc] = mm.group(2) or "MISSING npz"
        builtins.print(*args, **kw)

    m._affine = _affine_zfix
    m.preprocess_ct = preprocess_ct_sig
    m.print = print_capture                 # module global shadows the builtin inside main()
    m._zfix_run = run
    return m


def latest_prov(rec_dir: Path) -> dict:
    out = {}
    d = rec_dir / "prov"
    for p in sorted(d.glob("*.tsv")) if d.is_dir() else []:
        for r in Z.read_tsv(p):
            out[r["accnr"]] = r                 # appended in time order: the last line wins
    return out


def purge_stale(out_dir: Path, rec_dir: Path, accs, zsha) -> list:
    """delete tokens (of these accnrs) whose provenance is missing or was made with another table / flip_z"""
    prov = latest_prov(rec_dir)
    gone = []
    for a in accs:
        p = out_dir / f"{a}.pt"
        if not p.exists():
            continue
        r = prov.get(a)
        if r is None or r["zfix_sha256"] != zsha or r["flip_z"] != str(int(orient.flip_z(a))):
            p.unlink()
            gone.append(a)
    return gone


def record(rec_dir: Path, tag: str, out_dir: Path, accs, run: Run):
    """status/<tag>.tsv + failed/<tag>.tsv after a completed main() run. -> (ok, left, tolerated?)"""
    import torch
    prov = latest_prov(rec_dir)
    fdir = rec_dir / "failed"
    fpath = fdir / f"{tag}.tsv"
    old = {r["accnr"]: (int(r["attempts"]), r["error"]) for r in Z.read_tsv(fpath)} if fpath.exists() else {}
    prev = Z.read_status(rec_dir)
    rows, ok, left = [], [], []
    for a in accs:
        p = out_dir / f"{a}.pt"
        pr = prov.get(a)
        good = False
        if p.is_file() and pr is not None and pr["zfix_sha256"] == run.zsha and pr["flip_z"] == str(int(orient.flip_z(a))):
            q = prev.get(a)
            if q is not None and q["status"] == "ok" and q["zfix_sha256"] == run.zsha and Z.file_matches(p, q):
                good = True                 # validated by an earlier run, file unchanged since
            else:
                try:
                    t = torch.load(p, map_location="cpu", weights_only=True)["tokens"]
                    good = tuple(t.shape) == (Z.TOKEN_SEQ, Z.TOKEN_DIM)
                except Exception:  # noqa: BLE001
                    good = False
        if good:
            st = p.stat()
            rows.append([a, "ok", pr["flip_z"], run.zsha, st.st_size, st.st_mtime_ns, pr["input_r_up"],
                         pr["input_r_flip"], ""])
            ok.append(a)
            old.pop(a, None)
        else:
            err = " ".join(run.fails.get(a, "no valid token after the run").split())[:300]
            transient = "out of memory" in err.lower() or "OutOfMemoryError" in err
            n0 = old.get(a, (0, ""))[0]
            old[a] = (n0 + (0 if transient else 1), err)
            rows.append([a, "failed" if a in run.fails else "missing", int(orient.flip_z(a)), run.zsha, "", "", "", "",
                         err])
            left.append(a)
    Z.write_tsv(rec_dir / "status" / f"{tag}.tsv", Z.STATUS_COLS, rows)
    if old:
        Z.write_tsv(fpath, ["accnr", "error", "attempts"], [[a, e, n] for a, (n, e) in sorted(old.items())])
    elif fpath.exists():
        fpath.unlink()
    tol = all(old.get(a, (0, ""))[0] >= 2 for a in left) and len(left) <= Z.shard_tolerance(len(accs))
    return ok, left, tol


def main(argv=None, m=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--derived", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--shard")
    g.add_argument("--smoke", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--npz-dir", default="/workspace/data/inhouse/preprocessed")
    a = ap.parse_args(argv)
    t_sha0 = Z.sha256(orient.TABLE)
    if a.smoke:
        vols, tag = Z.smoke_volumes(a.work), "smoke"
    else:
        i, n = map(int, a.shard.split("/"))
        vols, tag = Z.shard_volumes(a.work, i, n), f"{i}of{n}"
    accs = [Z.accnr_of(v) for v in vols]
    for acc in accs:
        orient.flip_z(acc)                  # KeyError for anything outside the 2,953 table
    out = Z.tokens_dir(a.derived, a.smoke)
    rec = Z.tok_rec_dir(a.work, a.smoke)
    out.mkdir(parents=True, exist_ok=True)
    run = Run(rec, tag, np.load(INPUT_TEMPLATE))
    gone = purge_stale(out, rec, accs, run.zsha)
    if gone:
        print(f"[zfix_img.tokens] removed {len(gone)} stale tokens (no provenance for the current table / flip_z)",
              flush=True)
    if m is None:
        m = load_extractor(run)
    else:
        m._zfix_run = run
    lst = rec / "lists" / f"{tag}.csv"
    lst.parent.mkdir(parents=True, exist_ok=True)
    lst.write_text("accnr\n" + "".join(f"{x}\n" for x in accs))
    print(f"[zfix_img.tokens] {tag}: {len(accs)} volumes (flip_z=1: {sum(orient.flip_z(x) for x in accs)}) -> {out}",
          flush=True)
    argv0 = sys.argv
    sys.argv = ["extract_inhouse_colipri_embeddings.py", "--accnrs", str(lst), "--accnr-col", "accnr",
                "--npz-dir", a.npz_dir, "--out-dir", str(out), "--gpu", str(a.gpu)]
    try:
        rc = m.main()
    finally:
        sys.argv = argv0
    ok, left, tol = record(rec, tag, out, accs, run)
    if Z.sha256(orient.TABLE) != t_sha0:
        print("[zfix_img.tokens] the orientation table changed during the run", flush=True)
        return 3
    prov = latest_prov(rec)
    up = sum(1 for x in ok if float(prov[x]["input_r_up"]) > float(prov[x]["input_r_flip"]))
    print(f"[zfix_img.tokens] {tag}: main() rc={rc}; ok {len(ok)}/{len(accs)}, left {len(left)}"
          f"{' (tolerated recorded failures)' if left and tol else ''}; encoder inputs upright by the bone z-profile "
          f"signature: {up}/{len(ok)}", flush=True)
    if a.smoke:
        return 0 if not left else 1
    return 0 if (not left or tol) else 1


if __name__ == "__main__":
    sys.exit(main())
