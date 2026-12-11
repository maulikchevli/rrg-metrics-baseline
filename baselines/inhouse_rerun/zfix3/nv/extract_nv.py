"""In-house NV-Reason-CT token extraction with the orientation fix (jobs zfix3_nv.smoke_tokens_<side>, tok_<side>.s<i>).

Recipe = the stored extraction (runs/nvreason_ct_inhouse/pipeline.sh tokens(): scripts/extract_nvreason_ct_embeddings.py
--names-csv ... --nifti-dir <NIfTI set> --nifti-dir <emb/inhouse_nvreason_ct/nifti_extra/<split>> --num-workers 16
--batch-size 4), run through the ORIGINAL module's main() unchanged: the authors' ImageLoader3D in the DataLoader
workers, the frozen Primus-M tower (NVReasonCTEncoder, pinned revision) under bf16 autocast, the resume rule and the
output contract <accnr>.pt = {"tokens": (13824, 864) bf16}. The single change: load_nvreason_ct_loader returns the
loader of nvload.zfix_loader(), whose first op sets the loaded affine to orient.fix_affine(affine, accnr) (z fix of
inhouse_rerun/orient.py with the table in INHOUSE_ZFIX_TABLE). No NIfTI is copied or rewritten.

Around main() (nothing that reaches the encoder changes):
  * provenance: per volume a line in <rec>/prov/<tag>.tsv (phase-1 columns: accnr, flip_z APPLIED by the loader, table
    sha256, S sign of the corrected axis 3, INPUT ORIENTATION SIGNATURE = correlation of the encoder input's bone z-profile
    with the CT-RATE NV template, as is and z-flipped; + fallback_crop). Computed in the DataLoader worker right after the
    authors' loader (patched collate), written by the main process as the batch arrives (patched DataLoader), i.e.
    before its tokens are saved;
  * stale guard (phase-1 extract_tokens.purge_stale): tokens without a provenance line for the current table and flip_z
    are deleted before main() (it would skip them as done);
  * failure record / status (phase-1 extract_tokens.record): 'BAD FILE' lines of main() and volumes without a NIfTI are
    failures; a volume failing in 2 completed runs is a recorded failure (CUDA OOM never counts); status/<tag>.tsv for
    the done check (z3nv.py done-tokens).
Exit: 0 every volume ok (shard: or the rest are tolerated recorded failures <= max(1, 1%)); 1 volumes failed and are
not tolerated yet (the job re-runs once); 3 the table changed during the run.

    <.venv python> extract_nv.py --work W --derived D --side test|train (--shard i/n | --smoke) [--gpu 0]
    (cwd = PYTHONPATH = repo, HF_HOME = /workspace/data/hf_cache (scripts/env.sh), INHOUSE_ZFIX_TABLE = the side's table)
"""
from __future__ import annotations

import argparse
import builtins
import csv
import importlib.util
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import z3nv as N  # noqa: E402

if str(N.EB) not in sys.path:
    sys.path.insert(0, str(N.EB))
from inhouse_rerun import orient  # noqa: E402

INPUT_TEMPLATE = HERE / "templates" / "nv_ctrate_input_bone_zprofile.npy"
PROV_COLS = ["accnr", "flip_z", "zfix_sha256", "axis3_S_sign", "input_r_up", "input_r_flip", "time", "pid",
             "fallback_crop"]
_S: dict = {}                     # template, table sha (set before main(); inherited by the forked workers)


def write_prov(path: Path, rows):
    new = not path.exists()
    with open(path, "a", encoding="utf-8") as f:
        if new:
            f.write("\t".join(PROV_COLS) + "\n")
        for r in rows:
            f.write("\t".join(str(r[c]) for c in PROV_COLS) + "\n")
        f.flush()
        os.fsync(f.fileno())


def make_collate(orig_collate):
    def collate_zfix(batch):
        """the original _collate + per good volume: flip applied by the corrected loader and the input signature"""
        import nvload
        out = orig_collate(batch)
        info = []
        for b in batch:
            if "__error__" in b:
                continue
            acc = orient.accnr_of(b["volume_name"])
            fz, s = nvload.APPLIED.pop(acc)          # KeyError = the corrected LoadImaged did not run: stop
            up, fl = nvload.input_signature_nv(b["volume"], _S["template"])
            info.append(dict(accnr=acc, flip_z=fz, axis3_S_sign=s, input_r_up=f"{up:.4f}", input_r_flip=f"{fl:.4f}",
                             fallback_crop=int(bool(b.get("fallback_crop")))))
        assert [x["accnr"] for x in info] == [orient.accnr_of(v) for v in out["volume_name"]]
        out["zfix"] = info
        return out
    return collate_zfix


def make_dataloader(base, prov_path, zsha):
    class DataLoaderZfix(base):
        def __iter__(self):
            for batch in super().__iter__():
                rows = [dict(r, zfix_sha256=zsha, time=time.strftime("%F %T"), pid=os.getpid())
                        for r in batch.get("zfix", [])]
                if len(rows) != len(batch["volume_name"]):
                    raise RuntimeError("zfix3_nv: batch without provenance for every volume")
                if rows:
                    write_prov(prov_path, rows)
                yield batch
    return DataLoaderZfix


def load_extractor(run, prov_path, _loader_factory=None):
    """the original extractor module with the corrected loader, provenance hooks and the failure capture"""
    import nvload
    spec = importlib.util.spec_from_file_location("extract_nvreason_ct_embeddings_zfix3", N.EXTRACTOR)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    def load_loader(repo_or_path=None, revision=None):
        if _loader_factory is not None:                 # tests
            return _loader_factory(repo_or_path, revision)
        return nvload.zfix_loader(repo_or_path, revision)

    def print_capture(*args, **kw):
        s = " ".join(str(x) for x in args)
        mm = re.match(r"\[extract\] BAD FILE \(name=(\S+?)\): (.*)", s)
        if mm:
            run.fails[orient.accnr_of(mm.group(1))] = mm.group(2)
        builtins.print(*args, **kw)

    m.load_nvreason_ct_loader = load_loader
    m._collate = make_collate(m._collate)
    m.DataLoader = make_dataloader(m.DataLoader, prov_path, run.zsha)
    m.print = print_capture
    return m


def main(argv=None, _loader_factory=None, _encoder=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--derived", required=True)
    ap.add_argument("--side", required=True, choices=N.SIDES)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--shard")
    g.add_argument("--smoke", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=4)
    a = ap.parse_args(argv)
    Z = N.patch_side(N.phase1(), a.side, a.work, "tokens")
    import extract_tokens as ET                         # phase 1: Run / purge_stale / record / latest_prov
    assert Path(ET.__file__).resolve().parent == N.P1 and ET.Z is Z
    prep = N.read_json(N.wdir(a.work, a.side) / "prep.json") or {}
    t_sha0 = N.sha256(orient.TABLE)
    if not prep.get("ok") or str(Path(prep["zfix"])) != str(orient.TABLE) or prep["zfix_sha256"] != t_sha0:
        print(f"[zfix3_nv.tokens] orientation table {orient.TABLE} is not the one prep used ({prep.get('zfix')})",
              flush=True)
        return 2
    if a.smoke:
        vols, tag = Z.smoke_volumes(a.work), "smoke"
    else:
        i, n = map(int, a.shard.split("/"))
        vols, tag = Z.shard_volumes(a.work, i, n), f"{i}of{n}"
    accs = [orient.accnr_of(v) for v in vols]
    for acc in accs:
        orient.flip_z(acc)                              # KeyError for anything outside the side's table
    nifti = {r["accnr"]: r["nifti_path"] for r in N.read_tsv(N.cohort_tsv(a.work, a.side, "tokens"))}
    out = Z.tokens_dir(a.derived, a.smoke)
    rec = Z.tok_rec_dir(a.work, a.smoke)
    out.mkdir(parents=True, exist_ok=True)
    (rec / "prov").mkdir(parents=True, exist_ok=True)
    _S["template"] = np.load(INPUT_TEMPLATE)
    run = ET.Run(rec, tag, _S["template"])
    gone = ET.purge_stale(out, rec, accs, run.zsha)
    if gone:
        print(f"[zfix3_nv.tokens] removed {len(gone)} stale tokens (no provenance for the current table / flip_z)",
              flush=True)
    # the NIfTI each volume is read from; main() takes flat dirs (first hit wins): pass the dirs of this list, and make
    # sure no volume would be found in an earlier dir than its own
    dirs, todo_vols = [], []
    for v, acc in zip(vols, accs):
        p = Path(nifti.get(acc) or "")
        if not nifti.get(acc) or not p.is_file():
            run.fails[acc] = f"no NIfTI ({nifti.get(acc) or 'no path in cohort.tsv'})"
            continue
        if p.name != f"{acc}.nii.gz":
            run.fails[acc] = f"NIfTI name {p.name} != {acc}.nii.gz"
            continue
        if p.parent not in dirs:
            dirs.append(p.parent)
        todo_vols.append((v, acc, p))
    for v, acc, p in todo_vols:
        first = next(d for d in dirs if (d / p.name).exists())
        if first != p.parent:
            run.fails[acc] = f"{p.name} also in {first}, which main() would read first"
    lst = rec / "lists" / f"{tag}.csv"
    lst.parent.mkdir(parents=True, exist_ok=True)
    with open(lst, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["VolumeName"])
        w.writerows([f"{acc}.nii.gz"] for v, acc, p in todo_vols if acc not in run.fails)
    n_run = sum(1 for _, acc, _ in todo_vols if acc not in run.fails)
    print(f"[zfix3_nv.tokens {a.side}] {tag}: {len(accs)} volumes (flip_z=1: {sum(orient.flip_z(x) for x in accs)}; "
          f"{n_run} to the extractor, {len(run.fails)} without a usable NIfTI) -> {out}", flush=True)
    rc = 0
    if n_run:
        m = load_extractor(run, rec / "prov" / f"{tag}.tsv", _loader_factory)
        if _encoder is not None:                        # tests: a CPU stand-in for the Primus-M tower
            m.NVReasonCTEncoder = _encoder
        argv0 = sys.argv
        sys.argv = ["extract_nvreason_ct_embeddings.py", "--names-csv", str(lst), *sum((["--nifti-dir", str(d)]
                    for d in dirs), []), "--out-dir", str(out), "--gpu", str(a.gpu), "--num-workers",
                    str(a.num_workers), "--batch-size", str(a.batch_size)]
        try:
            m.main()
        except SystemExit as e:                         # > 1% failed scans: main() exits 1 after writing the others
            rc = e.code if isinstance(e.code, int) else 1
        finally:
            sys.argv = argv0
    ok, left, tol = ET.record(rec, tag, out, accs, run)
    if N.sha256(orient.TABLE) != t_sha0:
        print("[zfix3_nv.tokens] the orientation table changed during the run", flush=True)
        return 3
    prov = ET.latest_prov(rec)
    up = sum(1 for x in ok if float(prov[x]["input_r_up"]) > float(prov[x]["input_r_flip"]))
    print(f"[zfix3_nv.tokens {a.side}] {tag}: main() rc={rc}; ok {len(ok)}/{len(accs)}, left {len(left)}"
          f"{' (tolerated recorded failures)' if left and tol else ''}; encoder inputs upright by the bone z-profile "
          f"signature: {up}/{len(ok)}", flush=True)
    if a.smoke:
        return 0 if not left else 1
    return 0 if (not left or tol) else 1


if __name__ == "__main__":
    sys.exit(main())
