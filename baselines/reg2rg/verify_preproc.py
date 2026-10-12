"""Check radgenome_preproc.preprocess() against RadGenome-ChestCT's published valid_preprocessed files.

Usage (env python):
  python verify_preproc.py --volumes valid_1_a_1.nii.gz,... [--full] [--prefix-mb 4] [--out-json f]
  python verify_preproc.py --sample 48 --seed 0 ...
  python verify_preproc.py --headers-only --sample 400 ...   (grid survey: shapes only)

--full downloads each RadGenome file completely (30-70 MB) and compares the whole volume; otherwise
only the first --prefix-mb MB of the .nii.gz are fetched (HTTP range) and the fully decoded leading
z-slices are compared bit-exactly. Downloads go to a temp dir under _work/tmp (deleted afterwards).
Also --official: run the UNMODIFIED RadGenome process_file() on a reconstruction of the original
CT-RATE release (raw = HU - intercept, RAS-coded affine) and compare with ours.
"""
from __future__ import annotations

import argparse, concurrent.futures as cf, json, os, random, struct, sys, tempfile, time, zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(BASE / "_work/third_party/reg2rg/src"))
from common import ctrate  # noqa: E402

RG_REPO = "RadGenome/RadGenome-ChestCT"


def rg_relpath(volume_name):
    stem = volume_name[:-7] if volume_name.endswith(".nii.gz") else volume_name
    _, pid, study, _ = stem.split("_")
    return f"dataset/valid_preprocessed/valid_{pid}/valid_{pid}{study}/{stem}.nii.gz"


def _session():
    import requests
    from huggingface_hub import get_token
    s = requests.Session()
    tok = get_token()
    if tok:
        s.headers["Authorization"] = f"Bearer {tok}"
    return s


def fetch(session, volume_name, nbytes=None, retries=4):
    url = f"https://huggingface.co/datasets/{RG_REPO}/resolve/main/{rg_relpath(volume_name)}"
    headers = {"Range": f"bytes=0-{nbytes - 1}"} if nbytes else {}
    for k in range(retries):
        r = session.get(url, headers=headers, timeout=120, allow_redirects=True)
        if r.status_code in (200, 206):
            return r.content
        if r.status_code == 429:
            time.sleep(30 * (k + 1)); continue
        r.raise_for_status()
    raise RuntimeError(f"HTTP {r.status_code} for {url}")


def parse_partial_nifti(gz_bytes):
    """Decode as much of a (possibly truncated) .nii.gz as possible -> (shape, dtype, array of full z-slices)."""
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    raw = d.decompress(gz_bytes)
    hdr = raw[:348]
    dim = struct.unpack("<8h", hdr[40:56])
    datatype = struct.unpack("<h", hdr[70:72])[0]
    vox_offset = int(struct.unpack("<f", hdr[108:112])[0])
    shape = tuple(int(x) for x in dim[1:1 + dim[0]])
    dt = {16: np.float32, 64: np.float64, 4: np.int16, 2: np.uint8}[datatype]
    item = np.dtype(dt).itemsize
    plane = shape[0] * shape[1] * item
    body = raw[vox_offset:]
    nz = min(len(body) // plane, shape[2])
    arr = np.frombuffer(body[: nz * plane], dtype="<" + np.dtype(dt).str[1:]).reshape(nz, shape[1], shape[0]).transpose(2, 1, 0)
    return shape, dt, arr


def official_process_file(volume_name, workdir):
    """Run RadGenome's unmodified process_file() on a reconstruction of the original release."""
    import importlib.util, types
    import nibabel as nib, monai, pandas as pd
    clone_code = Path(os.environ.get("REG2RG_RG_CODE", BASE / "_work/hf_small/reg2rg/radgenome/processed_code/preprocess_ctrate_valid.py"))
    meta = ctrate.metadata_row(volume_name)
    src = nib.load(str(ctrate.volume_path(volume_name)))
    hu = np.asarray(src.dataobj)
    slope, inter = float(meta["RescaleSlope"]), float(meta["RescaleIntercept"])
    raw = np.round((hu.astype(np.float64) - inter) / slope).astype(np.int32)
    aff = src.affine.copy()
    aff[0, 0], aff[1, 1] = abs(aff[0, 0]), abs(aff[1, 1])     # RAS-coded -> Orientationd(LPS) flips x/y
    recon = Path(workdir) / volume_name
    nib.save(nib.Nifti1Image(raw, aff), str(recon))
    # MONAI 1.3 removed AddChanneld; give the script the identical op.
    if not hasattr(monai.transforms, "AddChanneld"):
        monai.transforms.AddChanneld = lambda keys: monai.transforms.EnsureChannelFirstd(keys=keys, channel_dim="no_channel")
    spec = importlib.util.spec_from_file_location("rg_preprocess_ctrate_valid", clone_code)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.df = pd.read_csv(ctrate.METADATA_CSV)
    captured = {}
    # Module-local proxies (never patch the shared nibabel / os modules: checks run in threads).
    mod.nib = types.SimpleNamespace(load=nib.load, Nifti1Image=nib.Nifti1Image,
                                    save=lambda img, path: captured.setdefault("arr", np.asarray(img.dataobj)))
    mod.os = types.SimpleNamespace(path=os.path, makedirs=lambda *a, **k: None, walk=os.walk)
    try:
        mod.process_file(str(recon))
    finally:
        recon.unlink()
    return captured["arr"]


_ODS = {}


def item_check(v, gz_bytes, ours, args, tmp):
    """Feed (a) RadGenome's published preprocessed file and (b) our rebuilt volume to the official
    RadGenomeDataset_Test.__getitem__ and compare every tensor the model would receive."""
    import contextlib, io, torch
    from infer import build_official_dataset
    from radgenome_preproc import save_like_radgenome
    if "ds" not in _ODS:
        _ODS["ds"] = build_official_dataset(args.llama_dir, args.item_check, args.region_csv, Path(tmp) / "monai_cache")
    ods = _ODS["ds"]
    sample = next((s for s in ods.samples if s["accnum"] == v), None)
    if sample is None or len(sample) <= 2:
        return f"no masks for {v} under {args.item_check}"
    a_path = Path(tmp) / f"rg_{v}"
    a_path.write_bytes(gz_bytes)
    b_path = Path(tmp) / f"ours_{v[:-7]}.nii"
    save_like_radgenome(ours, b_path)
    items = []
    for pth in (a_path, b_path):
        ods.data = [dict(sample, image=str(pth))]
        with contextlib.redirect_stdout(io.StringIO()):
            items.append(ods[0])
    a_path.unlink(); b_path.unlink()
    A, B = items
    same = torch.equal(A["lang_x"], B["lang_x"]) and A["region2area"] == B["region2area"] and A["question"] == B["question"]
    same = same and set(A["vision_x"]) == set(B["vision_x"]) and all(torch.equal(A["vision_x"][k], B["vision_x"][k]) for k in A["vision_x"])
    same = same and set(A["mask_x"]) == set(B["mask_x"]) and all(torch.equal(A["mask_x"][k], B["mask_x"][k]) for k in A["mask_x"])
    return bool(same)


def check_volume(v, args, session, tmp):
    from radgenome_preproc import preprocess
    res = {"volume": v}
    t0 = time.time()
    gz = fetch(session, v, None if args.full else (64 * 1024 if args.headers_only else int(args.prefix_mb * 2**20)))
    shape, dt, ref = parse_partial_nifti(gz)
    res.update(rg_shape=list(shape), rg_dtype=np.dtype(dt).name, slices_compared=int(ref.shape[2]))
    if args.headers_only:
        res["fetch_s"] = round(time.time() - t0, 2)
        return res
    meta = ctrate.metadata_row(v)
    ours, info = preprocess(ctrate.volume_path(v), meta, grid_xyz=shape)
    res.update(ours_shape=list(ours.shape), grid_override=info["grid_override"], official_shape=info["official_shape_xyz"])
    k = ref.shape[2]
    a, b = ours[:, :, :k], ref
    res["bit_identical"] = bool(a.shape == b.shape and np.array_equal(a, b))
    res["max_abs_diff"] = float(np.abs(a.astype(np.float64) - b).max()) if a.shape == b.shape else None
    res["ours_stats"] = [float(ours.min()), float(ours.max()), float(ours.mean())]
    if args.item_check and args.full:
        res["official_item_identical"] = item_check(v, gz, ours, args, tmp)
    if args.official:
        off = official_process_file(v, tmp)
        res["official_fn_shape"] = list(off.shape)
        res["official_fn_bit_identical_to_ours"] = bool(off.shape == ours.shape and np.array_equal(off, ours))
    res["secs"] = round(time.time() - t0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--volumes", default=None)
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--prefix-mb", type=float, default=4.0)
    ap.add_argument("--headers-only", action="store_true")
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--item-check", default=None, metavar="MASK_DIR",
                    help="with --full: also compare the official Reg2RG dataset items built from both files")
    ap.add_argument("--llama-dir", default=str(BASE / "_work/hf_small/reg2rg/llama2_7b_chat_hf"))
    ap.add_argument("--region-csv", default=str(BASE / "_work/hf_small/reg2rg/radgenome/dataset/radgenome_files/validation_region_report.csv"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    vols = [x.strip() for x in args.volumes.split(",")] if args.volumes else ctrate.eval_volumes()
    vols = [v if v.endswith(".nii.gz") else v + ".nii.gz" for v in vols]
    if args.sample:
        vols = random.Random(args.seed).sample(vols, min(args.sample, len(vols)))
    session = _session()
    tmp = tempfile.mkdtemp(prefix="verify_", dir=os.environ.get("TMPDIR"))
    out = []
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(check_volume, v, args, session, tmp): v for v in vols}
        for f in cf.as_completed(futs):
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001
                r = {"volume": futs[f], "error": repr(e)}
            out.append(r)
            print(json.dumps(r), flush=True)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(out, indent=1))
    if not args.headers_only:
        ok = [r for r in out if r.get("bit_identical")]
        print(f"bit-identical: {len(ok)}/{len(out)}; grid overrides: "
              f"{sum(1 for r in out if r.get('grid_override'))}; errors: {sum(1 for r in out if 'error' in r)}")


if __name__ == "__main__":
    main()
