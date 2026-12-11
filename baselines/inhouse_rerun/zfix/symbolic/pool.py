"""The 87-label classifier block's COLIPRI probe pool, rebuilt on orientation-corrected input (lexpert venv, cwd lexpert).

Stored recipe (lexpert/results/paper/pools/colipri-crm_inhouse.npz, 2026-06-11): lexpert scripts/extract.py with
configs/extract/colipri_inhouse.yaml (MRIHospitalDataset over the NPZ cache, ColipriExtractor pool/project/normalize, the
shipped torchio Compose ToOrientation SAR -> Resample 2 mm -> Clamp -> Rescale -> CropOrPad 192, batch 1, 8 loader
workers) -> results/embeddings/colipri-crm_inhouse.pt, then scripts/paper_save_pools.py one('colipri-crm', 'inhouse',
'group_kfold') (5-fold patient-grouped OOF: kNN k=5 + balanced logistic regression, SEED 42). Both are imported unchanged
and called with the same arguments; the only changes:

  * orientation (the single recipe change, two parts, both in the in-house loader path):
      z   lexpert/datasets._LoadMRINpz builds the LPS affine from the NPZ header, whose third axis is wrong for flip_z=1
          scans: its output affine goes through inhouse_rerun/orient.fix_affine (negates column 3 for flip_z=1).
      x/y the torchio worker (_torchio_preprocess_worker) hands that LPS affine to tio.ScalarImage, which reads affines
          as RAS (L<->R and A<->P mirrored for every in-house scan): the worker gets diag(-1,-1,1,1) @ affine instead.
    Result (tests/test_pool_orientation.py): the model input equals COLIPRI's own preprocessing of the CT-RATE NIfTI
    (tio.ScalarImage(path) -> processor) for a header-correct copy and for the in-house-like L,P,I copy.
  * cohort: the dataset is built from the full parquet (so the 87 label columns are the stored ones), then restricted to
    the 2,953 volumes of the orientation table (the 48 non-manifest scans of the 3,001 have no flip decision). The OOF
    folds are therefore re-drawn over the 2,953 (same fold code and seed).
  * outputs: NEW files <derived>/zfix_sym/{embeddings,pools}/colipri-crm_inhouse.{pt,npz} (paper_save_pools' EMB/OUT module
    constants pointed there); text records in runs/symbolic_zfix/pool/.

    pool.py smoke     [--volumes a,b]   pick.smoke_volumes(): fixed extraction + independent reference input (NIfTI ->
                                        orient.load -> COLIPRI processor) must agree (r >= 0.999); records flip_z, axcodes,
                                        the uncorrected input's best flip (positive control), an anatomical signature of
                                        the model input and the GPU peak -> runs/symbolic_zfix/smoke/pool/smoke.json
    pool.py extract                     all 2,953 -> EMB (+ pool/extract_record.json; <derived>/zfix_sym/pool/input_signatures.tsv)
    pool.py fit                         paper_save_pools.one -> POOL (+ pool/fit_record.json)
    python3 pool.py smoke-ok | extract-ok | fit-ok     done checks (stdlib)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

SMOKE_DIR = C.RUN / "smoke" / "pool"
SMOKE_JSON = SMOKE_DIR / "smoke.json"
SMOKE_EMB = C.DERIVED / "smoke" / "colipri-crm_inhouse_smoke.pt"
EXTRACT_REC = C.POOL_RUN / "extract_record.json"
SIG_TSV = C.DERIVED / "pool" / "input_signatures.tsv"            # per-scan image statistics: derived tree
FIT_REC = C.POOL_RUN / "fit_record.json"
R_MIN = 0.999
CONFIG = Path(os.environ.get("ZFIX_SYM_LEX_CONFIG", C.LEX / "configs/extract/colipri_inhouse.yaml"))   # env: tests only


# ====================================================================================================================
# the orientation fix (installed in the parent before the DataLoader forks its workers)
# ====================================================================================================================
_STATE = {"installed": False, "orig_call": None}


def install_loader_fix():
    """z: _LoadMRINpz output affine -> orient.fix_affine (flip_z=1 negates column 3). Tags the sample with the applied
    decision (_zfix_id, _zfix_flip), which reaches the main loop as extractor meta."""
    import numpy as np
    from lexpert import datasets as D
    from inhouse_rerun import orient
    if _STATE["installed"]:
        return
    orig = D._LoadMRINpz.__call__
    _STATE["orig_call"] = orig

    def __call__(self, data):
        out = orig(self, data)
        acc = str(out["id"])
        out["affine"] = orient.fix_affine(out["affine"], acc).astype(np.float32)   # KeyError outside the cohort table
        out["_zfix_id"] = acc
        out["_zfix_flip"] = int(orient.flip_z(acc))
        return out

    D._LoadMRINpz.__call__ = __call__
    _STATE["installed"] = True


def ras_worker(worker):
    """x/y: the torchio worker reads `affine` as RAS; lexpert's INHOUSE loader emits LPS (`_space` = 'LPS')."""
    import numpy as np
    flip = np.diag([-1.0, -1.0, 1.0, 1.0]).astype(np.float32)

    def fn(sample):
        if sample.get("_space") == "LPS" and sample.get("affine") is not None:
            aff = np.asarray(sample["affine"], dtype=np.float32)
            sample = dict(sample)
            sample["affine"] = flip @ aff
            import nibabel as nib
            sample["_zfix_torchio_axcodes"] = "".join(nib.aff2axcodes(sample["affine"]))
        return worker(sample)
    return fn


def signature(vol) -> dict:
    """anatomical signature of one COLIPRI model input ([1, 192, 192, 192] after ToOrientation SAR, [-1, 1] = HU
    [-1000, 1000]): axis 0 -> S, 1 -> A, 2 -> R. Upright and unmirrored: lungs above the abdominal soft tissue
    (lung_minus_soft_s > 0), the bone mass posterior (bone_a < 0.5), the liver side right in the lowest third
    (soft_r_minus_l_low > 0)."""
    import numpy as np
    v = vol.detach().float().cpu().numpy()[0] if hasattr(vol, "detach") else np.asarray(vol)[0]
    idx = [np.arange(n, dtype=np.float64) / (n - 1) for n in v.shape]

    def cen(m, ax):
        w = m.sum(axis=tuple(a for a in range(3) if a != ax)).astype(np.float64)
        return float((w * idx[ax]).sum() / w.sum()) if w.sum() > 0 else float("nan")

    lung = (v > -0.95) & (v < -0.5)
    soft = (v > -0.1) & (v < 0.2)
    bone = v > 0.3
    low = soft[: v.shape[0] // 3]
    h = v.shape[2] // 2
    r, l_ = float(low[:, :, h:].sum()), float(low[:, :, :h].sum())
    return {"lung_s": cen(lung, 0), "soft_s": cen(soft, 0), "lung_minus_soft_s": cen(lung, 0) - cen(soft, 0),
            "bone_a": cen(bone, 1), "soft_r_minus_l_low": (r - l_) / max(r + l_, 1.0)}


def build(volumes=None):
    """(cfg, extractor, dataset) exactly as scripts/extract.py builds them, with the fix installed and the dataset
    restricted to the cohort (or to `volumes`)"""
    os.chdir(C.LEX)
    if str(C.LEX) not in sys.path:
        sys.path.insert(0, str(C.LEX))
    from omegaconf import OmegaConf
    import scripts.extract as X
    cfg = OmegaConf.load(CONFIG)
    install_loader_fix()
    extractor = X._build_extractor(cfg)
    extractor.worker_preprocess = ras_worker(extractor.worker_preprocess)
    dataset = X._build_dataset(cfg, extractor)
    want = set(C.accnr_of(v) for v in volumes) if volumes else set(C.zfix_table())
    keep = [d for d in dataset.data if d["id"] in want]
    dropped = [d["id"] for d in dataset.data if d["id"] not in want]
    missing_npz = [d["id"] for d in keep if not os.path.isfile(d["image"])]
    dataset.data = [d for d in keep if d["id"] not in set(missing_npz)]
    return cfg, extractor, dataset, {"n_parquet": len(keep) + len(dropped), "n_dropped_not_in_table": len(dropped),
                                     "dropped_not_in_table": dropped, "missing_npz": missing_npz,
                                     "n_labels": len(dataset.label_columns)}


def run_extract(extractor, dataset, capture=None):
    """lexpert.embeddings.extract_embeddings with the stored loader settings; embed() is wrapped only to record the
    signature (and, for the smoke, the input tensor) of every model input."""
    import torch
    from lexpert.embeddings import extract_embeddings
    from omegaconf import OmegaConf
    sigs = []
    emb0 = extractor.embed

    def embed(volume, meta=None):
        s = signature(volume)
        s.update({k: (meta or {}).get(k) for k in ("_zfix_id", "_zfix_flip", "_zfix_torchio_axcodes")})
        sigs.append(s)
        if capture is not None:
            capture[s["_zfix_id"]] = volume.detach().float().cpu().clone()
        return emb0(volume, meta)

    extractor.embed = embed
    cfg = OmegaConf.load(CONFIG)
    lc = cfg.get("loader", {})
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    batch = extract_embeddings(extractor=extractor, dataset=dataset, dataset_name=cfg.dataset.name, device=dev,
                               num_workers=int(os.environ.get("ZFIX_SYM_LOADER_WORKERS", lc.get("num_workers", 8))),
                               prefetch_factor=int(lc.get("prefetch_factor", 4)), pin_memory=lc.get("pin_memory"))
    info = {"seconds": round(time.time() - t0, 1), "device": str(dev),
            "gpu_peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev.type == "cuda" else None,
            "gpu_peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2) if dev.type == "cuda" else None}
    if [s["_zfix_id"] for s in sigs] != list(batch.ids):
        raise RuntimeError("signature order != embedding order")
    return batch, sigs, info


def reference_input(extractor, acc: str, nifti: str):
    """independent route to the same model input: the in-house NIfTI (same pixels and header as the NPZ) through
    inhouse_rerun/orient.load and COLIPRI's own image transform, as tio.ScalarImage(path) would read a NIfTI"""
    import numpy as np
    import torch
    import torchio as tio
    from inhouse_rerun import orient
    img = orient.load(nifti, acc)
    data = np.asarray(img.dataobj, dtype=np.float32)
    t = extractor._processor._image_transform(tio.ScalarImage(tensor=torch.from_numpy(data)[None], affine=img.affine))
    return t.data.float()


def uncorrected_input(dataset_item):
    """positive control: the stored (uncorrected) loader + torchio worker on the same NPZ"""
    from lexpert import datasets as D
    from monai.transforms import EnsureChannelFirstd
    raw = _STATE["orig_call"](D._LoadMRINpz(image_key="image"), dict(dataset_item))
    raw = EnsureChannelFirstd(keys="image", channel_dim="no_channel")(raw)
    return _STORED_WORKER[0](raw)["image"].float()


_STORED_WORKER = [None]


def corr(a, b) -> float:
    import torch
    a = a.flatten().double(); b = b.flatten().double()
    a = a - a.mean(); b = b - b.mean()
    return float((a @ b) / (a.norm() * b.norm() + 1e-12))


def best_flip(x, ref) -> tuple[str, float]:
    import itertools
    import torch
    best = ("---", -2.0)
    for f in itertools.product([0, 1], repeat=3):
        y = x
        for ax in range(3):
            if f[ax]:
                y = torch.flip(y, [1 + ax])
        for sh in ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            r = corr(torch.roll(y, sh, (1, 2, 3))[:, 4:-4, 4:-4, 4:-4], ref[:, 4:-4, 4:-4, 4:-4])
            if r > best[1]:
                best = ("".join("SAR"[i] if f[i] else "-" for i in range(3)) + ("" if sh == (0, 0, 0) else f"@{sh}"), r)
    return best


# ====================================================================================================================
# commands
# ====================================================================================================================
def _env_guard():
    os.umask(0o007)
    os.environ.setdefault("HF_HOME", C.HF_HOME)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    C.require_recipe(["lexpert"])


def cmd_smoke(a):
    _env_guard()
    import nibabel as nib
    import torch
    from inhouse_rerun import pick
    vols = [v.strip() for v in a.volumes.split(",") if v.strip()] if a.volumes else pick.smoke_volumes()
    accs = [C.accnr_of(v) for v in vols]
    cfg, ex, ds, meta = build(accs)
    from lexpert.embeddings import _torchio_preprocess_worker
    _STORED_WORKER[0] = _torchio_preprocess_worker(ex._processor._image_transform)
    cap = {}
    batch, sigs, info = run_extract(ex, ds, capture=cap)
    SMOKE_EMB.parent.mkdir(parents=True, exist_ok=True)
    batch.save(SMOKE_EMB)
    nif = C.manifest_nifti() if not a.nifti_dir else {acc: str(Path(a.nifti_dir) / f"{acc}.nii.gz") for acc in accs}
    items = {d["id"]: d for d in ds.data}
    per, reasons, ok = [], [], True
    zt = C.zfix_table()
    for s in sigs:
        acc = s["_zfix_id"]
        x = cap[acc]
        e = batch.embeddings[list(batch.ids).index(acc)]
        ref = reference_input(ex, acc, nif[acc])
        unc = uncorrected_input(items[acc])
        r = corr(x, ref)
        bf = best_flip(unc, ref)
        rec = {"accnr": acc, "flip_z_applied": s["_zfix_flip"], "flip_z_table": zt.get(acc),
               "torchio_axcodes": s["_zfix_torchio_axcodes"],
               "header_axcodes": "".join(nib.aff2axcodes(nib.load(nif[acc]).affine)),
               "r_vs_reference": r, "max_abs_vs_reference": float((x - ref).abs().max()),
               "r_uncorrected_vs_reference": corr(unc, ref), "uncorrected_best_flip": bf[0], "uncorrected_best_r": bf[1],
               "embedding_finite": bool(torch.isfinite(e).all()), "embedding_norm": float(e.norm()),
               "signature": {k: v for k, v in s.items() if not k.startswith("_")}}
        per.append(rec)
        good = (rec["flip_z_applied"] == rec["flip_z_table"] and r >= R_MIN and rec["embedding_finite"])
        ok &= good
        reasons.append(f"{'ok' if good else 'FAIL'} {acc}: flip_z {rec['flip_z_applied']} (table {rec['flip_z_table']}), "
                       f"r vs reference {r:.5f} (need >= {R_MIN}), uncorrected best flip {bf[0]} r {bf[1]:.4f}")
    if sorted(p["accnr"] for p in per) != sorted(accs):
        ok = False
        reasons.append(f"FAIL embedded {len(per)} of {len(accs)} smoke volumes")
    out = {"time": C.now(), "passed": bool(ok), "reasons": reasons, "volumes": per, **info,
           "zfix_sha256": C.zfix_sha(), "colipri_weights_sha256": C.COLIPRI_BLOB, "dataset": meta,
           "picked": vols}
    C.write_json(SMOKE_JSON, out)
    for r in reasons:
        print("  " + r)
    print(f"[zfix_sym.smoke_pool] {'PASSED' if ok else 'FAILED'}; GPU peak allocated {info['gpu_peak_allocated_gib']} GiB")
    return 0 if ok else 1


def cmd_extract(a):
    _env_guard()
    if not a.force and cmd_smoke_ok(argparse.Namespace()) != 0:
        print("smoke not passed for the current table (pool.py smoke)", file=sys.stderr)
        return 1
    cfg, ex, ds, meta = build()
    batch, sigs, info = run_extract(ex, ds)
    C.EMB_DIR.mkdir(parents=True, exist_ok=True)
    tmp = C.EMB.with_name(C.EMB.name + f".tmp{os.getpid()}")
    batch.save(tmp)
    os.replace(tmp, C.EMB)
    C.POOL_RUN.mkdir(parents=True, exist_ok=True)
    SIG_TSV.parent.mkdir(parents=True, exist_ok=True)
    zt = C.zfix_table()
    with open(SIG_TSV, "w", encoding="utf-8") as f:
        cols = ["lung_s", "soft_s", "lung_minus_soft_s", "bone_a", "soft_r_minus_l_low"]
        f.write("accnr\tflip_z\ttorchio_axcodes\t" + "\t".join(cols) + "\n")
        for s in sigs:
            f.write(f"{s['_zfix_id']}\t{s['_zfix_flip']}\t{s['_zfix_torchio_axcodes']}\t"
                    + "\t".join(f"{s[c]:.4f}" for c in cols) + "\n")
    bad_flip = [s["_zfix_id"] for s in sigs if s["_zfix_flip"] != zt.get(s["_zfix_id"])]
    up = {f: [s for s in sigs if s["_zfix_flip"] == f] for f in (0, 1)}
    summ = {f: {"n": len(v), "lung_above_soft": sum(s["lung_minus_soft_s"] > 0 for s in v) / max(1, len(v)),
                "bone_posterior": sum(s["bone_a"] < 0.5 for s in v) / max(1, len(v)),
                "soft_right_low": sum(s["soft_r_minus_l_low"] > 0 for s in v) / max(1, len(v))} for f, v in up.items()}
    rec = {"time": C.now(), "n": len(batch.ids), "cache": str(C.EMB), "cache_sha256": C.sha256_file(C.EMB),
           "ids_sha256": C.sha256_text("\n".join(batch.ids)), "zfix_sha256": C.zfix_sha(), "dataset": meta,
           "flip_mismatch": bad_flip, "signature_summary_by_flip_z": summ, "colipri_weights_sha256": C.COLIPRI_BLOB,
           **info}
    C.write_json(EXTRACT_REC, rec)
    print(json.dumps({k: rec[k] for k in ("n", "seconds", "gpu_peak_allocated_gib", "signature_summary_by_flip_z")}))
    return 0 if not bad_flip and len(batch.ids) >= len(zt) - C.merge_tolerance(len(zt)) else 1


def cmd_fit(a):
    _env_guard()
    import numpy as np
    import torch
    os.chdir(C.LEX)
    sys.path[:0] = [str(C.LEX / "scripts"), str(C.LEX)]
    import paper_save_pools as PSP
    d = torch.load(C.EMB, map_location="cpu", weights_only=False)
    ids = [str(x) for x in d["ids"]]
    stored = np.load(C.STORED_POOL, allow_pickle=True)
    if list(d["label_columns"]) != [str(x) for x in stored["label_columns"]]:
        raise SystemExit("label columns differ from the stored pool's 87")
    if not set(ids) <= set(C.zfix_table()):
        raise SystemExit("cache holds volumes outside the cohort table")
    C.POOL_DIR.mkdir(parents=True, exist_ok=True)
    PSP.EMB, PSP.OUT = C.EMB_DIR, C.POOL_DIR                    # module constants only; fold logic untouched
    t0 = time.time()
    if not PSP.one("colipri-crm", "inhouse", "group_kfold"):
        raise SystemExit("paper_save_pools.one failed")
    z = np.load(C.POOL, allow_pickle=True)
    y = z["labels"]
    rec = {"time": C.now(), "seconds": round(time.time() - t0, 1), "pool": str(C.POOL), "pool_sha256": C.sha256_file(C.POOL),
           "cache_sha256": C.sha256_file(C.EMB), "n": int(y.shape[0]), "n_labels": int(y.shape[1]),
           "n_patients": len(set(d.get("groups") or [])), "ids_match_cache": [str(x) for x in z["ids"]] == ids,
           "labels_without_positive": [str(l) for l, s in zip(z["label_columns"], y.sum(0)) if s == 0],
           "probe_finite": bool(np.isfinite(z["probe"]).all()), "recipe": "paper_save_pools.one('colipri-crm', 'inhouse', "
           "'group_kfold') K=5 SEED=42 NF=5, EMB/OUT redirected"}
    C.write_json(FIT_REC, rec)
    print(json.dumps(rec)[:800])
    return 0 if rec["ids_match_cache"] and rec["probe_finite"] else 1


def cmd_smoke_ok(a):
    s = C.read_json(SMOKE_JSON)
    if not s or not s.get("passed") or s.get("zfix_sha256") != C.zfix_sha():
        return 1
    try:
        from inhouse_rerun import pick
        return 0 if s.get("picked") == pick.smoke_volumes() else 1
    except Exception:  # noqa: BLE001
        return 1


def cmd_extract_ok(a):
    r = C.read_json(EXTRACT_REC)
    try:
        ok = (r and r.get("zfix_sha256") == C.zfix_sha() and not r.get("flip_mismatch")
              and C.EMB.is_file() and C.sha256_file(C.EMB) == r.get("cache_sha256"))
    except OSError:
        ok = False
    return 0 if ok else 1


def cmd_fit_ok(a):
    r = C.read_json(FIT_REC)
    try:
        ok = (r and cmd_extract_ok(a) == 0 and C.POOL.is_file() and C.sha256_file(C.POOL) == r.get("pool_sha256")
              and C.sha256_file(C.EMB) == r.get("cache_sha256") and r.get("ids_match_cache") and r.get("probe_finite"))
    except OSError:
        ok = False
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("smoke"); s.add_argument("--volumes", default=""); s.add_argument("--nifti-dir", default="")
    e = sp.add_parser("extract"); e.add_argument("--force", action="store_true")
    sp.add_parser("fit")
    for n in ("smoke-ok", "extract-ok", "fit-ok"):
        sp.add_parser(n)
    a = ap.parse_args(argv)
    return {"smoke": cmd_smoke, "extract": cmd_extract, "fit": cmd_fit, "smoke-ok": cmd_smoke_ok,
            "extract-ok": cmd_extract_ok, "fit-ok": cmd_fit_ok}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
