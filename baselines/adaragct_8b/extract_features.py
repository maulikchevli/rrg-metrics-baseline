"""AdaRAG-CT feature extraction (organ ViSD-Boost 4 x 256 + CT-CLIP whole-volume 512), one process per shard, one
per-volume NPZ (atomic, resumable). Same code for CT-RATE (calibration, adaragct_8b_ours) and the in-house cohort.

  calibration (CT-RATE subset, every variant):
    python extract_features.py --cohort ctrate --mode calib --calib-n 100 --shard i/n --out-dir DIR
  production (one variant, from calibrate.py's selection.json):
    python extract_features.py --cohort ctrate|inhouse --mode prod --selection SEL.json --shard i/n --out-dir DIR
    (--volumes-file F instead of --shard: an explicit list, e.g. the in-house smoke set; writes no shard marker)
  In-house NPZs are image-derived data: the launcher puts --out-dir under cfg["derived"] (restricted tree).
  --dry-run: preprocessing only (no weights), prints tensor stats.  --dump-inputs DIR: also save every model-input
  tensor's shape/dtype/sha256 to DIR/<stem>.jsonl (tests; refused for the real in-house manifest, whose derived image data must stay in the restricted tree).

Calibration variants: organ = masks {ts, vista_raw, vista_cc} x hu {asis, meta_guard} x weights {best_e2e, official}
x window {own, multi}, plus the control ts/zflip_asis/best_e2e/own; whole-CT = path {ctclip, clipafter, monai} x hu
{asis, meta_guard}, plus ctclip/zflip_asis. NPZ keys: o__<masks>__<hu>__<weights>__<window>__<organ> (256, NaN if the
organ got no feature), w__<path>__<hu>__max|avg (512). Production keys: lung/heart/esophagus/aorta (256, zeros where no
feature: the authors' own convention, 18 zero rows in the released valid_embeds.npz), present (4,), ct_clip_max,
ct_clip_avg (512), meta (json).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import volumes as V  # noqa: E402  (puts baselines/ on sys.path)
from common import ctrate  # noqa: E402

import markers  # noqa: E402

ORGANS = V.ORGANS
OOM_TRIES, OOM_WAIT_S = 3, 60
CAL_MASKS = [("ts", "raw"), ("vista", "raw"), ("vista", "cc1pct")]
CAL_HU = ["asis", "meta_guard"]
CAL_WEIGHTS = ["best_e2e", "official"]
CAL_WINDOWS = ["own", "multi"]
CAL_WCT = [(p, h) for p in ("ctclip", "clipafter", "monai") for h in CAL_HU] + [("ctclip", "zflip_asis")]


def mask_tag(src, cc):
    return src if src == "ts" else f"{src}_{cc}"


def is_oom(e):
    import torch
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def is_device_error(e):
    """GPU-side failures (OOM when co-located, CUDA/cuDNN/cuBLAS errors): never a property of the volume, so never
    turned into zero-filled organs; the volume fails (no NPZ) and is retried."""
    s = str(e)
    return is_oom(e) or any(k in s for k in ("CUDA", "cuDNN", "CUBLAS", "cublas", "NCCL"))


def npz_recipe_ok(p, digest, flip=None):
    """Existing production NPZ computed with the current selection (organ + whole-CT recipe) and, in-house, with the
    current orientation decision of its volume (flip_z of zfix.tsv)?"""
    try:
        meta = json.loads(str(np.load(p, allow_pickle=False)["meta"]))
    except Exception:  # noqa: BLE001  unreadable / truncated -> recompute
        return False
    if flip is not None and meta.get("flip_z") != flip:
        return False
    if meta.get("selection_digest"):
        return meta["selection_digest"] == digest
    return markers.sel_digest({"organ": meta.get("organ_variant", {}), "wholect": meta.get("wholect_variant", {})}) == digest


def preflight_inhouse(args):
    """Systemic in-house inputs must exist before any volume is touched: the orientation table and, for VISTA masks,
    a fresh vista_zfix label index. Otherwise every volume would silently get zero-filled organs."""
    from inhouse_rerun import orient
    orient._table()                                     # raises if missing
    if args.mode == "prod" and args.sel["organ"]["masks"] == "vista" and not os.environ.get("ADARAG_VISTA_LABELS"):
        from inhouse_rerun import vista_labels
        vista_labels._index()                           # raises if missing or stale vs the orientation table


def save_npz(path, **arrs):
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


def stats(t):
    import torch
    t = torch.as_tensor(t).float()
    return f"shape={tuple(t.shape)} min={t.min().item():.3f} max={t.max().item():.3f} mean={t.mean().item():.4f}"


class Extractor:
    def __init__(self, args, device):
        import torch
        self.torch, self.args, self.device = torch, args, device
        self.visd = {}
        self.ctvit = None
        if not args.dry_run:
            import visd
            import ctvit
            weights = CAL_WEIGHTS if args.mode == "calib" else [args.sel["organ"]["weights"]]
            for w in weights:
                ctrate.log(f"load ViSD-Boost organ encoder ({w})")
                try:
                    self.visd[w] = visd.load_model(w, device)
                except Exception as e:  # noqa: BLE001  calibration goes on without that weights option
                    if args.mode != "calib" or w == "best_e2e":
                        raise
                    ctrate.log(f"WARNING: {w} weights unusable ({type(e).__name__}: {e}); calibrating without them")
            ctrate.log("load CT-CLIP CTViT")
            self.ctvit = ctvit.load_model(device)
        self.dump = Path(args.dump_inputs) if args.dump_inputs else None

    def _dump(self, vol, tag, t):
        """Record a model-input tensor as shape/dtype/sha256 (bit-exact comparisons without GBs of arrays)."""
        if self.dump is None:
            return
        import hashlib
        a = np.ascontiguousarray(self.torch.as_tensor(t).detach().cpu().numpy())
        self.dump.mkdir(parents=True, exist_ok=True)
        rec = {"tag": tag, "shape": list(a.shape), "dtype": str(a.dtype), "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
               "sum": float(a.astype(np.float64).sum())}
        with open(self.dump / f"{vol.stem}.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    def organ(self, vol, hu, src, cc, windows_weights):
        """-> {(weights, window): {organ: vec}}, meta"""
        import visd
        mask = vol.organ_mask(src, cc)
        counts = {o: int((mask == i + 1).sum()) for i, o in enumerate(ORGANS)}
        image, label = visd.preprocess(vol.hu_variant(hu), mask, vol.spacing, self.device)
        out, meta = {}, {"mask_voxels": counts}
        if image is None:
            return {k: {} for k in windows_weights}, dict(meta, empty_mask=True)
        tag = f"organ__{mask_tag(src, cc)}__{hu}"
        self._dump(vol, tag + "__image", image)
        self._dump(vol, tag + "__label", label)
        if self.dump is not None:
            for win in sorted({w for _, w in windows_weights}):
                for oid, organ, wimg, wmask in visd.windows(image, label, win):
                    self._dump(vol, f"{tag}__{win}__{organ}__wimg", wimg)
                    self._dump(vol, f"{tag}__{win}__{organ}__wmask", wmask)
        meta["proc_shape"] = list(image.shape)
        if self.args.dry_run:
            ctrate.log(f"  {tag}: image {stats(image)}; label counts {counts}")
            return {k: {} for k in windows_weights}, meta
        for w, win in windows_weights:
            f, nwin, ninc = visd.features(self.visd[w], image, label, win)
            out[(w, win)] = f
            meta[f"{w}__{win}"] = {"windows": nwin, "incomplete_msgs": ninc, "organs": sorted(f)}
        return out, meta

    def wholect(self, vol, path, hu):
        import ctvit
        x = ctvit.preprocess(vol.hu_variant(hu), vol.spacing, path, self.device)
        self._dump(vol, f"wct__{path}__{hu}", x)
        if self.args.dry_run:
            ctrate.log(f"  wct {path}/{hu}: {stats(x)}")
            return None, None
        return ctvit.features(self.ctvit, x)

    # ---- one volume ----------------------------------------------------------------------------------------------
    def calib(self, vol):
        res, meta = {}, {"volume": vol.volume, **vol.info}
        ww = [(w, win) for w in CAL_WEIGHTS if w in self.visd or self.args.dry_run for win in CAL_WINDOWS]
        chains = [(src, cc, hu, ww) for src, cc in CAL_MASKS for hu in CAL_HU]
        chains.append(("ts", "raw", "zflip_asis", [("best_e2e", "own")]))
        for src, cc, hu, wws in chains:
            mt = mask_tag(src, cc)
            try:
                feats, m = self.organ(vol, hu, src, cc, wws)
            except Exception as e:  # noqa: BLE001  (e.g. a missing mask source for one volume)
                if is_device_error(e):
                    raise
                meta[f"organ__{mt}__{hu}"] = {"error": f"{type(e).__name__}: {e}"}
                continue
            meta[f"organ__{mt}__{hu}"] = m
            for (w, win), f in feats.items():
                for o in ORGANS:
                    res[f"o__{mt}__{hu}__{w}__{win}__{o}"] = f.get(o, np.full(256, np.nan, np.float32))
        for path, hu in CAL_WCT:
            mx, av = self.wholect(vol, path, hu)
            if mx is not None:
                res[f"w__{path}__{hu}__max"], res[f"w__{path}__{hu}__avg"] = mx, av
        return res, meta

    def prod(self, vol):
        s = self.args.sel
        so, sw = s["organ"], s["wholect"]
        try:
            feats, m = self.organ(vol, so["hu"], so["masks"], so["cc"], [(so["weights"], so["window"])])
        except Exception as e:  # noqa: BLE001  unusable/missing mask -> all organs zero-filled, counted by build_index
            if self.dump is not None or self.args.dry_run or is_device_error(e):
                raise
            ctrate.log(f"  organ path failed for {vol.volume}: {type(e).__name__}: {e} -> zero-filled organs")
            feats, m = {}, {"organ_error": f"{type(e).__name__}: {e}"}
        f = feats.get((so["weights"], so["window"]), {})
        res = {o: f.get(o, np.zeros(256, np.float32)).astype(np.float32) for o in ORGANS}
        res["present"] = np.array([o in f for o in ORGANS])
        mx, av = self.wholect(vol, sw["path"], sw["hu"])
        if mx is not None:
            res["ct_clip_max"], res["ct_clip_avg"] = mx.astype(np.float32), av.astype(np.float32)
        return res, {"volume": vol.volume, **vol.info, **m, "organ_variant": so, "wholect_variant": sw,
                     "selection_digest": markers.sel_digest(s)}


def main():
    ap = argparse.ArgumentParser()
    ctrate.add_common_args(ap)
    ap.add_argument("--cohort", choices=("ctrate", "inhouse"), required=True)
    ap.add_argument("--mode", choices=("calib", "prod"), required=True)
    ap.add_argument("--selection", help="calibrate.py selection.json (prod)")
    ap.add_argument("--calib-n", type=int, default=100)
    ap.add_argument("--dump-inputs", default=None)
    ap.add_argument("--device", default=None)
    V.add_volumes_file(ap)
    args = V.apply_volumes_file(ap.parse_args())
    import torch
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.dump_inputs and args.cohort == "inhouse" and not os.environ.get("ADARAG_INHOUSE_MANIFEST"):
        sys.exit("--dump-inputs is for CT-RATE / synthetic test cohorts only (in-house derived images stay in the "
                 "restricted tree)")
    args.sel = json.loads(Path(args.selection).read_text()) if args.mode == "prod" else None
    if args.mode == "calib":
        if args.cohort != "ctrate":
            sys.exit("calibration runs on CT-RATE only (needs the authors' released embeddings)")
        vols = args.volumes.split(",") if args.volumes else ctrate.select(V.calib_subset(args.calib_n), args.limit, args.shard)
    else:
        vols = V.volumes(args.cohort, args)
    if args.cohort == "inhouse":
        preflight_inhouse(args)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # production marker (launcher done check): removed now, rewritten only if this run ends within tolerance
    mark = markers.feat_marker(out, args.shard) if (args.mode == "prod" and not args.volumes and not args.limit) else None
    if mark is not None and not args.dry_run:
        markers.clear(mark)
    digest = markers.sel_digest(args.sel) if args.mode == "prod" else None
    flip_of = (lambda v: None)
    zfix_sha = None
    if args.cohort == "inhouse":
        from inhouse_rerun import orient
        flip_of = (lambda v: bool(orient.flip_z(Path(str(v)).name)))
        zfix_sha = markers.file_sha256(orient.TABLE)

    def have(v):
        p = out / f"{V.stem(v)}.npz"
        return p.exists() and (digest is None or npz_recipe_ok(p, digest, flip_of(v)))

    todo = [v for v in vols if not have(v)]
    stale = [v for v in todo if (out / f"{V.stem(v)}.npz").exists()]
    ctrate.log(f"{args.cohort}/{args.mode}: {len(vols)} volumes, {len(todo)} to do -> {out} (device {device})"
               + (f"; {len(stale)} existing NPZs from another recipe / orientation decision are recomputed"
                  if stale else ""))
    ex = Extractor(args, device)
    fails = consec = 0
    for i, v in enumerate(todo):
        t0 = time.time()
        try:
            for attempt in range(OOM_TRIES):
                try:
                    vol = V.Volume(args.cohort, v)
                    res, meta = ex.calib(vol) if args.mode == "calib" else ex.prod(vol)
                    break
                except Exception as e:  # noqa: BLE001
                    vol = res = meta = None
                    if device.type == "cuda" and is_oom(e) and attempt + 1 < OOM_TRIES:
                        ctrate.log(f"[{i + 1}/{len(todo)}] CUDA OOM on {v} (attempt {attempt + 1}/{OOM_TRIES}; GPU "
                                   f"shared with other jobs?) -> retry in {OOM_WAIT_S}s")
                        import gc
                        gc.collect()
                        torch.cuda.empty_cache()
                        time.sleep(OOM_WAIT_S)
                        continue
                    raise
            meta["seconds"] = round(time.time() - t0, 1)
            if not args.dry_run:
                save_npz(out / f"{V.stem(v)}.npz", meta=np.array(json.dumps(meta)), **res)
            consec = 0
            pres = [o for o, p in zip(ORGANS, res["present"]) if p] if "present" in res else ""
            ctrate.log(f"[{i + 1}/{len(todo)}] {v} {meta['seconds']}s {pres}")
        except Exception as e:  # noqa: BLE001
            fails += 1
            consec += 1
            ctrate.log(f"[{i + 1}/{len(todo)}] FAILED {v}: {type(e).__name__}: {e}")
            traceback.print_exc()
            if consec >= 5:
                ctrate.log("5 consecutive failures -> abort")
                return 1
        finally:
            if device.type == "cuda":
                torch.cuda.empty_cache()
    left = [v for v in vols if not have(v)]
    ctrate.log(f"done: {len(vols) - len(left)}/{len(vols)} volumes have features ({fails} failures this run)")
    if left:
        ctrate.log(f"without features: {left[:20]}{' ...' if len(left) > 20 else ''}")
    # a handful of unreadable volumes must not block the arm (build_index / the merge report coverage); more is a bug
    ok = args.dry_run or len(left) <= max(2, int(0.01 * len(vols)))
    if ok and mark is not None and not args.dry_run:
        markers.write(mark, selection=digest, zfix_sha256=zfix_sha, n=len(vols), n_left=len(left), left=left[:50])
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
