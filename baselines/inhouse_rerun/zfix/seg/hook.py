"""The orientation hook that patchrun.py injects (as the global `_ZFIX`) into the effusion / LUNA16 runners.

Three calls are added to the runner source (patchrun.PATCHES), nothing else changes:
  img = _ZFIX.fix_image(img, nifti)   in read_vol, right after the NIfTI is read (ISA-L or nibabel branch) and BEFORE the
                                      runner's header-based img.as_reoriented(io_orientation(img.affine)): the image gets
                                      the corrected affine of inhouse_rerun/orient.py (flip_z=1: third direction column
                                      negated; voxel data untouched), exactly what orient.load(path, volume) returns. The
                                      runner's own reorientation then gives the CT-RATE anatomical layout, and its writers
                                      save the masks with the corrected affine (effusion: nnU-Net write_seg back to the
                                      corrected axis order; nodules: the RAS grid of the corrected image).
  _ZFIX.observe(nifti, img, reo, arr, layout)   right after the model-input array is built: one provenance row per
                                      volume (flip_z applied, header / corrected / model-input axis codes, model-input
                                      shape, zfix sha256). ZFIX_SEG_SIGNATURE=anat (the smoke jobs) adds an anatomical
                                      orientation signature OF THE MODEL INPUT: the VISTA label of the volume
                                      (vista_labels.load_checked against the corrected image) put through the same
                                      reorientation / transpose as the CT, and the relative position of liver, lungs,
                                      trachea, heart and upper / lower lobes along the model's superior axis.
  _ZFIX.ready(locals())               in main(), after the model is loaded and before the manifest is read: refuses any
                                      argument that differs from the stored recipe (recipe.EXPECT), writes the run
                                      record; in test mode (ZFIX_SEG_TEST=closures) it hands main()'s locals (read_vol,
                                      prep_gpu, write_masks / write_outputs, ...) to the test instead of running.
A volume outside the orientation table raises in fix_image (the runner records it as a failed volume): no silent
fallback to the raw header. Env: ZFIX_SEG_PROV (provenance TSV, appended), ZFIX_SEG_RUNREC (run record JSON),
ZFIX_SEG_SIGNATURE (basic | anat), ZFIX_SEG_TEST ("" | closures | run), ZFIX_SEG_TEST_DEVICE (cpu), plus orient.py's
INHOUSE_ZFIX_TABLE and vista_labels.py's VISTA_* overrides.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

_EB = next(p for p in Path(__file__).resolve().parents if (p / "inhouse_rerun" / "jobspec.py").is_file())
if str(_EB) not in sys.path:
    sys.path.append(str(_EB))          # appended: never shadows the runner's own imports
from inhouse_rerun import orient  # noqa: E402

from . import recipe  # noqa: E402

PROV_COLS = ["accnr", "VolumeName", "kind", "flip_z", "header", "corrected", "input_axcodes", "input_layout",
             "input_shape", "s_axis", "s_world_step_mm", "sig_liver", "sig_lungs", "sig_trachea", "sig_heart", "sig_upper",
             "sig_lower", "sig_upright", "sig_lobes_ok", "sig_error", "zfix_sha256", "time"]
SIG_GROUPS = {"liver": [1], "lungs": [28, 29, 30, 31, 32], "trachea": [57], "heart": [115], "upper": [28, 30],
              "lower": [29, 32]}
SIG_MIN_VOX = 50


class ReadyCapture(Exception):
    """Raised by ready() in test mode: carries main()'s locals (the runner's real closures)."""

    def __init__(self, ns):
        super().__init__("zfix_seg test capture")
        self.ns = ns


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def axcodes(aff) -> str:
    import nibabel as nib
    return "".join(str(c) for c in nib.aff2axcodes(aff))


def corrected_image(img, volume):
    """orient.load(path, volume) for an image that is already in memory (the runners build it from ISA-L bytes):
    same affine, same header copy, same sform/qform codes. Raw image back when flip_z == 0."""
    import nibabel as nib
    if not orient.flip_z(volume):
        return img
    aff = orient.fix_affine(img.affine, volume)
    hdr = img.header.copy()
    out = nib.Nifti1Image(img.dataobj, aff, hdr)
    out.set_sform(aff, code=max(int(hdr["sform_code"]), 1))
    out.set_qform(aff, code=max(int(hdr["qform_code"]), 1))
    return out


def model_frame_signature(label_arr, shape, layout):
    """Relative position (0 = first index, 1 = last) of organ groups along the model input's superior axis.
    label_arr: VISTA label already reoriented like the CT (RAS, x,y,z); layout 'zyx' = the effusion runner's transpose."""
    import numpy as np
    L = label_arr.transpose(2, 1, 0) if layout == "zyx" else label_arr
    if tuple(L.shape) != tuple(shape):
        raise ValueError(f"label in model frame {tuple(L.shape)} != model input {tuple(shape)}")
    s = 0 if layout == "zyx" else 2
    n = L.shape[s]
    counts = np.stack([np.bincount(np.take(L, k, axis=s).ravel(), minlength=256)[:256] for k in range(n)])
    pos = np.arange(n, dtype=np.float64) / max(1, n - 1)
    out = {}
    for g, ids in SIG_GROUPS.items():
        c = counts[:, ids].sum(1).astype(np.float64)
        out[f"sig_{g}"] = round(float((c * pos).sum() / c.sum()), 4) if c.sum() >= SIG_MIN_VOX else None
    lv, lu, tr = out["sig_liver"], out["sig_lungs"], out["sig_trachea"]
    out["sig_upright"] = None if lv is None or lu is None else int(lu > lv and (tr is None or tr > lv))
    up, lo = out["sig_upper"], out["sig_lower"]
    out["sig_lobes_ok"] = None if up is None or lo is None else int(up > lo)
    return out


class Hook:
    def __init__(self, kind: str):
        if kind not in recipe.ORIG:
            raise ValueError(kind)
        self.kind = kind
        self.mode = os.environ.get("ZFIX_SEG_TEST", "")
        self.signature = os.environ.get("ZFIX_SEG_SIGNATURE", "basic")
        self.prov = os.environ.get("ZFIX_SEG_PROV") or None
        self.runrec = os.environ.get("ZFIX_SEG_RUNREC") or None
        self.TEST_DEVICE = os.environ.get("ZFIX_SEG_TEST_DEVICE", "cpu")
        self.zfix_sha256 = sha256_file(orient.TABLE)
        self._lock = threading.Lock()
        self._raw = {}
        self.records = []
        self.args = None

    # ------------------------------------------------------------------------------------------------ in read_vol
    def fix_image(self, img, nifti):
        vol = Path(str(nifti)).name
        flip = orient.flip_z(vol)          # KeyError for a volume outside the table: that volume fails, loudly
        with self._lock:
            self._raw[str(nifti)] = (axcodes(img.affine), bool(flip))
        return corrected_image(img, vol)

    def observe(self, nifti, img, reo, arr, layout):
        vol = Path(str(nifti)).name
        raw_codes, flip = self._raw.get(str(nifti), ("?", None))
        s = 0 if layout == "zyx" else 2
        rec = {"accnr": orient.accnr_of(vol), "VolumeName": vol, "kind": self.kind,
               "flip_z": "" if flip is None else int(flip), "header": raw_codes, "corrected": axcodes(img.affine),
               "input_axcodes": axcodes(reo.affine), "input_layout": layout,
               "input_shape": "x".join(str(int(x)) for x in arr.shape), "s_axis": s,
               "s_world_step_mm": round(float(reo.affine[2, 2]), 4),
               "zfix_sha256": self.zfix_sha256, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if self.signature == "anat":
            try:
                from inhouse_rerun import vista_labels as VL
                from nibabel.orientations import io_orientation
                lab = VL.load_checked(vol, img)                     # NIfTI grid + corrected affine, else raises
                lr = lab.as_reoriented(io_orientation(lab.affine))  # the runner's own reorientation call
                import numpy as np
                rec.update(model_frame_signature(np.asarray(lr.dataobj), arr.shape, layout))
            except Exception as e:  # noqa: BLE001
                rec["sig_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        with self._lock:
            self.records.append(rec)
            if self.prov:
                p = Path(self.prov)
                p.parent.mkdir(parents=True, exist_ok=True)
                new = not p.is_file() or p.stat().st_size == 0
                with open(p, "a", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=PROV_COLS, delimiter="\t", extrasaction="ignore")
                    if new:
                        w.writeheader()
                    w.writerow({k: ("" if rec.get(k) is None else rec.get(k)) for k in PROV_COLS})

    # ------------------------------------------------------------------------------------------------ in main()
    def ready(self, ns):
        a = ns.get("a")
        self.args = {k: v for k, v in vars(a).items()} if a is not None else {}
        bad = {}
        for k, want in recipe.EXPECT[self.kind].items():
            have = self.args.get(k, "<missing>")
            same = (abs(float(have) - float(want)) < 1e-9 if isinstance(want, float) and isinstance(have, (int, float))
                    and not isinstance(have, bool) else have == want)
            if not same:
                bad[k] = (have, want)
        if bad:
            raise SystemExit(f"[zfix_seg] REFUSING: arguments differ from the stored recipe (have, want): {bad}")
        self.write_runrec(stage="ready")
        if self.mode == "closures":
            raise ReadyCapture(dict(ns))

    def write_runrec(self, **extra):
        if not self.runrec:
            return
        r = {"kind": self.kind, "orig": recipe.ORIG[self.kind], "orig_sha256": recipe.ORIG_SHA256[self.kind],
             "zfix_table": str(orient.TABLE), "zfix_sha256": self.zfix_sha256, "args": self.args,
             "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""), "host": socket.gethostname(),
             "pid": os.getpid(), "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_observed": len(self.records)}
        r.update(extra)
        p = Path(self.runrec)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.name}.tmp{os.getpid()}")
        tmp.write_text(json.dumps(r, indent=1, default=str) + "\n", encoding="utf-8")
        os.replace(tmp, p)
