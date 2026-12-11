"""Volume, HU and organ-mask loading shared by the AdaRAG-CT feature extractors, for CT-RATE (calibration, adaragct_8b_ours)
and the in-house cohort ("inhouse"). One code path for both cohorts:

  image  CT-RATE: nibabel header as is.  in-house: inhouse_rerun.orient.load (per-volume z-direction fix from zfix.tsv).
         Then every volume is reordered to L,P,S from its (corrected) affine -- the voxel order of the CT-RATE files the
         authors' features were computed from (CT-RATE val is uniformly L,P,S, so this is a no-op there; in-house L,P,I /
         PRS / ALI / RAS ... files are permuted/flipped by the affine). Never as_closest_canonical (RAS).
  HU     'asis'       the NIfTI values (both cohorts are int16 HU on disk; CONTRACT.md rule zero).
         'meta_guard' slope*x+intercept unless the result is physically impossible (max < -500 or mean < -2000; the
                      run_ct_chat.py guard): CT-RATE uses validation_metadata.csv (-1024 -> shifted, -8192 -> skipped);
                      in-house has no metadata and gets the CT-RATE majority value (slope 1, intercept -1024), i.e. the
                      same shift the authors' pipeline would have applied. Selected only if calibration says so.
         (Unconditional rescale is excluded: it would collapse all 426 intercept -8192 CT-RATE val volumes to one constant
         input, but the released embeddings of those volumes are as diverse as the rest; see calibrate.py.)
  masks  fVLM resize.py:131-151 4-organ merge: 1 lung (5 lobes), 2 heart (+ left atrial appendage), 3 esophagus, 4 aorta.
         'ts'     CT-RATE TotalSegmentator per-organ files (/workspace/data/ct_rate/masks/ct_rate_val/<vol>/), native grid.
         'vista'  VISTA3D (NV-Segment-CT) multilabels: 28-32 lobes, 115 heart, 108 LAA, 11 esophagus, 6 aorta. CT-RATE:
                  /workspace/data/ct_rate/vista_multilabels/ct_rate_val (native grid, correctly oriented). In-house: the
                  vista_zfix re-run on orientation-corrected input (inhouse_rerun/vista_labels.py label_path(accnr));
                  never the old /workspace/data labels (made on upside-down input for the flipped volumes).
         cc       'raw' or 'cc1pct' (drop connected components < 1% of the organ's voxels: VISTA strays inflate the
                  bounding boxes that drive both crops).
"""
from __future__ import annotations

import csv
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import nibabel as nib
from nibabel import orientations as O

HERE = Path(__file__).resolve().parent
EB = HERE.parent
sys.path.insert(0, str(EB))
from common import cohort as _cohort  # noqa: E402
from common import ctrate as _ctrate  # noqa: E402

LPS = O.axcodes2ornt(("L", "P", "S"))
ORGANS = ("lung", "heart", "esophagus", "aorta")
TS_DIR = Path("/workspace/data/ct_rate/masks/ct_rate_val")
CT_VISTA_DIR = Path("/workspace/data/ct_rate/vista_multilabels/ct_rate_val")
# merge order = fVLM resize.py class_map id order (later labels overwrite earlier ones where masks overlap)
TS_ORDER = [("lung_upper_lobe_left", 1), ("lung_lower_lobe_left", 1), ("lung_upper_lobe_right", 1),
            ("lung_middle_lobe_right", 1), ("lung_lower_lobe_right", 1), ("esophagus", 3), ("heart", 2), ("aorta", 4),
            ("atrial_appendage_left", 2)]
VISTA_ORDER = [(28, 1), (29, 1), (30, 1), (31, 1), (32, 1), (11, 3), (115, 2), (6, 4), (108, 2)]
INHOUSE_INTERCEPT = -1024.0

if os.environ.get("ADARAG_INHOUSE_MANIFEST"):          # tests: synthetic in-house cohort
    _cohort.MANIFESTS["inhouse"] = Path(os.environ["ADARAG_INHOUSE_MANIFEST"])


def stem(volume):
    v = Path(str(volume)).name
    return v[:-7] if v.endswith(".nii.gz") else v


def add_volumes_file(ap):
    ap.add_argument("--volumes-file", default=None,
                    help="one VolumeName per line (in-house names may start with '-': never pass them on the command line)")
    return ap


def apply_volumes_file(args):
    """--volumes-file -> args.volumes (the comma list common.ctrate/cohort understand). A volume list never writes the
    production completion markers (markers.py: only full shards do)."""
    if getattr(args, "volumes_file", None):
        vols = [l.strip() for l in Path(args.volumes_file).read_text(encoding="utf-8").splitlines() if l.strip()]
        if not vols or any("," in v for v in vols):
            raise SystemExit(f"--volumes-file {args.volumes_file}: empty, or a name contains ','")
        args.volumes = ",".join(vols)
    return args


def volumes(cohort, args):
    """--volumes / --shard / --limit on the cohort's list (CT-RATE: the 1,564 eval volumes; inhouse: the manifest)."""
    if cohort == "ctrate":
        return _ctrate.resolve_volumes(args)
    return _cohort.volumes(cohort, args)


def all_volumes(cohort):
    return _ctrate.eval_volumes() if cohort == "ctrate" else list(_cohort._load(cohort))


def image_path(cohort, volume):
    return _ctrate.volume_path(volume) if cohort == "ctrate" else _cohort.path(cohort, volume)


def load_native(cohort, volume):
    """nibabel image on its native voxel grid with the anatomically correct affine."""
    p = image_path(cohort, volume)
    if cohort == "ctrate":
        return nib.load(str(p))
    from inhouse_rerun import orient                  # raises if the zfix table is missing / lacks the volume
    return orient.load(p, Path(str(volume)).name)


def lps_ornt(affine):
    return O.ornt_transform(O.io_orientation(affine), LPS)


def to_lps(arr, affine):
    """Array in native voxel order + its affine -> (array in L,P,S voxel order, affine of that array)."""
    ornt = lps_ornt(affine)
    out = O.apply_orientation(arr, ornt)
    aff = affine @ O.inv_ornt_aff(ornt, arr.shape[:3])
    return np.ascontiguousarray(out), aff


def spacing_of(affine):
    return np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(0))


class Volume:
    """One CT in L,P,S voxel order. .hu int16 array (X,Y,Z), .affine, .spacing (mm, per array axis), .info."""

    def __init__(self, cohort, volume):
        self.cohort, self.volume, self.stem = cohort, volume, stem(volume)
        img = load_native(cohort, volume)
        self.native_shape = tuple(img.shape[:3])
        self.native_affine = np.asarray(img.affine, dtype=np.float64)
        raw = np.asanyarray(img.dataobj)
        if raw.ndim != 3:
            raw = raw.reshape(raw.shape[:3])
        self.hu, self.affine = to_lps(raw, self.native_affine)
        self.spacing = spacing_of(self.affine)
        self._mask_cache = {}
        self.info = {"axcodes_native": "".join(O.aff2axcodes(self.native_affine)),
                     "shape_lps": list(self.hu.shape), "spacing": [round(float(s), 5) for s in self.spacing],
                     "dtype": str(raw.dtype), "hu_ok": bool(_ctrate.hu_sanity(self.hu[::4, ::4, ::4]))}
        if cohort != "ctrate":
            from inhouse_rerun import orient
            self.info["flip_z"] = bool(orient.flip_z(Path(str(volume)).name))
            self.info["axcodes_header"] = "".join(O.aff2axcodes(nib.load(str(image_path(cohort, volume))).affine))

    # ---- HU ----------------------------------------------------------------------------------------------------
    def rescale(self):
        if self.cohort == "ctrate":
            m = _ctrate.metadata_row(Path(self.volume).name)
            return float(m["RescaleSlope"]), float(m["RescaleIntercept"])
        return 1.0, INHOUSE_INTERCEPT

    def hu_variant(self, variant, dtype=np.float64):
        x = self.hu.astype(dtype)
        if variant == "asis":
            return x
        if variant == "meta_guard":
            slope, inter = self.rescale()
            y = slope * x + inter
            if y.max() < -500 or y.mean() < -2000:        # run_ct_chat.py guard: already HU
                return x
            return y
        if variant == "zflip_asis":                        # control only: upside-down input
            return x[:, :, ::-1].copy()
        raise ValueError(variant)

    # ---- masks -------------------------------------------------------------------------------------------------
    def organ_mask(self, source, cc="raw"):
        """4-label organ mask on this volume's L,P,S grid (uint8)."""
        if source not in ("ts", "vista"):
            raise ValueError(source)
        if source not in self._mask_cache:
            self._mask_cache[source] = self._ts_native() if source == "ts" else self._vista_native()
        m, _ = to_lps(self._mask_cache[source], self.native_affine)
        if m.shape != self.hu.shape:
            raise RuntimeError(f"mask/image grid mismatch {m.shape} vs {self.hu.shape}")
        return clean_components(m) if cc == "cc1pct" else m

    def _ts_native(self):
        if self.cohort != "ctrate":
            raise ValueError("TotalSegmentator masks exist only for CT-RATE val")
        d = TS_DIR / self.stem
        out = np.zeros(self.native_shape, np.uint8)
        for name, lab in TS_ORDER:
            p = d / f"{name}.nii.gz"
            if not p.is_file():
                continue
            mi = nib.load(str(p))
            _check_grid(mi, self.native_shape, self.native_affine, p)
            out[np.asanyarray(mi.dataobj) > 0] = lab
        return out

    def _vista_native(self):
        if self.cohort == "ctrate":
            p = CT_VISTA_DIR / self.stem / f"{self.stem}_trans.nii.gz"
            raw_aff = self.native_affine
        else:
            p = vista_label_path(self.stem)
            raw_aff = nib.load(str(image_path(self.cohort, self.volume))).affine
        li = nib.load(str(p))
        lab = np.asanyarray(li.dataobj)
        lab = align_to_native(lab, np.asarray(li.affine, float), self.native_shape, self.native_affine,
                              np.asarray(raw_aff, float), p)
        lut = np.zeros(max(int(lab.max()), max(v for v, _ in VISTA_ORDER)) + 1, np.uint8)
        for vid, o in VISTA_ORDER:                       # one label per voxel in a multilabel map: order is moot
            lut[vid] = o
        return lut[np.asarray(lab).astype(np.int64, copy=False) if lab.dtype.kind != "u" else lab]


def _check_grid(img, shape, affine, p):
    if tuple(img.shape[:3]) != tuple(shape) or not np.allclose(img.affine, affine, atol=1e-2):
        raise RuntimeError(f"{p}: grid {img.shape} differs from the image {shape}")


def vista_label_path(accnr):
    """In-house VISTA labels from the vista_zfix re-run (orientation-corrected input). ADARAG_VISTA_LABELS overrides
    with a template containing {accnr} (tests)."""
    t = os.environ.get("ADARAG_VISTA_LABELS")
    if t:
        return Path(t.format(accnr=accnr))
    from inhouse_rerun import vista_labels
    return Path(vista_labels.label_path(accnr))


def align_to_native(lab, lab_aff, shape, aff, raw_aff, p):
    """Label array -> the image's native voxel grid.
    (1) same grid as the native image, header either corrected or raw (voxel data aligned either way) -> as is;
    (2) any other grid with a meaningful affine (e.g. labels written on a reoriented/resampled grid with the corrected
        affine) -> nearest-neighbour resampling through world coordinates; >= 95% of the image must fall inside the
        label grid, else the label is refused (a dummy affine would silently misplace every organ)."""
    if tuple(lab.shape[:3]) == tuple(shape) and (np.allclose(lab_aff, aff, atol=1e-2) or np.allclose(lab_aff, raw_aff, atol=1e-2)):
        return np.asarray(lab)
    from scipy import ndimage
    m = np.linalg.inv(lab_aff) @ aff                     # native image voxel -> label voxel
    corners = np.array([[i, j, k, 1] for i in (0, shape[0] - 1) for j in (0, shape[1] - 1) for k in (0, shape[2] - 1)]).T
    lc = (m @ corners)[:3]
    lo, hi, s = lc.min(1) - 0.5, lc.max(1) + 0.5, np.array(lab.shape[:3], float)
    cover = float(np.prod(np.clip(np.minimum(hi, s - 0.5) - np.maximum(lo, -0.5), 0, None) / (hi - lo)))
    if cover < 0.95:
        raise RuntimeError(f"{p}: label grid covers only {cover:.0%} of the image; refusing")
    return ndimage.affine_transform(np.asarray(lab), m[:3, :3], offset=m[:3, 3], output_shape=tuple(shape), order=0,
                                    mode="constant", cval=0).astype(np.asarray(lab).dtype)


def clean_components(m, frac=0.01):
    from scipy import ndimage
    out = m.copy()
    for lab in range(1, 5):
        sel = m == lab
        n = int(sel.sum())
        if not n:
            continue
        cc, k = ndimage.label(sel)
        if k <= 1:
            continue
        sizes = ndimage.sum_labels(sel, cc, index=np.arange(1, k + 1))
        drop = np.isin(cc, np.where(sizes < frac * n)[0] + 1)
        out[drop] = 0
    return out


@lru_cache(maxsize=1)
def calib_subset(n=100):
    """Deterministic CT-RATE calibration subset: n of the eval volumes that the authors' visd NPZ covers and that have
    TS and VISTA masks, evenly spaced over the sorted list."""
    bundle = Path(os.environ.get("ADARAG_BUNDLE", EB / "_work/hf_adaragct"))
    ids = set(str(s) for s in np.load(bundle / "data/embeddings/visd_boost/valid_embeds.npz")["sample_ids"])
    ok = [v for v in sorted(_ctrate.eval_volumes()) if v in ids and (TS_DIR / stem(v)).is_dir()
          and (CT_VISTA_DIR / stem(v) / f"{stem(v)}_trans.nii.gz").is_file()]
    idx = np.linspace(0, len(ok) - 1, n).round().astype(int)
    return [ok[i] for i in sorted(set(idx.tolist()))]


def read_tsv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))
