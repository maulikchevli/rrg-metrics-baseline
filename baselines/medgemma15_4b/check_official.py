#!/usr/bin/env python
"""Equality check: the official notebook's DICOM path vs infer.py's NIfTI path (CPU only).

The official CT recipe reads a DICOM series. CT-RATE ships NIfTI, so for each volume this
script writes the NIfTI back out as a DICOM series and runs the notebook's own code on it
(executed verbatim by official_ct.py):
  cell  9  pydicom.Dataset.from_json(DICOMweb metadata) -> sort by InstanceNumber -> 85 slices
  cell 10  pydicom.dcmread + pydicom.pixels.apply_rescale(pixel_array, ds) -> HU
  cell 12  window() + round -> uint8 RGB;  cell 14 _encode() + messages
  cell 19  processor.apply_chat_template(..., tokenize=True)
and compares every intermediate with infer.build_inputs (the runner's path): selected
slices, HU arrays, uint8 RGB slices, JPEG data URIs, input_ids / attention_mask /
token_type_ids / pixel_values.

Synthetic series = what the scanner export would look like: standard axial
ImageOrientationPatient [1,0,0,0,1,0], ImagePositionPatient from the NIfTI affine,
PixelSpacing from the header, InstanceNumber 1 = most superior slice (cranio-caudal, the
order of the notebook's own example), stored value = (HU - RescaleIntercept) / RescaleSlope
with the validation_metadata.csv intercept (-1024 or -8192). apply_rescale then recovers HU,
so the comparison also shows that skipping the rescale on the already-HU NIfTI (the
sanctioned deviation) is exactly the identity on the official path.

Also reported (INFO only): the serving container's default CT window
(python/data_accessors/local_file_handlers/generic_dicom_handler.py L245-250, green channel
[135, 215] HU) against the notebook / tech-report window (green [-135, 215] HU), and that
the notebook's extra AutoProcessor kwargs do not change pixel_values.

    python check_official.py --volumes valid_1000_a_1.nii.gz,valid_1004_a_1.nii.gz
"""
from __future__ import annotations

import argparse
import ast
import io
import random
import sys
import typing
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import infer  # noqa: E402
from common.ctrate import add_common_args, metadata_row, resolve_volumes, volume_path  # noqa: E402
from official_ct import OfficialCT  # noqa: E402

DEFAULT_VOLUMES = "valid_1000_a_1.nii.gz,valid_1001_a_1.nii.gz,valid_1004_a_1.nii.gz,valid_1009_a_1.nii.gz"


def synthetic_series(volume_name):
    """NIfTI -> (DICOMweb-style JSON metadata per instance, download(instance) -> DICOM bytes)."""
    import nibabel as nib
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

    data, _ = infer.load_volume_lps(volume_name)        # (i=L, j=P, k=S), HU
    img = nib.load(str(volume_path(volume_name)))
    meta = metadata_row(volume_name)
    intercept, slope = float(meta["RescaleIntercept"]), float(meta["RescaleSlope"])
    zx, zy = (float(z) for z in img.header.get_zooms()[:2])
    n = data.shape[2]
    study, series = generate_uid(), generate_uid()
    uid_of_k = {k: generate_uid() for k in range(n)}
    k_of_uid = {u: k for k, u in uid_of_k.items()}

    def ipp(k):  # DICOM LPS position of pixel (r=0, c=0) of slice k
        ras = img.affine @ np.array([0.0, 0.0, float(k), 1.0])
        return [float(-ras[0]), float(-ras[1]), float(ras[2])]

    metadata = []
    for k in range(n):  # DICOMweb returns instances unordered; shuffled below
        metadata.append({
            "00080016": {"vr": "UI", "Value": [CTImageStorage]},
            "00080018": {"vr": "UI", "Value": [uid_of_k[k]]},
            "00080060": {"vr": "CS", "Value": ["CT"]},
            "0020000D": {"vr": "UI", "Value": [study]},
            "0020000E": {"vr": "UI", "Value": [series]},
            "00200013": {"vr": "IS", "Value": [n - k]},  # 1 = most superior
            "00200032": {"vr": "DS", "Value": ipp(k)},
        })
    random.Random(0).shuffle(metadata)

    def download(instance):
        k = k_of_uid[instance.SOPInstanceUID]
        hu = data[:, :, k].T.astype(np.float64)
        stored = np.round((hu - intercept) / slope)
        assert stored.min() >= -32768 and stored.max() <= 32767
        ds = Dataset()
        ds.file_meta = FileMetaDataset()
        ds.file_meta.MediaStorageSOPClassUID = CTImageStorage
        ds.file_meta.MediaStorageSOPInstanceUID = uid_of_k[k]
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.SOPClassUID, ds.SOPInstanceUID, ds.Modality = CTImageStorage, uid_of_k[k], "CT"
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.InstanceNumber = study, series, n - k
        ds.ImagePositionPatient, ds.ImageOrientationPatient = ipp(k), [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing = [zy, zx]
        ds.Rows, ds.Columns = int(hu.shape[0]), int(hu.shape[1])
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleIntercept, ds.RescaleSlope, ds.RescaleType = intercept, slope, "HU"
        ds.PixelData = stored.astype("<i2").tobytes()
        buf = io.BytesIO()
        pydicom.dcmwrite(buf, ds, enforce_file_format=True)
        return buf.getvalue()

    return metadata, download, k_of_uid


def serving_default_window():
    """RGBWindow default of the serving container, exec'd from its source (no heavy imports)."""
    src = (infer.CLONE / "python/data_accessors/local_file_handlers/generic_dicom_handler.py").read_text()
    keep = []
    for node in ast.parse(src).body:
        names = {t.id for t in getattr(node, "targets", []) if isinstance(t, ast.Name)}
        if names & {"_UINT8_TYPE", "_UINT16_TYPE", "_MEDGEMMA_1_CT_DEFAULT_WINDOW"} or (
                isinstance(node, ast.ClassDef) and node.name in ("ImageTransform", "TraditionalWindow", "RGBWindow")):
            keep.append(node)
    import abc
    ns = {"np": np, "abc": abc, "Optional": typing.Optional, "Union": typing.Union}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "<generic_dicom_handler>", "exec"), ns)
    return ns["_MEDGEMMA_1_CT_DEFAULT_WINDOW"]


def check_volume(official, processor, volume_name, plain_processor=None, serving_window=None):
    import pydicom
    import torch
    res = {}
    # --- runner path (infer.py) --------------------------------------------------------
    item = infer.build_inputs(volume_name, processor)
    nifti_slices, ks = infer.dicom_like_slices(infer.load_volume_lps(volume_name)[0])
    # --- official notebook path on the synthetic DICOM series --------------------------
    metadata, download, k_of_uid = synthetic_series(volume_name)
    dicom_instances = [pydicom.Dataset.from_json(i) for i in metadata]     # cell 9 L232
    dicom_instances = official.select_instances(dicom_instances)          # cell 9 L234-239
    ks_official = [k_of_uid[i.SOPInstanceUID] for i in dicom_instances]
    hu_official = official.read_hu_slices(dicom_instances, download)      # cell 10
    norm_official = official.window_slices(hu_official)                   # cell 12
    msgs_official = official.build_messages(norm_official, infer.INSTRUCTION, infer.QUERY_TEXT)  # cell 14
    inputs_official = official.tokenize(processor, msgs_official)         # cell 19

    res["selected slices equal"] = ks_official == item["ks"] == ks
    res["HU equal (apply_rescale vs stored NIfTI)"] = all(
        np.array_equal(a, b) for a, b in zip(hu_official, nifti_slices)) and len(hu_official) == len(nifti_slices)
    res["HU dtype official/runner"] = f"{hu_official[0].dtype}/{nifti_slices[0].dtype}"
    res["uint8 RGB slices equal"] = all(np.array_equal(a, b) for a, b in zip(norm_official, item["normalized"]))
    uris = lambda m: [c["image"] for c in m[0]["content"] if c["type"] == "image"]  # noqa: E731
    res["JPEG data URIs equal"] = uris(msgs_official) == uris(item["messages"])
    res["messages equal"] = msgs_official == item["messages"]
    for key in ("input_ids", "attention_mask", "token_type_ids", "pixel_values"):
        res[f"{key} equal"] = bool(torch.equal(inputs_official[key], item["inputs"][key]))
    if plain_processor is not None:
        plain = official.tokenize(plain_processor, item["messages"])
        res["INFO pixel_values equal w/o notebook processor kwargs"] = bool(
            torch.equal(plain["pixel_values"], item["inputs"]["pixel_values"]))
    if serving_window is not None:
        diffs = []
        for hu, ours in zip(hu_official, norm_official):
            srv = serving_window.apply(np.round(hu).astype(np.int32)[..., None])
            diffs.append([float((srv[..., c] != ours[..., c]).mean()) for c in range(3)])
        d = np.mean(diffs, axis=0)
        res["INFO serving-container window: fraction of pixels differing R/G/B"] = (
            f"{d[0]:.4f}/{d[1]:.4f}/{d[2]:.4f}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    args = ap.parse_args()
    if not args.volumes and not args.limit and not args.shard:
        args.volumes = DEFAULT_VOLUMES
    official = OfficialCT(infer.CLONE)
    infer.OFFICIAL = official
    model_path, src = infer.resolve_model_path(None, allow_small=True)
    processor = official.load_processor(model_path)
    import transformers
    plain = transformers.AutoProcessor.from_pretrained(model_path)
    window = serving_default_window()
    print(f"processor files: {model_path} ({src})")
    ok = True
    for v in resolve_volumes(args):
        res = check_volume(official, processor, v, plain, window)
        hard = {k: r for k, r in res.items() if isinstance(r, bool) and not k.startswith("INFO")}
        ok &= all(hard.values())
        print(f"{v} [{volume_path(v).name}, RescaleIntercept {metadata_row(v)['RescaleIntercept']}]: "
              f"{'ALL EQUAL' if all(hard.values()) else 'MISMATCH'}")
        for k, r in res.items():
            print(f"    {k}: {r}")
    print("RESULT:", "official DICOM path == runner NIfTI path" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
