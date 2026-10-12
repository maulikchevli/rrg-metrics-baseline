"""Command-line interface for CoLIPri CT preprocessing.

Examples
--------
Preprocess one scan (DICOM folder or NIfTI) to a 192^3 / 2 mm NIfTI + tensor::

    colipri-preprocess run /data/scan.nii.gz out/scan.nii.gz --save-tensor

Batch-preprocess every NIfTI under a tree::

    colipri-preprocess batch /data/niftis out/ --glob '**/*.nii.gz' --workers 8

Batch-preprocess a folder of DICOM series (one series per sub-directory)::

    colipri-preprocess batch /data/dicom out/ --dicom --workers 8

Self-check the reconstructed transform (and, if installed, the official one)::

    colipri-preprocess verify
"""

from __future__ import annotations

import argparse
import sys
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_VOLUME_SUFFIXES = (".nii.gz", ".nii", ".mha", ".mhd", ".nrrd", ".nhdr")


def _strip_volume_suffix(name: str) -> str:
    for suf in _VOLUME_SUFFIXES:
        if name.endswith(suf):
            return name[: -len(suf)]
    return str(Path(name).with_suffix(""))

from .pipeline import PreprocessConfig, build_transform, preprocess_ct
from .io import list_dicom_series, save_image, save_tensor
from .transforms import (
    DEFAULT_INPUT_SIZE,
    DEFAULT_ORIENTATION,
    DEFAULT_PADDING_MODE,
    DEFAULT_SPACING,
)


# --------------------------------------------------------------------------- #
# shared config plumbing
# --------------------------------------------------------------------------- #
def _add_transform_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--pipeline", choices=["colipri", "paper"], default="colipri",
                   help="'colipri' = exact released model-input transform (default); "
                        "'paper' = offline A.2 storage transform (0.5 mm, B-spline, anti-aliased).")
    p.add_argument("--spacing", type=float, default=None,
                   help=f"Isotropic target spacing in mm (default {DEFAULT_SPACING} for colipri, 0.5 for paper).")
    p.add_argument("--input-size", type=int, default=DEFAULT_INPUT_SIZE,
                   help=f"Output cube edge in voxels (colipri pipeline only; default {DEFAULT_INPUT_SIZE}).")
    p.add_argument("--orientation", default=DEFAULT_ORIENTATION,
                   help=f"Anatomical target orientation (default {DEFAULT_ORIENTATION}).")
    p.add_argument("--padding-mode", default=DEFAULT_PADDING_MODE,
                   help="CropOrPad padding mode: 'minimum' or a number (colipri pipeline only).")


def _config_from_args(args: argparse.Namespace) -> PreprocessConfig:
    padding_mode: str | float = args.padding_mode
    try:
        padding_mode = float(args.padding_mode)
    except (TypeError, ValueError):
        pass
    spacing = args.spacing
    if spacing is None:
        spacing = DEFAULT_SPACING if args.pipeline == "colipri" else 0.5
    return PreprocessConfig(
        pipeline=args.pipeline,
        orientation=args.orientation,
        spacing=spacing,
        input_size=args.input_size,
        padding_mode=padding_mode,
    )


# --------------------------------------------------------------------------- #
# run: single scan
# --------------------------------------------------------------------------- #
def _cmd_run(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    image = preprocess_ct(args.input, config, series_uid=args.series_uid)
    out_path = Path(args.output)
    save_image(image, out_path)
    print(f"[colipri-preprocess] {args.input}  ->  {out_path}")
    print(f"    shape={tuple(image.shape)} spacing="
          f"{tuple(round(float(s), 3) for s in image.spacing)} "
          f"orientation={''.join(image.orientation)}+ "
          f"range=[{float(image.data.min()):.3f}, {float(image.data.max()):.3f}]")
    if args.save_tensor:
        t_path = out_path.parent / (_strip_volume_suffix(out_path.name) + ".pt")
        save_tensor(image, t_path)
        print(f"    tensor -> {t_path}  (shape (1, X, Y, Z))")
    return 0


# --------------------------------------------------------------------------- #
# batch: many scans (multiprocessing)
# --------------------------------------------------------------------------- #
def _worker(
    item: tuple[str, str, str | None], config: PreprocessConfig, save_tensor_flag: bool
) -> tuple[str, str, str]:
    """Preprocess one item in a subprocess. Returns (input, status, message)."""
    src, dst, series_uid = item
    try:
        # Build the transform once per process via preprocess_ct's default path.
        image = preprocess_ct(src, config, series_uid=series_uid)
        save_image(image, dst)
        if save_tensor_flag:
            t_path = Path(dst).parent / (_strip_volume_suffix(Path(dst).name) + ".pt")
            save_tensor(image, t_path)
        return (src, "ok", dst)
    except Exception as exc:  # keep the batch going; report at the end
        return (src, "error", f"{type(exc).__name__}: {exc}")


def _name_from_dir(series_dir: Path, in_root: Path) -> str:
    if series_dir == in_root:
        return in_root.name
    return "_".join(series_dir.relative_to(in_root).parts)


def _discover_batch(args: argparse.Namespace) -> list[tuple[str, str, str | None]]:
    in_root = Path(args.input)
    out_root = Path(args.output)
    items: list[tuple[str, str, str | None]] = []
    if args.dicom:
        # Group series by the folder that holds them. A folder with a single
        # series -> one output; a folder with several -> one output per series,
        # disambiguated by a short UID suffix (nothing is silently dropped).
        by_dir: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
        for uid, files in list_dicom_series(in_root):
            by_dir[str(Path(files[0]).parent)].append((uid, files))
        for parent in sorted(by_dir):
            name = _name_from_dir(Path(parent), in_root)
            entries = by_dir[parent]
            multi = len(entries) > 1
            for uid, _files in entries:
                out_name = f"{name}__{uid[-8:]}.nii.gz" if multi else f"{name}.nii.gz"
                # For single-series folders pass series_uid=None (reads the only
                # series); for multi-series folders select the exact UID.
                items.append((parent, str(out_root / out_name), uid if multi else None))
    else:
        for path in sorted(in_root.glob(args.glob)):
            if not path.is_file():
                continue
            rel = path.relative_to(in_root)
            out_name = Path(*rel.parts[:-1], _strip_volume_suffix(rel.name) + ".nii.gz")
            items.append((str(path), str(out_root / out_name), None))
    return items


def _cmd_batch(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    items = _discover_batch(args)
    if not items:
        print(f"[colipri-preprocess] no inputs found under {args.input} "
              f"({'DICOM series' if args.dicom else args.glob})", file=sys.stderr)
        return 1
    if args.skip_existing:
        items = [it for it in items if not Path(it[1]).exists()]
    print(f"[colipri-preprocess] {len(items)} scan(s), pipeline={config.pipeline}, "
          f"workers={args.workers}")

    ok = err = 0
    failures: list[tuple[str, str]] = []
    if args.workers <= 1:
        for item in items:
            src, status, msg = _worker(item, config, args.save_tensor)
            ok, err = _report(src, status, msg, ok, err, failures)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_worker, item, config, args.save_tensor): item for item in items}
            for fut in as_completed(futs):
                src, status, msg = fut.result()
                ok, err = _report(src, status, msg, ok, err, failures)

    print(f"[colipri-preprocess] done: {ok} ok, {err} failed")
    if failures:
        print("failed inputs:", file=sys.stderr)
        for src, msg in failures:
            print(f"  {src}: {msg}", file=sys.stderr)
    return 0 if err == 0 else 2


def _report(src, status, msg, ok, err, failures):
    if status == "ok":
        ok += 1
        print(f"  ok   {src} -> {msg}")
    else:
        err += 1
        failures.append((src, msg))
        print(f"  FAIL {src}: {msg}", file=sys.stderr)
    return ok, err


# --------------------------------------------------------------------------- #
# verify: reconstructed transform sanity + optional parity vs official colipri
# --------------------------------------------------------------------------- #
def _cmd_verify(args: argparse.Namespace) -> int:
    import numpy as np
    import torch
    import torchio as tio

    print(f"[verify] torchio {tio.__version__}")
    tf = build_transform(PreprocessConfig())
    print("[verify] reconstructed transform:")
    print("   ", tf)

    # Deterministic synthetic CT with anisotropic spacing and an LPS+ affine.
    g = torch.Generator().manual_seed(0)
    data = (torch.rand(1, 128, 140, 60, generator=g) * 2400 - 1200).float()
    affine = np.array([[-0.7, 0, 0, 40.0], [0, -0.7, 0, 60.0], [0, 0, 3.0, -80.0], [0, 0, 0, 1.0]])
    img = tio.ScalarImage(tensor=data, affine=affine)
    out = tf(img)
    assert tuple(out.shape) == (1, 192, 192, 192), out.shape
    assert tuple(round(float(s), 3) for s in out.spacing) == (2.0, 2.0, 2.0), out.spacing
    lo, hi = float(out.data.min()), float(out.data.max())
    assert -1.0 <= lo and hi <= 1.0, (lo, hi)
    print(f"[verify] synthetic -> shape {tuple(out.shape)}, spacing 2.0mm, "
          f"orientation {''.join(out.orientation)}+, range [{lo:.3f}, {hi:.3f}]  OK")

    # Optional: byte-for-byte parity against the installed official processor.
    try:
        from colipri import get_processor  # type: ignore
    except Exception:
        print("[verify] official `colipri` package not installed; skipping parity check.")
        print("[verify] PASSED (reconstructed transform only)")
        return 0

    proc = get_processor(image_only=True)
    ref = proc.process_images(img)[0]
    max_diff = float((ref.data.float() - out.data.float()).abs().max())
    print(f"[verify] parity vs official colipri.get_processor: max|diff| = {max_diff:g}")
    if max_diff > 1e-6:
        print("[verify] FAILED: reconstructed transform diverges from official!", file=sys.stderr)
        return 1
    print("[verify] PASSED (byte-for-byte match with official processor)")
    return 0


# --------------------------------------------------------------------------- #
# argument parser
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="colipri-preprocess",
        description="Replicate the microsoft/colipri volumetric CT preprocessing pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Preprocess a single scan.")
    p_run.add_argument("input", help="DICOM directory or volume file (.nii/.nii.gz/.mha/...).")
    p_run.add_argument("output", help="Output volume path (.nii.gz recommended).")
    p_run.add_argument("--series-uid", default=None, help="DICOM series UID (if input dir has several).")
    p_run.add_argument("--save-tensor", action="store_true", help="Also save the (1,X,Y,Z) tensor as .pt.")
    _add_transform_args(p_run)
    p_run.set_defaults(func=_cmd_run)

    p_batch = sub.add_parser("batch", help="Preprocess many scans in parallel.")
    p_batch.add_argument("input", help="Root directory to search.")
    p_batch.add_argument("output", help="Output root directory.")
    p_batch.add_argument("--glob", default="**/*.nii.gz", help="Glob for volume files (ignored with --dicom).")
    p_batch.add_argument("--dicom", action="store_true", help="Treat sub-directories as DICOM series.")
    p_batch.add_argument("--workers", type=int, default=1, help="Parallel worker processes.")
    p_batch.add_argument("--save-tensor", action="store_true", help="Also save each (1,X,Y,Z) tensor as .pt.")
    p_batch.add_argument("--skip-existing", action="store_true", help="Skip scans whose output already exists.")
    _add_transform_args(p_batch)
    p_batch.set_defaults(func=_cmd_batch)

    p_verify = sub.add_parser("verify", help="Self-check the transform (and official parity if installed).")
    p_verify.set_defaults(func=_cmd_verify)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
