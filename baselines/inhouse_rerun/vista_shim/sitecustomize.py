# Auto-imported at interpreter start-up by the VISTA bundle processes that vista_zfix.py launches (this dir is put first
# on PYTHONPATH). Two patches, nothing else:
#
# 1. VISTA_NO_EMPTY_CACHE=1: torch.cuda.empty_cache() -> no-op. Same as the #    report_generation/evaluation/measurement_benchmark/vista_noec/sitecustomize.py, which run_vista_seg.py uses for the
#    original in-house labels (only one sitecustomize is ever imported, so it is repeated here). Changes no voxels.
#
# 2. VISTA_ZFIX_INPUT_DIR=<dir>: nibabel.load() of a file directly inside <dir> (the staged <accnr>.nii.gz symlinks)
#    returns inhouse_rerun/orient.py:load(path, <accnr>.nii.gz), i.e. the image with the per-volume corrected affine
#    from the orientation table (INHOUSE_ZFIX_TABLE). MONAI's NibabelReader calls nibabel.load at read time, so the
#    bundle's own LoadImaged -> Spacingd -> ... -> Orientationd(RAS) chain then sees the scan the right way up, Invertd
#    maps the prediction back to the original voxel grid, and SaveImaged(resample=False) writes it with the corrected
#    affine. vista_zfix.py verifies every output's affine against orient.fix_affine, so a patch that did not take effect
#    fails loudly instead of producing labels on the wrong orientation. A volume missing from the table raises.
import os

if os.environ.get("VISTA_NO_EMPTY_CACHE", "0") == "1":
    try:
        import torch
        torch.cuda.empty_cache = lambda *a, **k: None
    except Exception:
        pass

if os.environ.get("VISTA_ZFIX_INPUT_DIR"):
    import importlib.util
    import threading

    import nibabel

    _here = os.path.dirname(os.path.abspath(__file__))
    _spec = importlib.util.spec_from_file_location("_zfix_orient", os.path.join(os.path.dirname(_here), "orient.py"))
    _orient = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_orient)          # by file path: nothing is added to sys.path inside the bundle process
    _ROOT = os.path.realpath(os.environ["VISTA_ZFIX_INPUT_DIR"])
    _orig_load = nibabel.load
    _tl = threading.local()

    def _zfix_load(filename, **kwargs):
        p = os.fspath(filename)
        if getattr(_tl, "busy", False) or os.path.realpath(os.path.dirname(os.path.abspath(p))) != _ROOT:
            return _orig_load(filename, **kwargs)
        _tl.busy = True                         # orient.load calls nibabel.load itself
        try:
            return _orient.load(p, os.path.basename(p))
        finally:
            _tl.busy = False

    _zfix_load.__wrapped__ = _orig_load
    nibabel.load = _zfix_load
    os.environ["VISTA_ZFIX_SHIM_ACTIVE"] = "1"
