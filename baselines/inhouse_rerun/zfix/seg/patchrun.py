"""Run the ORIGINAL effusion / LUNA16 runner with exactly one change, the orientation fix (wrap, never copy or edit).

The runner's read_vol is a closure inside main(), so a module-level monkeypatch cannot reach it. Instead the original
source file is read at run time, pinned by sha256 (recipe.ORIG_SHA256: a changed file is refused), and these exact
text insertions are applied, each anchor asserted to occur exactly once (anything else refuses to run):

  eff  read_vol: `img = _ZFIX.fix_image(img, nifti)` before `oaff = img.affine` (+ `_ZFIX.observe(...)` after the
       model-input array `data` is built);  main(): `_ZFIX.ready(locals())` before the manifest is read.
  nod  read_vol: `img = _ZFIX.fix_image(img, nifti)` before `reo = img.as_reoriented(...)` (+ `_ZFIX.observe(...)` after
       `arr`);  main(): `_ZFIX.ready(locals())` before the manifest is read.

The result is exec'd with __file__ = the original path, so HERE, sys.path (profile_effusion_gpu), DEF_MODEL and every
other module-level name resolve exactly as in the stored runs; main() then parses the same CLI. `diff <kind>` prints the
complete unified diff (also written by `seg_zfix.py plan` to <work>/zfix_seg/patched/<kind>.diff).

Test-only (ZFIX_SEG_TEST set, never in jobs): the hard-coded CUDA device becomes _ZFIX.TEST_DEVICE (cpu) so the real
read_vol / prep / write code runs on CPU, and ZFIX_SEG_TEST=closures makes ready() hand back main()'s locals.

A per-volume failure (the runner prints "[FAIL] <vol>: <err>" / "[skip/FAIL] <vol>: <err>" and goes on) is captured
from stdout into ZFIX_SEG_FAILURES (JSON VolumeName -> error); the run record (ZFIX_SEG_RUNREC) gets the exit code and
torch.cuda.max_memory_reserved() at the end (the measured GPU peak of this process).

    python patchrun.py diff eff|nod              (any python)
    run_effusion_zfix.py / run_nodule_zfix.py    = patchrun.run(kind, argv): same CLI as the originals
"""
from __future__ import annotations

import difflib
import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path

if __package__ in (None, ""):                      # run as a script: import as the package, never from this dir
    _here = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != _here]
    _EB = next(p for p in _here.parents if (p / "inhouse_rerun" / "jobspec.py").is_file())
    sys.path.append(str(_EB))
    __package__ = "inhouse_rerun.zfix.seg"       # noqa: A001
    import inhouse_rerun.zfix.seg  # noqa: E402,F401

from . import recipe  # noqa: E402

FIX_EFF = "        img = _ZFIX.fix_image(img, nifti)   # [zfix] corrected affine (inhouse_rerun/orient.py), then the runner's own reorientation\n"
FIX_NOD = FIX_EFF
PATCHES = {
    "eff": [
        ("        oaff = img.affine\n        reo = img.as_reoriented(io_orientation(oaff))\n"
         "        data = reo.get_fdata(dtype=np.float32).transpose((2, 1, 0))[None]\n",
         FIX_EFF
         + "        oaff = img.affine\n        reo = img.as_reoriented(io_orientation(oaff))\n"
         "        data = reo.get_fdata(dtype=np.float32).transpose((2, 1, 0))[None]\n"
         "        _ZFIX.observe(nifti, img, reo, data[0], \"zyx\")   # [zfix] provenance + model-input signature\n"),
        ("    rows = list(csv.DictReader(open(a.manifest)))\n",
         "    _ZFIX.ready(locals())   # [zfix] recipe guard + run record (test: hand back the closures)\n"
         "    rows = list(csv.DictReader(open(a.manifest)))\n"),
    ],
    "nod": [
        ("        reo = img.as_reoriented(io_orientation(img.affine))\n"
         "        arr = np.ascontiguousarray(reo.get_fdata(dtype=np.float32))     # (X,Y,Z) RAS HU\n",
         FIX_NOD
         + "        reo = img.as_reoriented(io_orientation(img.affine))\n"
         "        arr = np.ascontiguousarray(reo.get_fdata(dtype=np.float32))     # (X,Y,Z) RAS HU\n"
         "        _ZFIX.observe(nifti, img, reo, arr, \"xyz\")   # [zfix] provenance + model-input signature\n"),
        ("    rows = list(csv.DictReader(open(a.manifest)))\n",
         "    _ZFIX.ready(locals())   # [zfix] recipe guard + run record (test: hand back the closures)\n"
         "    rows = list(csv.DictReader(open(a.manifest)))\n"),
    ],
}
TEST_PATCHES = {
    "eff": [('    device = torch.device("cuda:0")\n', "    device = torch.device(_ZFIX.TEST_DEVICE)\n"),
            ('dtype=torch.float32, device="cuda")[None]', "dtype=torch.float32, device=_ZFIX.TEST_DEVICE)[None]")],
    "nod": [('    device = torch.device("cuda:0")\n', "    device = torch.device(_ZFIX.TEST_DEVICE)\n")],
}
FAIL_RE = re.compile(r"^\s*\[(?:skip/)?FAIL\] (\S+): (.*)$")


def original_source(kind: str) -> str:
    p = Path(recipe.ORIG[kind])
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != recipe.ORIG_SHA256[kind]:
        raise SystemExit(f"[zfix_seg] REFUSING: {p} changed since the stored runs (sha256 {sha[:16]} != pinned "
                         f"{recipe.ORIG_SHA256[kind][:16]}): recipe drift")
    return raw.decode("utf-8")


def patched_source(kind: str, test: bool = False) -> str:
    src = original_source(kind)
    for old, new in PATCHES[kind] + (TEST_PATCHES[kind] if test else []):
        n = src.count(old)
        if n != 1:
            raise SystemExit(f"[zfix_seg] REFUSING: patch anchor found {n}x (want 1) in {recipe.ORIG[kind]}:\n{old}")
        src = src.replace(old, new)
    return src


def diff(kind: str, test: bool = False) -> str:
    a, b = original_source(kind), patched_source(kind, test)
    return "".join(difflib.unified_diff(a.splitlines(True), b.splitlines(True), fromfile=recipe.ORIG[kind],
                                        tofile=f"{recipe.ORIG[kind]} [zfix]"))


def load(kind: str, test: bool | None = None):
    """exec the patched runner as a module namespace (main() not called)."""
    from .hook import Hook
    test = bool(os.environ.get("ZFIX_SEG_TEST")) if test is None else test
    src = patched_source(kind, test)
    ns = {"__name__": f"zfix_seg_{kind}_runner", "__file__": recipe.ORIG[kind], "_ZFIX": Hook(kind)}
    exec(compile(src, f"{recipe.ORIG[kind]} [zfix-patched]", "exec"), ns)  # noqa: S102
    return ns


class _FailTap(io.TextIOBase):
    """stdout pass-through that records the runner's per-volume failure lines."""

    def __init__(self, inner):
        self.inner, self.buf, self.fails = inner, "", {}

    def write(self, s):
        self.inner.write(s)
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            m = FAIL_RE.match(line)
            if m:
                self.fails[m.group(1)] = m.group(2).strip()
        return len(s)

    def flush(self):
        self.inner.flush()

    def fileno(self):
        return self.inner.fileno()

    def isatty(self):
        return self.inner.isatty()

    @property
    def encoding(self):
        return getattr(self.inner, "encoding", "utf-8")

    @property
    def errors(self):
        return getattr(self.inner, "errors", "strict")

    @property
    def buffer(self):
        return self.inner.buffer


def _gpu_peak_gib():
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            return round(torch.cuda.max_memory_reserved(0) / 2 ** 30, 3), round(torch.cuda.max_memory_allocated(0) / 2 ** 30, 3)
    except Exception:  # noqa: BLE001
        pass
    return None, None


def _install_test_fakes(kind):
    """Test only (ZFIX_SEG_TEST set): ZFIX_SEG_TEST_FAKE=<file> defines install(kind), which replaces the network
    forward (nnU-Net logits / RetinaNet detections) by a deterministic function of the model input, so the whole real
    main() loop (read, prep, write, gates, JSON) runs on CPU in seconds."""
    f = os.environ.get("ZFIX_SEG_TEST_FAKE")
    if not (os.environ.get("ZFIX_SEG_TEST") and f):
        return
    import importlib.util
    spec = importlib.util.spec_from_file_location("zfix_seg_test_fakes", f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.install(kind)


def run(kind: str, argv) -> int:
    ns = load(kind)
    hook = ns["_ZFIX"]
    _install_test_fakes(kind)
    sys.argv = [recipe.ORIG[kind]] + list(argv)
    tap = _FailTap(sys.stdout)
    sys.stdout = tap
    rc = 1
    try:
        rc = ns["main"]()
        rc = 0 if rc is None else int(rc)
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
        if not isinstance(e.code, int) and e.code is not None:
            print(e.code, file=sys.stderr)
    finally:
        sys.stdout = tap.inner
        if tap.buf:
            m = FAIL_RE.match(tap.buf)
            if m:
                tap.fails[m.group(1)] = m.group(2).strip()
        fp = os.environ.get("ZFIX_SEG_FAILURES")
        if fp:
            Path(fp).parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(fp).with_name(f".{Path(fp).name}.tmp{os.getpid()}")
            tmp.write_text(json.dumps(tap.fails, indent=1) + "\n", encoding="utf-8")
            os.replace(tmp, fp)
        reserved, allocated = _gpu_peak_gib()
        hook.write_runrec(stage="end", rc=rc, n_failed=len(tap.fails), gpu_peak_reserved_gib=reserved,
                          gpu_peak_allocated_gib=allocated)
    return rc


def capture(kind: str, argv):
    """Test helper: run main() up to ready() and return its locals (needs ZFIX_SEG_TEST=closures)."""
    from .hook import ReadyCapture
    os.environ["ZFIX_SEG_TEST"] = "closures"
    ns = load(kind, test=True)
    sys.argv = [recipe.ORIG[kind]] + list(argv)
    try:
        ns["main"]()
    except ReadyCapture as c:
        c.ns["_module"] = ns
        return c.ns
    raise RuntimeError("main() returned without reaching _ZFIX.ready()")


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "diff" and sys.argv[2] in PATCHES:
        sys.stdout.write(diff(sys.argv[2], test="--test" in sys.argv))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
