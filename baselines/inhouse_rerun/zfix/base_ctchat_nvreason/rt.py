"""Runtime helpers shared by the two runners (ct_chat_zfix.py in the evaluation .venv, nvreason_zfix.py in the lexpert
.venv): numpy + stdlib only at import (torch / matplotlib are imported lazily where needed).

  axcodes(affine)               axis codes of a 4x4 voxel->world affine in LPS world coordinates (ITK / NPZ convention)
  GpuPeak                       peak GPU memory of this process (torch max_memory_reserved/allocated + nvidia-smi samples)
  RunRecord                     one JSON line per runner invocation in <out>/parts/<tag>.runs.jsonl: argv, recipe, code and
                                table sha256, package versions, GPU peak, exit status
  mirror_signature(...)         corrected vs header-based input (expected: identical for flip_z=0, superior-inferior
                                mirror for flip_z=1)
  content_signature(...)        S profile of the model input vs a CT-RATE reference input of the same model (information)
  compare_flips(ref, x, names)  x vs ref under every axis flip with integer shifts up to +-1 voxel (tests)
"""
from __future__ import annotations

import atexit
import hashlib
import itertools
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def axcodes(affine, world="LPS"):
    """Codes of the voxel axes of a voxel->world affine whose world axes are L,P,S (NPZ / ITK) or R,A,S (nibabel)."""
    a = np.asarray(affine, dtype=np.float64)[:3, :3]
    pos = world
    neg = {"L": "R", "R": "L", "P": "A", "A": "P", "S": "I", "I": "S"}
    out = []
    for j in range(3):
        i = int(np.argmax(np.abs(a[:, j])))
        out.append(pos[i] if a[i, j] > 0 else neg[pos[i]])
    return "".join(out)


# ====================================================================================================================
class GpuPeak:
    """Samples nvidia-smi's per-process used memory of this pid every `every` s (the CUDA context and non-PyTorch memory
    included) and reads torch's max_memory_reserved / allocated at the end. Values in GiB (MiB / 1024), as gpu_gb."""

    def __init__(self, every=10.0):
        self.every, self.peak_mib, self._stop = every, None, threading.Event()
        self._t = None

    def _sample(self):
        try:
            r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return
        me = str(os.getpid())
        for line in r.stdout.splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) == 2 and p[0] == me and p[1].isdigit():
                self.peak_mib = max(self.peak_mib or 0, int(p[1]))

    def _loop(self):
        while not self._stop.wait(self.every):
            self._sample()

    def start(self):
        if os.environ.get("CUDA_VISIBLE_DEVICES", "x") != "":
            self._t = threading.Thread(target=self._loop, daemon=True)
            self._t.start()
        return self

    def stop(self):
        self._stop.set()
        res = {}
        torch = sys.modules.get("torch")
        try:
            if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
                self._sample()
                res["torch_max_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
                res["torch_max_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        except Exception as e:  # noqa: BLE001
            res["error"] = f"{type(e).__name__}: {e}"
        if self.peak_mib is not None:
            res["nvidia_smi_peak_gib"] = round(self.peak_mib / 1024, 2)
        return res or None


# ====================================================================================================================
def versions(*names):
    out = {}
    for n in names:
        m = sys.modules.get(n)
        if m is None:
            try:
                m = __import__(n)
            except Exception:  # noqa: BLE001
                out[n] = None
                continue
        out[n] = getattr(m, "__version__", None)
    return out


class RunRecord:
    """Appends one JSON line to <out>/parts/<tag>.runs.jsonl when the process ends (atexit; also on an exception)."""

    def __init__(self, out, tag, command, code_files, zfix_table, packages=("torch", "monai", "transformers", "numpy")):
        self.path = Path(out) / "parts" / f"{tag}.runs.jsonl"
        self.rec = {"time_start": time.strftime("%Y-%m-%dT%H:%M:%S"), "host": socket.gethostname(), "pid": os.getpid(),
                    "command": command, "argv": sys.argv, "cwd": os.getcwd(),
                    "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
                    "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"), "HF_HOME": os.environ.get("HF_HOME"),
                    "zfix_table": str(zfix_table), "zfix_sha256": sha256(zfix_table),
                    "code_sha256": {str(p): sha256(p) for p in code_files if Path(p).is_file()},
                    "packages": None, "recipe": None, "gpu_peak": None, "status": "died"}
        self._packages = packages
        self.gpu = GpuPeak().start()
        self._written = False
        atexit.register(self.write)

    def set(self, **kw):
        self.rec.update(kw)

    def write(self, status=None):
        if self._written:
            return
        self._written = True
        if status is not None:
            self.rec["status"] = status
        self.rec["gpu_peak"] = self.gpu.stop()
        self.rec["packages"] = versions(*self._packages)
        self.rec["time_end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(self.rec, default=str) + "\n")
        if self.rec["gpu_peak"]:
            print(f"[zfix_base] GPU peak of this process: {self.rec['gpu_peak']}", flush=True)


# ====================================================================================================================
def _pool2(x):
    """2x2x2 mean pooling (odd edges dropped): keeps the comparisons cheap on 240x480x480 inputs."""
    s = [d - d % 2 for d in x.shape]
    x = x[: s[0], : s[1], : s[2]]
    return x.reshape(s[0] // 2, 2, s[1] // 2, 2, s[2] // 2, 2).mean(axis=(1, 3, 5))


def _score(a, b, m=1):
    a = a[m:-m, m:-m, m:-m]
    b = b[m:-m, m:-m, m:-m]
    d = float(np.abs(a - b).mean())
    av, bv = a.ravel()[::3], b.ravel()[::3]
    r = float(np.corrcoef(av, bv)[0, 1]) if av.std() > 0 and bv.std() > 0 else float("nan")
    return d, r


def best_shift(ref, x, shifts=1):
    """min over integer shifts (|s| <= shifts per axis) of mean|x - roll(ref)| -> (mean|diff|, r, shift)."""
    best = None
    for sh in itertools.product(range(-shifts, shifts + 1), repeat=3):
        g = np.roll(ref, sh, axis=(0, 1, 2)) if any(sh) else ref
        d, r = _score(x, g, m=max(1, shifts))
        if best is None or d < best[0]:
            best = (d, r, sh)
    return best


def compare_flips(ref, x, names=("0", "1", "2"), shifts=1, pool=True, refine=True):
    """x vs ref under every subset of axis flips (best integer shift each, on 2x pooled arrays; the winner is refined at full
    resolution). -> list of (flip label, mean|diff|, r, shift), best first; plus the exact (no shift, full resolution)
    identity: ('exact', mean|diff|, r, max|diff|)."""
    ref = np.asarray(ref, dtype=np.float32)
    x = np.asarray(x, dtype=np.float32)
    exact_d = float(np.abs(x - ref).mean())
    exact_max = float(np.abs(x - ref).max())
    exact_r = float(np.corrcoef(x.ravel()[::7], ref.ravel()[::7])[0, 1])
    rp, xp = (_pool2(ref), _pool2(x)) if pool else (ref, x)
    rows = []
    for k in range(4):
        for axes in itertools.combinations(range(3), k):
            f = np.flip(rp, axes) if axes else rp
            d, r, sh = best_shift(np.ascontiguousarray(f), xp, shifts)
            rows.append(("none" if not axes else "+".join(names[a] for a in axes), d, r, sh))
    rows.sort(key=lambda t: t[1])
    if pool and refine:                     # the winner again at full resolution (+-shifts voxels), no pooling offset
        lab = rows[0][0]
        axes = () if lab == "none" else tuple(names.index(n) for n in lab.split("+"))
        f = np.ascontiguousarray(np.flip(ref, axes) if axes else ref)
        d, r, sh = best_shift(f, x, shifts)
        rows[0] = (lab, d, r, sh)
    return rows, ("exact", exact_d, exact_r, exact_max)


def s_profile(x, s_axis):
    x = np.asarray(x, dtype=np.float32)
    return x.mean(axis=tuple(i for i in range(3) if i != s_axis))


def _z(p):
    p = np.asarray(p, dtype=np.float64)
    p = p - p.mean()
    n = np.linalg.norm(p)
    return p / n if n > 0 else p


def mirror_signature(x_fix, x_raw, flip, s_axis):
    """Corrected vs header-based input of one volume (3D arrays, same layout; s_axis = superior axis):
      mean_abs_same / mean_abs_mirror: as is and mirrored along S (best +-1 voxel shift on 2x pooled arrays: after a flip
      the resampling grid is anchored at the other end of the z extent);
      mirror_ok: flip_z=0 -> identical (the correction is a no-op); flip_z=1 -> they differ and the mirror matches
      (mean_abs_mirror < 0.25 * mean_abs_same): the correction reverses exactly the superior-inferior axis."""
    x_fix = np.asarray(x_fix, dtype=np.float32)
    x_raw = np.asarray(x_raw, dtype=np.float32)
    if x_fix.shape != x_raw.shape:
        return {"mirror_ok": False, "mirror_note": f"shapes differ {x_fix.shape} vs {x_raw.shape}"}
    same = float(np.abs(x_fix - x_raw).mean())
    exact = bool(np.array_equal(x_fix, x_raw))
    xf, xr = _pool2(x_fix), _pool2(x_raw)
    mir_d, mir_r, mir_sh = best_shift(np.ascontiguousarray(np.flip(xr, s_axis)), xf)
    sig = {"mean_abs_same": round(same, 5), "identical": exact, "mean_abs_mirror": round(mir_d, 5),
           "r_mirror": round(mir_r, 5), "mirror_shift": list(mir_sh)}
    if flip:
        ok = same > 0.01 * max(1.0, float(np.abs(x_fix).mean())) and mir_d < 0.25 * same
        note = (f"flip_z=1: header-based input differs from the corrected one (mean|diff| {same:.4g}); its S mirror "
                f"matches it (mean|diff| {mir_d:.4g}, r {mir_r:.4f})")
    else:
        ok = exact
        note = "flip_z=0: corrected input identical to the header-based one" if exact else \
            f"flip_z=0 but the correction changed the input (mean|diff| {same:.4g})"
    sig.update(mirror_ok=bool(ok), mirror_note=note)
    return sig


def _trim_resample(p, pad=-0.999, n=64):
    """Drop the padded slices at both ends (model inputs pad with -1 = -1000 HU) and resample to n points."""
    idx = np.where(np.asarray(p) > pad)[0]
    if len(idx) < 4:
        return None
    p = np.asarray(p, dtype=np.float64)[idx[0]: idx[-1] + 1]
    return np.interp(np.linspace(0, len(p) - 1, n), np.arange(len(p)), p)


def content_signature(x, ref, s_axis):
    """Pearson r of the input's S profile (mean over the other two axes; padded end slices dropped, resampled to 64 points
    over the scan extent) with the same profile of a CT-RATE reference input of the same model (its CT-RATE path), as is
    and reversed. Information only (one reference; fields of view differ): 'upright' when upright wins by > 0.1,
    'flipped?' when reversed wins by > 0.1, else 'ambiguous'."""
    if ref is None:
        return {}
    p, q = _trim_resample(s_profile(x, s_axis)), _trim_resample(s_profile(ref, s_axis))
    if p is None or q is None:
        return {"content_note": "no unpadded slices"}
    ru, rf = float(np.corrcoef(p, q)[0, 1]), float(np.corrcoef(p[::-1], q)[0, 1])
    return {"content_r_upright": round(ru, 4), "content_r_flipped": round(rf, 4),
            "content_note": "upright" if ru > rf + 0.1 else "flipped?" if rf > ru + 0.1 else "ambiguous"}


def orientation_signature(x_fix, x_raw, flip, s_axis, ref=None):
    """mirror_signature + content_signature of the corrected model input (CT-CHAT: the model input itself)."""
    return {**mirror_signature(x_fix, x_raw, flip, s_axis), **content_signature(x_fix, ref, s_axis)}


def save_png(path, panels, s_axis, titles):
    """Coronal (S vertical, superior up) mid slices of 3D model inputs side by side (image-derived: derived tree only)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return False
    fig, axs = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.4))
    axs = np.atleast_1d(axs)
    for ax, x, t in zip(axs, panels, titles):
        x = np.asarray(x, dtype=np.float32)
        other = [i for i in range(3) if i != s_axis]
        # coronal = cut through the anterior-posterior axis (the middle of the second non-S axis for SLP / LPS layouts)
        cut = other[-1] if s_axis == 0 else other[1]
        sl = np.take(x, x.shape[cut] // 2, axis=cut)
        rem = [i for i in range(3) if i != cut]
        if rem.index(s_axis) == 1:
            sl = sl.T
        ax.imshow(sl[::-1], cmap="gray", aspect="auto")     # superior (high S index) on top
        ax.set_title(t, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return True
