"""Ker-VLJEPA-3B on the CT-RATE validation set (see PREPROCESSING.md for provenance).

Per volume: NIfTI (already HU) -> every axial slice through the Guided-Chest-CT-LeJEPA ViT-L with the
official clip + z-score and nearest resize to a multiple of 14 -> CLS embedding per slice (1, S, 1024)
-> KerVLJEPA.generate with the official defaults (sampling T 0.6, top-p 0.9, repetition penalty 1.1,
no-repeat 4-gram, 384 new tokens), seeded per volume. The official model.py and weights are loaded
unmodified from the Hugging Face snapshot.

    python infer.py [--shard i/n] [--limit N] [--volumes a,b] [--out-dir DIR] [--dry-run] [--cpu-check]
"""
import argparse
import importlib.util
import os
import sys
import time
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common import ctrate  # noqa: E402

ARM = "ker_vljepa_3b"
KER_DIR = Path(os.environ["KER_DIR"])
LEJEPA_DIR = Path(os.environ["LEJEPA_DIR"])
LLM_DIR = Path(os.environ["LLM_DIR"])

# Official preprocessing constants (Guided-Chest-CT-LeJEPA README, CTInferenceTransform).
CLIP_MIN, CLIP_MAX = -997.0, 888.0
MEAN_HU, STD_HU = -142.39, 360.97
RANGE = CLIP_MAX - CLIP_MIN
NORM_MEAN = (MEAN_HU - CLIP_MIN) / RANGE
NORM_STD = STD_HU / RANGE
PATCH = 14
# Official decoding = KerVLJEPA.generate defaults (model.py), also the README generation table.
GEN = dict(max_new_tokens=384, temperature=0.6, top_p=0.9, repetition_penalty=1.1, no_repeat_ngram_size=4)


def load_backbone(device):
    """README 'End-to-End' step 1, with a key check (the official strict=False would silently keep
    random weights for any key that failed to load)."""
    import timm
    from safetensors.torch import load_file
    m = timm.create_model("vit_large_patch14_dinov2", pretrained=False, num_classes=0, in_chans=1,
                          img_size=518, dynamic_img_size=True)
    missing, unexpected = m.load_state_dict(load_file(str(LEJEPA_DIR / "model.safetensors")), strict=False)
    ctrate.log(f"LeJEPA backbone loaded: {len(missing)} missing / {len(unexpected)} unexpected keys"
               + (f" missing={missing[:5]} unexpected={unexpected[:5]}" if missing or unexpected else ""))
    if missing:
        raise RuntimeError(f"LeJEPA checkpoint does not cover the backbone: missing {missing[:10]}")
    return m.eval().to(device)


def preprocess(vol):
    """README 'End-to-End' step 2 for all slices at once: (H, W, D) HU -> (D, 1, tH, tW) float32."""
    import torch
    import torch.nn.functional as F
    x = torch.from_numpy(vol).float().permute(2, 0, 1).unsqueeze(1)   # slice i = vol[:, :, i]
    x = torch.clamp(x, CLIP_MIN, CLIP_MAX)
    x = (x - CLIP_MIN) / RANGE
    x = (x - NORM_MEAN) / NORM_STD
    H, W = x.shape[-2:]
    tH, tW = (H // PATCH) * PATCH, (W // PATCH) * PATCH
    if (tH, tW) != (H, W):
        x = F.interpolate(x, size=(tH, tW), mode="nearest")
    return x


def slice_embeddings(x, backbone, device, batch):
    """CLS embedding per slice (the official loop runs one slice at a time; batching is equivalent)."""
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, x.shape[0], batch):
            out.append(backbone(x[i:i + batch].to(device)).float().cpu())
    return torch.cat(out).unsqueeze(0)                                  # (1, D, 1024)


def patch_slice_count(mod):
    """Bug fix for the released model.py: generate() casts the slice mask to bf16, and
    ZonedCrossAttention counts valid slices with mask[b].sum() in bf16, which is inexact above 256
    (8-bit significand). On our 1,564 volumes that makes 98 crash in _add_z_pos (count rounded up) and
    110 silently drop their last 1-2 slices (count rounded down). The two methods below are verbatim
    copies of model.py except that the count is taken in fp32; results are identical for <=256 slices."""
    import torch

    def _count(mask, b, S):
        return int(mask[b].float().sum().item()) if mask is not None else S

    def _add_z_pos(self, x_proj, mask):
        B, S, D = x_proj.shape
        device, dtype = x_proj.device, x_proj.dtype
        z_positions = torch.zeros(B, S, device=device)
        for b in range(B):
            n = _count(mask, b, S)
            pos = torch.arange(n, device=device, dtype=torch.float) * 2.5 / 600.0 * 100.0
            z_positions[b, :n] = pos
        pos = z_positions.unsqueeze(-1)
        pe = torch.zeros(B, S, D, device=device, dtype=dtype)
        pe[:, :, 0::2] = torch.sin(pos * self.div_term)
        pe[:, :, 1::2] = torch.cos(pos * self.div_term)
        if mask is not None:
            pe = pe * mask.unsqueeze(-1)
        return x_proj + pe

    def forward(self, x, mask=None, metadata=None):
        B, S, _ = x.shape
        x_proj = self.slice_proj(x)
        if mask is not None:
            x_proj = self._add_z_pos(x_proj, mask)
        else:
            x_proj = x_proj + self.fallback_pos_embed

        queries = self.zone_queries.reshape(self.num_regions, self.hidden_dim)
        zone_ids = torch.arange(self.num_zones, device=x.device)
        zone_emb = self.zone_embed(zone_ids).unsqueeze(1).expand(-1, self.tokens_per_zone, -1)
        queries = (queries + zone_emb.reshape(self.num_regions, self.hidden_dim)).unsqueeze(0).expand(B, -1, -1)

        zone_mask = torch.ones(B, self.num_regions, S, device=x.device, dtype=torch.bool)
        for b in range(B):
            n = _count(mask, b, S)
            zone_size = n / self.num_zones
            for z in range(self.num_zones):
                s, e = int(round(z * zone_size)), min(max(int(round((z + 1) * zone_size)), int(round(z * zone_size)) + 1), n)
                q_s, q_e = z * self.tokens_per_zone, (z + 1) * self.tokens_per_zone
                zone_mask[b, q_s:q_e, s:e] = False
        zone_mask = zone_mask.unsqueeze(1).expand(-1, self.num_heads, -1, -1).reshape(B * self.num_heads, self.num_regions, S)

        kpm = (mask == 0) if mask is not None else None
        region_hidden, attn_w = self.attention(queries, x_proj, x_proj, attn_mask=zone_mask, key_padding_mask=kpm, need_weights=True)
        return self.output_proj(region_hidden), attn_w

    mod.ZonedCrossAttention._add_z_pos = _add_z_pos
    mod.ZonedCrossAttention.forward = forward


def load_official_model(device):
    spec = importlib.util.spec_from_file_location("ker_vljepa_model", KER_DIR / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    patch_slice_count(mod)
    return mod.load_model(str(LLM_DIR), str(KER_DIR / "weights"), device)


def volume_seed(base, volume_name):
    return (base + zlib.crc32(volume_name.encode())) % (2 ** 31)


def main():
    ap = ctrate.add_common_args(argparse.ArgumentParser(description=__doc__))
    ap.add_argument("--seed", type=int, default=20261010, help="base seed; each volume gets base + crc32(name)")
    ap.add_argument("--slice-batch", type=int, default=32, help="slices per LeJEPA forward")
    ap.add_argument("--cpu-check", action="store_true",
                    help="CPU only: load everything, embed every 8th slice of 1 volume, generate 8 tokens")
    ap.add_argument("--strict-fp32", action="store_true",
                    help="LeJEPA slice encoder in full fp32 (the official snippet's default). Default here: TF32 "
                         "matmuls, ~3-4x faster on 1024^2 slices (up to 5,329 patches) at ~1e-3 relative error")
    args = ap.parse_args()

    import nibabel as nib
    import numpy as np
    import torch
    import transformers

    if args.cpu_check:
        vols = [ctrate.eval_volumes()[0]]
    else:
        vols = ctrate.resolve_volumes(args)

    if args.dry_run:
        for v in vols[:3]:
            vol = np.asarray(nib.load(str(ctrate.volume_path(v))).get_fdata(), dtype=np.float32)
            x = preprocess(vol)
            ctrate.log(f"{v}: volume {vol.shape}, HU-sane {ctrate.hu_sanity(vol[:, :, vol.shape[2] // 2])} "
                       f"-> slices {tuple(x.shape)}, mean {x.mean():.3f}, std {x.std():.3f}")
        return 0

    device = "cpu" if args.cpu_check else "cuda"
    if not args.strict_fp32:
        # Only the LeJEPA encoder runs in fp32 (the report model is bf16), so TF32 only affects it.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if args.cpu_check:
        # flash-attn has no CPU kernels: swap in SDPA for this check only (GPU runs use the official FA2).
        orig = transformers.AutoModelForCausalLM.from_pretrained.__func__

        def _from_pretrained(cls, *a, **kw):
            kw["attn_implementation"] = "sdpa"
            return orig(cls, *a, **kw)
        transformers.AutoModelForCausalLM.from_pretrained = classmethod(_from_pretrained)

    out_dir = Path(args.out_dir) if args.out_dir else ctrate.results_dir(ARM)
    writer = None if args.cpu_check else ctrate.ReportWriter(
        out_dir, ARM, tag=ctrate.part_tag(args.shard, args.limit, args.volumes))
    todo = vols if args.cpu_check else writer.todo(vols)
    ctrate.log(f"{len(vols)} volumes selected, {len(vols) - len(todo)} already done, {len(todo)} to run"
               + ("" if writer is None else f" -> {writer.csv_path}"))
    if not todo:
        return 0
    ctrate.log(f"torch {torch.__version__} | transformers {transformers.__version__} | device {device} | "
               f"decoding {GEN} | seed base {args.seed} | encoder {'fp32' if args.strict_fp32 else 'tf32'} | "
               f"bf16 slice-count fix on")

    t = time.time()
    backbone = load_backbone(device)
    model = load_official_model(device)
    ctrate.log(f"models loaded in {time.time() - t:.0f}s"
               + (f"; GPU memory {torch.cuda.memory_allocated() / 2**30:.1f} GiB" if device == "cuda" else ""))

    gen = dict(GEN, max_new_tokens=8) if args.cpu_check else GEN
    failed, consecutive, t_start = [], 0, time.time()
    for k, v in enumerate(todo, 1):
        t0 = time.time()
        try:
            vol = np.asarray(nib.load(str(ctrate.volume_path(v))).get_fdata(), dtype=np.float32)
            if not ctrate.hu_sanity(vol[:, :, vol.shape[2] // 2]):
                ctrate.log(f"WARNING {v}: central slice does not look HU-calibrated")
            x = preprocess(vol)
            if args.cpu_check:
                x = x[::8]
            emb = slice_embeddings(x, backbone, device, args.slice_batch)
            t_emb = time.time() - t0
            seed = volume_seed(args.seed, v)
            transformers.set_seed(seed)
            t1 = time.time()
            report = model.generate(slice_embeddings=emb, mask=torch.ones(1, emb.shape[1]), **gen)
            t_gen = time.time() - t1
            consecutive = 0
            if args.cpu_check:
                ctrate.log(f"CPU check OK: {v} {tuple(vol.shape)} -> emb {tuple(emb.shape)} "
                           f"(norm {emb.norm(dim=-1).mean():.1f}); 8-token output: {report!r}")
                for s in (255, 256, 257, 375, 377, 708):   # 375 crashed and 377 dropped slices before the fix
                    m = torch.ones(1, s, dtype=torch.bfloat16)
                    tok = model.visual_encoder(torch.randn(1, s, 1024, dtype=torch.bfloat16), m)
                    ctrate.log(f"slice-count fix: {s} slices -> visual tokens {tuple(tok.shape)}")
                return 0
            writer.write(v, report, raw=report, seconds=round(time.time() - t0, 2), embed_seconds=round(t_emb, 2),
                         gen_seconds=round(t_gen, 2), n_slices=int(emb.shape[1]), volume_shape=list(vol.shape),
                         seed=seed, decoding=GEN)
            eta = (time.time() - t_start) / k * (len(todo) - k) / 3600
            ctrate.log(f"[{k}/{len(todo)}] {v}: {emb.shape[1]} slices, embed {t_emb:.1f}s, gen {t_gen:.1f}s, "
                       f"{len(report.split())} words | ETA {eta:.2f} h")
        except Exception as e:  # per-volume failures are logged and skipped; a re-run retries them
            import traceback
            failed.append(v)
            consecutive += 1
            ctrate.log(f"[{k}/{len(todo)}] FAILED {v}: {type(e).__name__}: {e}")
            traceback.print_exc()
            if args.cpu_check:
                return 1
            if consecutive >= 5:
                ctrate.log("ABORT: 5 consecutive failures")
                writer.close()
                return 2
    writer.close()
    ctrate.log(f"done: {len(todo) - len(failed)} ok, {len(failed)} failed in "
               f"{(time.time() - t_start) / 3600:.2f}h -> {writer.csv_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
