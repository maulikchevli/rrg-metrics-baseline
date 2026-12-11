"""CPU tests of the judge's vLLM env beyond check_judge_env.py, for a machine WITHOUT a GPU (the GPU host starts the
real server instead). vLLM is told the platform is one 94 GB CUDA card; nothing touches a GPU. Test code only.

    VPY=_work/envs/radmatch_vllm/bin/python;  A="--model /workspace/checkpoints/fora/weights/gemma-4-31B-it
        --max-model-len 65536 --limit-mm-per-prompt {\"image\":0,\"audio\":0,\"video\":0}"
    $VPY selftest_vllm_cpu.py map   $A --dtype bfloat16                        build + weight map (unquantized)
    $VPY selftest_vllm_cpu.py map   $A --quantization fp8 --kv-cache-dtype fp8 build only, with the launcher's settings
    $VPY selftest_vllm_cpu.py serve <all server arguments of run_radmatch.sh>  the real API server, as far as it gets
    (set XDG_CACHE_HOME, VLLM_CACHE_ROOT, FLASHINFER_WORKSPACE_BASE to writable folders, HF_HUB_OFFLINE=1)

map:   vLLM's own Gemma 4 model is built for the judge's config on torch's "meta" device (shapes only, no memory): this
       runs every config read of vLLM's Gemma 4 code and its choice of attention backend. Without quantization, vLLM's
       own weight loader then runs over the NAMES and SHAPES of the checkpoint's tensors (safetensors headers, no
       data): an unknown name or a wrong shape raises, and every value of the model is accounted for.
       MAP_BREAK=shape|drop|extra are negative controls (each must fail).
serve: runs `python -m vllm.entrypoints.openai.api_server ARGS` itself. With vLLM 0.19.1 + transformers 5.17 it dies in
       the API server at the model config (the failure of 2026-12-02); with the pinned pair it gets through the whole
       API-server side, starts the engine process, and that process stops at its first GPU call (no device).
       (Unix sockets between the two processes are replaced by loopback TCP: this sandbox forbids unix sockets.)
"""
import collections
import math
import os
import runpy
import socket
import sys
import time
import types

import vllm.platforms as platforms
from vllm.platforms.cuda import CudaPlatformBase
from vllm.platforms.interface import DeviceCapability


class PretendCuda(CudaPlatformBase):  # what NVML reports for one H100 NVL; no CUDA or NVML call is made
    @classmethod
    def get_device_capability(cls, device_id=0):
        return DeviceCapability(major=9, minor=0)

    @classmethod
    def get_device_name(cls, device_id=0):
        return "NVIDIA H100 NVL (pretend)"

    @classmethod
    def get_device_total_memory(cls, device_id=0):
        return 94 * 2**30

    @classmethod
    def device_count(cls):
        return 1

    @classmethod
    def is_fully_connected(cls, device_ids):
        return True

    @classmethod
    def log_warnings(cls):
        pass


platforms._current_platform = PretendCuda()  # module level: the spawned engine process re-imports this file


def _tcp_addr():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return f"tcp://127.0.0.1:{p}"


def serve(argv):
    import vllm.utils.network_utils as nu
    import vllm.v1.engine.core_client as cc
    import vllm.v1.engine.utils as eu
    import vllm.v1.utils as vu
    for m in (nu, vu, eu, cc):
        if hasattr(m, "get_open_zmq_ipc_path"):
            m.get_open_zmq_ipc_path = _tcp_addr
    sys.argv = ["api_server"] + argv
    runpy.run_module("vllm.entrypoints.openai.api_server", run_name="__main__")


def build_and_map(argv):
    t0 = time.time()
    import torch
    import vllm.distributed.parallel_state as ps
    import vllm.model_executor.model_loader.default_loader as dl
    from safetensors import safe_open
    from vllm.config import set_current_vllm_config
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.openai.cli_args import make_arg_parser
    from vllm.model_executor.model_loader.utils import initialize_model
    from vllm.usage.usage_lib import UsageContext
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.utils.torch_utils import set_default_torch_dtype

    args = make_arg_parser(FlexibleArgumentParser()).parse_args(argv)
    vc = AsyncEngineArgs.from_cli_args(args).create_engine_config(usage_context=UsageContext.OPENAI_API_SERVER)
    mc = vc.model_config
    one = dict(world_size=1, rank_in_group=0, local_rank=0, rank=0)  # one GPU: no tensor or pipeline parallelism
    ps._TP, ps._PP = types.SimpleNamespace(**one), types.SimpleNamespace(**one, is_first_rank=True, is_last_rank=True)
    with set_default_torch_dtype(mc.dtype), torch.device("meta"):
        model = initialize_model(vllm_config=vc, model_config=mc)
    params = dict(model.named_parameters())
    n_model = sum(p.numel() for p in params.values())
    kinds = collections.Counter(("full" if l.is_full_attention else "sliding", l.self_attn.head_dim, l.self_attn.num_kv_heads)
                                for l in model.modules() if type(l).__name__ == "Gemma4DecoderLayer")
    qm = collections.Counter(type(m.quant_method).__name__ for m in model.modules()
                             if getattr(m, "quant_method", None) is not None)
    print(f"BUILT {type(model).__name__} on meta: {len(params)} parameters, {n_model} values; decoder layers (type, "
          f"head_dim, kv heads): {dict(kinds)}; layers by quantization method: {dict(qm)}; KV cache "
          f"{vc.cache_config.cache_dtype}; attention backend {vc.attention_config.backend}", flush=True)
    if mc.quantization is not None:
        print("(weights are quantized on the GPU while they load: the weight map needs the unquantized settings)")
        return

    dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I64": torch.int64}
    seen, brk = {}, os.environ.get("MAP_BREAK", "")

    def header_only(hf_weights_files, *a, **k):  # stands in for vLLM's safetensors iterator: same names, no data
        for f in hf_weights_files:
            with safe_open(f, framework="pt") as sf:
                for name in sf.keys():
                    sl = sf.get_slice(name)
                    shape, dt = sl.get_shape(), dtypes[sl.get_dtype()]
                    if name.endswith("language_model.layers.5.self_attn.q_proj.weight") and brk:
                        print(f"negative control '{brk}' on {name} {shape}", flush=True)
                        if brk == "shape":
                            shape = [shape[0] // 2, shape[1]]
                        if brk == "drop":
                            continue
                        if brk == "extra":
                            yield name.replace("q_proj", "bogus_proj"), torch.empty(shape, dtype=dt, device="meta")
                    seen[name] = tuple(shape)
                    # scalars are read with .item(), so they get a real (zero) value
                    yield name, (torch.zeros(shape, dtype=dt) if math.prod(shape) <= 1
                                 else torch.empty(shape, dtype=dt, device="meta"))

    assert hasattr(dl, "safetensors_weights_iterator")
    dl.safetensors_weights_iterator = header_only
    with set_current_vllm_config(vc):
        dl.DefaultModelLoader(vc.load_config).load_weights(model, mc)  # vLLM's loader and its own completeness check
    # That check is per parameter, and a stacked parameter (q, k, v in one) counts as loaded with one part. So account
    # for every value: vLLM's text model = the checkpoint's language model
    #   - the per-layer `layer_scalar` values (vLLM keeps them as buffers, not parameters)
    #   + the key projections of the full-attention layers once more (attention_k_eq_v: the checkpoint has no v_proj
    #     there, and vLLM loads k_proj into the V slot too)
    lm = {n: math.prod(s) for n, s in seen.items() if n.startswith("model.language_model.")}
    tc = mc.hf_config.text_config
    full = {i for i, t in enumerate(tc.layer_types) if t == "full_attention"} if getattr(tc, "attention_k_eq_v", False) else set()
    layer = lambda n: int(n.split("layers.")[1].split(".")[0])  # noqa: E731
    scal = sum(v for n, v in lm.items() if n.endswith("layer_scalar"))
    dup = sum(v for n, v in lm.items() if n.endswith("self_attn.k_proj.weight") and layer(n) in full)
    has_v = [n for n in lm if n.endswith("self_attn.v_proj.weight") and layer(n) in full]
    expect = sum(lm.values()) - scal + dup
    print(f"accounting: {sum(lm.values())} checkpoint values of the language model - {scal} (layer_scalar) + {dup} (k as "
          f"v in {len(full)} full-attention layers) = {expect}; vLLM model: {n_model}", flush=True)
    if expect != n_model or has_v:
        sys.exit(f"WEIGHT MAP FAILED: {expect} values expected from the checkpoint, vLLM's model has {n_model}")
    print(f"WEIGHT MAP OK: {len(seen)} checkpoint tensors ({sum(math.prod(s) for s in seen.values())} values, "
          f"{len(seen) - len(lm)} of them vision tensors unused in text-only mode) -> {len(params)} vLLM parameters; "
          f"names and shapes agree, every value accounted for; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":  # the engine process is spawned and re-imports this file: it must not run the server again
    mode, rest = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if mode == "serve":
        serve(rest)
    elif mode == "map":
        build_and_map(rest)
    else:
        sys.exit(__doc__)
