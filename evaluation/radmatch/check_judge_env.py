"""CPU check that this vLLM + transformers pair can serve the RadMatch judge, run by run_radmatch.sh in its deps step
BEFORE any judge server is started (so a broken pair fails here in seconds, not after GPU startup).

    $VPY check_judge_env.py [--schemas FILE] [--pretend-gpu] -- <the arguments run_radmatch.sh gives the vLLM server>

It walks the path of the vLLM API server process up to the point where the engine (the GPU part) would be started:
  1. vLLM's own argument parser reads the server arguments (an unknown or renamed flag fails here);
  2. vLLM builds its model config for the judge (2026-12-02: vLLM 0.19.1 with transformers 5.17 failed HERE, on
     `head_dim`, which transformers >= 5.15 makes a per-layer attribute of Gemma 4's config and refuses to read globally);
  3. vLLM builds the full engine config (quantization, KV-cache type, context length, structured-output settings);
  4. every config attribute that vLLM's Gemma 4 model code reads is read from the judge's config;
  5. tokenizer, processor and chat template: the server's own renderer is built and renders a system + few-shot +
     user conversation, which must end in Gemma's empty thinking block (thinking off, the paper's setting);
  6. RadMatch's three requests (--schemas, written by radmatch_ctrate.py --dump-schemas) pass vLLM's chat-completion
     request parsing and its xgrammar validation, compile with the judge's tokenizer, and accept a conforming reply.
Not covered (needs the GPU): loading and quantizing the weights, the attention kernels, generation.
(selftest_vllm_cpu.py goes further on a machine without GPU: it builds vLLM's Gemma 4 model on the "meta" device, maps
the checkpoint's tensor names and shapes onto it, and runs the real API server up to the engine's first GPU call.)

--pretend-gpu: for a machine without a GPU (tests): vLLM is told the platform is one 94 GB CUDA card, so that steps 1-3
can run; nothing touches a GPU. Never used by a real run.
Exit 0 with "JUDGE ENV OK ..." or exit 1 with "JUDGE ENV CHECK FAILED at step N ...".
"""
import argparse
import importlib.metadata as md
import json
import os
import re
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--schemas", default="")
ap.add_argument("--pretend-gpu", action="store_true")
ap.add_argument("server_args", nargs=argparse.REMAINDER)
a = ap.parse_args()
argv = a.server_args[1:] if a.server_args[:1] == ["--"] else a.server_args
for k, v in (("HF_HUB_OFFLINE", "1"), ("TRANSFORMERS_OFFLINE", "1"), ("VLLM_NO_USAGE_STATS", "1"), ("DO_NOT_TRACK", "1"),
             ("TOKENIZERS_PARALLELISM", "false")):
    os.environ.setdefault(k, v)


def ver(p):
    try:
        return md.version(p)
    except Exception:  # noqa: BLE001
        return "missing"


VERS = ", ".join(f"{p} {ver(p)}" for p in ("vllm", "transformers", "tokenizers", "torch", "xgrammar"))
T0 = time.time()
STEP = ["0 (import vLLM)"]


def step(name):
    STEP[0] = name


def fail(err):
    msg = f"{type(err).__name__}: {err}" if isinstance(err, BaseException) else str(err)
    print(f"JUDGE ENV CHECK FAILED at step {STEP[0]}\n  {msg[:900]}\n  env: {sys.prefix} ({VERS})\n"
          f"  This vLLM + transformers pair cannot serve the judge. The pinned pair is vllm 0.19.1 + transformers 5.5.4\n"
          f"  (evaluation/radmatch/requirements_vllm.lock.txt -> _work/envs/radmatch_vllm); vLLM 0.19.1 needs\n"
          f"  transformers < 5.15 for Gemma 4.", flush=True)
    sys.exit(1)


try:
    if a.pretend_gpu:
        import vllm.platforms as platforms
        from vllm.platforms.cuda import CudaPlatformBase
        from vllm.platforms.interface import DeviceCapability

        class PretendCuda(CudaPlatformBase):  # what NVML would report for one H100 NVL; no CUDA or NVML call is made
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

        platforms._current_platform = PretendCuda()

    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.entrypoints.openai.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.usage.usage_lib import UsageContext
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    step("1 (vLLM parses the server arguments)")
    try:
        args = make_arg_parser(FlexibleArgumentParser()).parse_args(argv)
    except SystemExit:
        fail(f"vLLM's argument parser rejected the server arguments (its message is above): {argv}")
    validate_parsed_serve_args(args)
    engine_args = AsyncEngineArgs.from_cli_args(args)

    step("2 (vLLM builds its model config for the judge: the step that failed on 2026-12-02)")
    mc = engine_args.create_model_config()
    arch = mc.model_arch_config

    step("3 (vLLM builds the engine config: quantization, KV cache, context length, structured outputs)")
    vc = engine_args.create_engine_config(usage_context=UsageContext.OPENAI_API_SERVER)
    mc = vc.model_config
    so = vc.structured_outputs_config

    step("4 (the config attributes that vLLM's Gemma 4 code reads)")
    import vllm.model_executor.models.config as g4cfg
    import vllm.model_executor.models.gemma4 as g4
    import vllm.model_executor.models.gemma4_mm as g4mm
    import vllm.transformers_utils.model_arch_config_convertor as conv
    names = set()
    for mod in (g4, g4mm, g4cfg, conv):
        names |= set(re.findall(r"\b(?:hf_text_config|text_config|vision_config|hf_config|config)\.([a-z_][a-z0-9_]*)\b",
                                open(mod.__file__).read()))
    hf = mc.hf_config
    objs = {"config": hf, "text_config": getattr(hf, "text_config", None), "vision_config": getattr(hf, "vision_config", None)}
    refused, read = [], 0
    for where, obj in objs.items():
        for n in sorted(names):
            try:
                getattr(obj, n)
                read += 1
            except AttributeError:
                pass  # a name of another object
            except Exception as e:  # noqa: BLE001  e.g. AmbiguousGlobalPerLayerAttributeError
                refused.append(f"{where}.{n}: {type(e).__name__}")
    if refused:
        fail(f"the judge's config refuses reads that vLLM's Gemma 4 code makes: {refused}")

    step("5 (tokenizer, processor and chat template, as the server renders a chat request)")
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.renderers import renderer_from_config
    renderer = renderer_from_config(vc)  # the server's renderer: tokenizer + (for Gemma 4) the multimodal processor
    tok = renderer.get_tokenizer()
    msgs = [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "example"},
            {"role": "assistant", "content": '{"findings": []}'}, {"role": "user", "content": "report"}]
    req = ChatCompletionRequest(model="judge", messages=msgs, temperature=0.0, seed=42, max_tokens=16)
    _, rendered = renderer.render_messages(msgs, req.build_chat_params(None, "auto"))
    prompt = rendered.get("prompt") if "prompt" in rendered else tok.decode(rendered["prompt_token_ids"])
    # vLLM passes message contents to this template as text parts, and the template then writes a space after the
    # system text (`item['text'] | trim + ' '`): the server's own rendering, the same with HF's current template.
    # The prompt must end in Gemma's empty thinking block: thinking off, the paper's setting.
    want = ('<bos><|turn>system\nSYSTEM <turn|>\n<|turn>user\nexample<turn|>\n<|turn>model\n{"findings": []}<turn|>\n'
            "<|turn>user\nreport<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")
    if prompt != want:
        fail(f"the chat template renders RadMatch's turns differently from the checked rendering (thinking off): {prompt!r}")

    n_schemas = 0
    if a.schemas:
        step("6 (RadMatch's requests: chat-completion parsing, xgrammar validation and compilation)")
        from vllm.sampling_params import SamplingType
        from vllm.v1.structured_output.backend_types import StructuredOutputOptions
        from vllm.v1.structured_output.backend_xgrammar import XgrammarBackend, validate_xgrammar_grammar
        if so.backend != "xgrammar" or not so.disable_any_whitespace:
            fail(f"structured outputs are not xgrammar without free whitespace: {so}")
        backend = XgrammarBackend(vc, tokenizer=tok, vocab_size=mc.get_vocab_size())
        sample = {
            "findings_output": {"findings": [
                {"text": "6 mm nodule in the right upper lobe.", "clinical_status": "abnormal",
                 "clinical_significance": "notable", "laterality": "right", "comparison": None,
                 "measurements": [{"value": 6, "unit": "mm", "category": "size"}]},
                {"text": "No pleural effusion.", "clinical_status": "normal", "clinical_significance": "routine",
                 "laterality": None, "comparison": None, "measurements": []}]},
            "matching_output": {"matches": [{"reasoning": "same nodule", "pred_id": "p_1", "gt_id": "gt_1"}],
                                "unmatched_pred": ["p_2"], "unmatched_gt": []},
            "attribute_errors_output": {"errors_per_pair": [
                {"pair_id": 1, "errors": [{"dimension": "location", "reasoning": "other lobe", "severity": "major"}]},
                {"pair_id": 2, "errors": []}]},
        }
        for name, d in json.load(open(a.schemas)).items():
            req = ChatCompletionRequest(model=d["model"], messages=msgs, response_format=d["response_format"],
                                        temperature=0.0, seed=42, max_tokens=d["max_tokens"])
            sp = req.to_sampling_params(max_tokens=d["max_tokens"], default_sampling_params=mc.get_diff_sampling_param())
            if (sp.sampling_type != SamplingType.GREEDY or sp.seed != 42 or sp.max_tokens != d["max_tokens"]
                    or sp.structured_outputs is None or not sp.structured_outputs.json):
                fail(f"{name}: the request does not become greedy, seeded, schema-constrained decoding: {sp}")
            validate_xgrammar_grammar(sp)
            js = sp.structured_outputs.json
            g = backend.compile_grammar(StructuredOutputOptions.JSON, js if isinstance(js, str) else json.dumps(js))
            ids = tok.encode(json.dumps(sample[name], ensure_ascii=False), add_special_tokens=False)
            if len(g.validate_tokens(ids)) != len(ids):
                fail(f"{name}: the compiled grammar rejects a reply that follows the schema")
            other = tok.encode('{"foo": 1}', add_special_tokens=False)
            if len(g.validate_tokens(other)) == len(other):
                fail(f"{name}: the compiled grammar accepts an object outside the schema")
            if not (g.accept_tokens("check", ids + [tok.eos_token_id]) and g.is_terminated()):
                fail(f"{name}: generation would not end after the JSON object")
            n_schemas += 1
except SystemExit:
    raise
except BaseException as e:  # noqa: BLE001
    fail(e)

print(f"JUDGE ENV OK ({VERS}; {time.time() - T0:.0f} s): {type(mc.hf_config).__name__} {mc.architectures}, "
      f"{arch.total_num_hidden_layers} layers, head size {arch.head_size}, context {mc.max_model_len}, quantization "
      f"{mc.quantization}, KV cache {vc.cache_config.cache_dtype}, attention backend "
      f"{getattr(vc.attention_config.backend, 'name', vc.attention_config.backend)}, structured outputs {so.backend} "
      f"(free whitespace {'off' if so.disable_any_whitespace else 'on'}), {read} Gemma 4 config reads, chat template "
      f"renders with thinking off, {n_schemas} RadMatch schemas compiled"
      + (" [PRETEND GPU: test mode]" if a.pretend_gpu else ""), flush=True)
