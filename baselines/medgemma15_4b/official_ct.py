"""The official MedGemma 1.5 CT recipe, executed verbatim from the pinned notebooks.

The official Hugging Face CT example that the model card points to for CT
pre-processing is a notebook, not a module:
  google-health/medgemma @ a60a660, notebooks/high_dimensional_ct_hugging_face.ipynb
So instead of re-implementing it, this module parses the notebook with `ast`, pulls out
the statements we need and executes them unchanged (`exec` of the original AST nodes).
The notebook file is pinned by sha256, and every extracted snippet is checked against
its expected source, so a different clone fails loudly instead of silently changing
the recipe. Line numbers below are lines of the .ipynb JSON file.

  cell  9  L234-239  sort instances by InstanceNumber; MAX_SLICE = 85 uniform sampling
  cell 10  L266      pydicom.pixels.apply_rescale(dcm.pixel_array, dcm) -> HU
                     (DICOM only; used by check_official.py; CT-RATE NIfTI is already HU)
  cell 12  L305-328  norm(), window() (3 HU windows -> RGB), np.round -> uint8
  cell 14  L375-406  _encode() (PIL JPEG -> base64 data URI); interleaved message content
  cell 17  L481-487  AutoProcessor / AutoModelForImageTextToText loading (bf16, device_map)
  cell 19  L508-533  apply_chat_template -> generate(do_sample=False, max_new_tokens=2000)
                     -> post_process_image_text_to_text + prompt-echo removal
  cxr_anatomy_localization_with_hugging_face.ipynb cell 15 L313-315:
                     strip a thinking trace (<unused94>...<unused95>) if present
"""
from __future__ import annotations

import ast
import base64
import concurrent.futures  # noqa: F401  (the notebook uses `concurrent.futures` via `import concurrent`)
import hashlib
import io
import json
from pathlib import Path

import numpy as np

CT_NOTEBOOK = "notebooks/high_dimensional_ct_hugging_face.ipynb"
CT_NOTEBOOK_SHA256 = "75f527afbe81c9641490a7b2223788309d37589315779129257d625ebcd7efb1"
CXR_LOC_NOTEBOOK = "notebooks/cxr_anatomy_localization_with_hugging_face.ipynb"
CXR_LOC_NOTEBOOK_SHA256 = "d2e12122867e3de5c8b13903dcf4859a63810d8b38e30c1bfae85a634f39a52f"

# Snippets that must appear verbatim in the extracted code (guards against drift).
_EXPECT = {
    "sort": "dicom_instances = sorted(dicom_instances, key=lambda i: int(i.InstanceNumber))",
    "max_slice": "MAX_SLICE = 85",
    "sample": "dicom_instances = [dicom_instances[int(round(i / MAX_SLICE * (len(dicom_instances) - 1)))] for i in range(1, MAX_SLICE + 1)]",
    "rescale": "ct_volume_slices.append(pydicom.pixels.apply_rescale(dcm.pixel_array, dcm))",
    "windows": "window_clips = [(-1024, 1024), (-135, 215), (0, 80)]",
    "uint8": "windowed_slice = np.round(windowed_slice, 0).astype(np.uint8)",
    "jpeg": "format = 'jpeg'",
    "slice_label": "content.append({'type': 'text', 'text': f'SLICE {slice_number}'})",
    "generate": "generated_sequence = model.generate(**inputs, do_sample=False, max_new_tokens=2000)",
    "load_proc": "processor = transformers.AutoProcessor.from_pretrained(model_id, use_fast=True, **model_kwargs)",
    "thinking": "response = response.split('<unused95>', 1)[1].lstrip()",
}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _cells(path, sha):
    got = _sha256(path)
    if got != sha:
        raise RuntimeError(f"{path}: sha256 {got} != pinned {sha} (wrong clone / commit?)")
    nb = json.loads(Path(path).read_text())
    return [("".join(c["source"]), c["cell_type"]) for c in nb["cells"]]


def _parse(src):
    return ast.parse(src).body


def _is_assign_to(node, name):
    return isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)


def _is_call_expr(node, func_name):
    return (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name) and node.value.func.id == func_name)


def _compile(nodes, label):
    mod = ast.Module(body=list(nodes), type_ignores=[])
    return compile(mod, f"<official:{label}>", "exec")


def _unparse(nodes):
    return "\n".join(ast.unparse(n) for n in nodes)


class OfficialCT:
    """Holds the official code objects; every method execs the notebook's own statements."""

    def __init__(self, clone_dir):
        clone = Path(clone_dir)
        cells = _cells(clone / CT_NOTEBOOK, CT_NOTEBOOK_SHA256)
        c9, c10, c12, c14, c17, c19 = (_parse(cells[i][0]) for i in (9, 10, 12, 14, 17, 19))

        # cell 9: sort + sample (metadata request / auth statements are skipped)
        self._sel_nodes = [n for n in c9 if _is_assign_to(n, "dicom_instances")
                           and isinstance(n.value, ast.Call) and getattr(n.value.func, "id", "") == "sorted"]
        self._sel_nodes += [n for n in c9 if _is_assign_to(n, "MAX_SLICE")]
        self._sel_nodes += [n for n in c9 if isinstance(n, ast.If)]
        # cell 10: per-instance DICOM read + rescale to HU (the ThreadPoolExecutor `with` block)
        self._read_nodes = [n for n in c10 if _is_assign_to(n, "ct_volume_slices") or isinstance(n, ast.With)]
        # cell 12: norm/window defs + the per-slice windowing loop (GIF display code skipped)
        self._win_defs = [n for n in c12 if isinstance(n, ast.FunctionDef) and n.name in ("norm", "window")]
        self._win_loop = [n for n in c12 if _is_assign_to(n, "normalized_ct_volume_slices")
                          or (isinstance(n, ast.For) and getattr(n.iter, "id", "") == "ct_volume_slices")]
        # cell 14: _encode def, official instruction/query strings, message construction
        self._enc_defs = [n for n in c14 if isinstance(n, ast.FunctionDef) and n.name == "_encode"]
        self._prompt_nodes = [n for n in c14 if _is_assign_to(n, "instruction") or _is_assign_to(n, "query_text")]
        self._msg_nodes = [n for n in c14 if _is_assign_to(n, "content") or _is_assign_to(n, "messages")
                           or (isinstance(n, ast.Expr) and "content.append" in ast.unparse(n))
                           or (isinstance(n, ast.For) and "normalized_ct_volume_slices" in ast.unparse(n.iter))]
        # cell 17: model_kwargs + processor / model loading (model_id is bound by the caller)
        self._kw_nodes = [n for n in c17 if _is_assign_to(n, "model_kwargs")]
        self._proc_nodes = [n for n in c17 if _is_assign_to(n, "processor")]
        self._model_nodes = [n for n in c17 if _is_assign_to(n, "model")]
        # cell 19: tokenize, generate, post-process (the final display(Markdown(...)) is skipped)
        self._tok_nodes = [n for n in c19 if _is_assign_to(n, "inputs")]
        self._gen_nodes = [n for n in c19 if isinstance(n, ast.With)]
        self._post_nodes = [n for n in c19 if not (_is_assign_to(n, "inputs") or isinstance(n, ast.With)
                                                  or _is_call_expr(n, "display"))]
        # cxr_anatomy_localization notebook cell 15: thinking-trace removal
        loc = _cells(clone / CXR_LOC_NOTEBOOK, CXR_LOC_NOTEBOOK_SHA256)
        c15 = _parse(loc[15][0])
        self._think_nodes = [n for n in c15 if isinstance(n, ast.If) and "<unused95>" in ast.unparse(n.test)]

        self.source = {
            "select (cell 9)": _unparse(self._sel_nodes),
            "read_hu (cell 10)": _unparse(self._read_nodes),
            "window (cell 12)": _unparse(self._win_defs + self._win_loop),
            "encode+messages (cell 14)": _unparse(self._enc_defs + self._msg_nodes),
            "load (cell 17)": _unparse(self._kw_nodes + self._proc_nodes + self._model_nodes),
            "tokenize+generate+post (cell 19)": _unparse(self._tok_nodes + self._gen_nodes + self._post_nodes),
            "strip_thinking (cxr_loc cell 15)": _unparse(self._think_nodes),
        }
        allsrc = "\n".join(self.source.values())
        missing = [k for k, s in _EXPECT.items() if s not in allsrc]
        if missing:
            raise RuntimeError(f"official notebook code changed; missing snippets: {missing}")
        for name, nodes, n in (("select", self._sel_nodes, 3), ("read", self._read_nodes, 2),
                               ("win_defs", self._win_defs, 2), ("win_loop", self._win_loop, 2),
                               ("enc", self._enc_defs, 1), ("prompt", self._prompt_nodes, 2),
                               ("msg", self._msg_nodes, 5), ("kw", self._kw_nodes, 1),
                               ("proc", self._proc_nodes, 1), ("model", self._model_nodes, 1),
                               ("tok", self._tok_nodes, 1), ("gen", self._gen_nodes, 1),
                               ("post", self._post_nodes, 5), ("think", self._think_nodes, 1)):
            if len(nodes) != n:
                raise RuntimeError(f"official notebook: expected {n} '{name}' statements, found {len(nodes)}")

        import PIL.Image
        import pydicom  # window()'s signature annotation references pydicom.Dataset
        self._base_ns = {"np": np, "io": io, "base64": base64, "PIL": PIL, "pydicom": pydicom,
                         "concurrent": concurrent}
        self._defs_ns = dict(self._base_ns)
        exec(_compile(self._win_defs + self._enc_defs, "defs"), self._defs_ns)
        ns = {}
        exec(_compile(self._prompt_nodes, "prompt"), ns)
        self.notebook_instruction, self.notebook_query_text = ns["instruction"], ns["query_text"]
        self._code = {k: _compile(v, k) for k, v in (
            ("select", self._sel_nodes), ("read", self._read_nodes), ("win_loop", self._win_loop),
            ("msg", self._msg_nodes), ("kw", self._kw_nodes), ("proc", self._proc_nodes),
            ("model", self._model_nodes), ("tok", self._tok_nodes), ("gen", self._gen_nodes),
            ("post", self._post_nodes), ("think", self._think_nodes))}

    # ---- pre-processing ----------------------------------------------------------------
    def select_instances(self, instances):
        """Cell 9: sort by InstanceNumber, keep 85 uniformly sampled instances (if more)."""
        ns = {"dicom_instances": list(instances)}
        exec(self._code["select"], ns)
        return ns["dicom_instances"]

    def read_hu_slices(self, dicom_instances, download):
        """Cell 10 (DICOM path only): `download(instance) -> bytes`; returns HU slices."""
        ns = dict(self._base_ns, dicom_instances=dicom_instances, _download_dcm_instance=download)
        exec(self._code["read"], ns)
        return ns["ct_volume_slices"]

    def window_slices(self, ct_volume_slices):
        """Cell 12: 3-window RGB encoding, rounded to uint8 (one HxWx3 array per slice)."""
        ns = dict(self._defs_ns, ct_volume_slices=ct_volume_slices, dcm=None)
        exec(self._code["win_loop"], ns)
        return ns["normalized_ct_volume_slices"]

    def encode(self, rgb_uint8):
        """Cell 14 `_encode`: PIL JPEG (default quality) -> base64 data URI string."""
        return self._defs_ns["_encode"](rgb_uint8)

    def build_messages(self, normalized_ct_volume_slices, instruction, query_text):
        """Cell 14: [instruction] + per slice [image, "SLICE n"] + [query_text], one user turn."""
        ns = dict(self._defs_ns, normalized_ct_volume_slices=normalized_ct_volume_slices,
                  instruction=instruction, query_text=query_text)
        exec(self._code["msg"], ns)
        return ns["messages"]

    # ---- model -------------------------------------------------------------------------
    def load_processor(self, model_id):
        import torch, transformers
        ns = {"torch": torch, "transformers": transformers, "model_id": str(model_id)}
        exec(self._code["kw"], ns)
        exec(self._code["proc"], ns)
        return ns["processor"]

    def load_model(self, model_id):
        import torch, transformers
        ns = {"torch": torch, "transformers": transformers, "model_id": str(model_id)}
        exec(self._code["kw"], ns)
        exec(self._code["model"], ns)
        return ns["model"]

    def tokenize(self, processor, messages):
        """Cell 19, first statement: processor.apply_chat_template(..., tokenize=True)."""
        ns = {"processor": processor, "messages": messages}
        exec(self._code["tok"], ns)
        return ns["inputs"]

    def generate(self, processor, model, inputs):
        """Cell 19: generate (greedy, max_new_tokens=2000) + official post-processing.

        Returns the namespace (inputs on device, generated_sequence, medgemma_response)."""
        import torch
        ns = {"torch": torch, "processor": processor, "model": model, "inputs": inputs}
        exec(self._code["gen"], ns)
        exec(self._code["post"], ns)
        return ns

    def strip_thinking(self, response):
        """cxr_anatomy_localization notebook cell 15: drop a trace ending in <unused95>."""
        ns = {"response": response}
        exec(self._code["think"], ns)
        return ns["response"]
