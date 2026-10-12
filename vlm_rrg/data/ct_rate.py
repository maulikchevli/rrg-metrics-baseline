"""CT-RATE dataset + LLaVA-style collator for base-LLM RRG.

CT-RATE layout on disk:
    /workspace/data/ct_rate/{split}/{split}_N/{split}_N_A/{split}_N_A_M.nii.gz
where N is patient index, A is study letter, M is reconstruction index.

Reports CSV columns:
    VolumeName, ClinicalInformation_EN, Technique_EN, Findings_EN, Impressions_EN

This module produces (volume, findings) pairs matching Wald et al. (COLIPRI,
arXiv:2510.15042v2, Section 4.1): 160^3 @ 2mm preprocessing, Findings only,
no chat template, base LLM downstream.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from colipri_preprocess import PreprocessConfig, build_transform, preprocess_ct


# --------------------------------------------------------------------------- #
# Symbolic-worksheet loader (the original rendered STRUCTURED FINDINGS block).
# --------------------------------------------------------------------------- #

_WORKSHEET_END_MARKER = "=== INFORMED MODE"
_WORKSHEET_START_MARKER = "STRUCTURED FINDINGS:"
_WORKSHEET_CLASSIFIER_MARKER = "# CLASSIFIER"


def _extract_worksheet_block(user_content: str, include_classifier: bool = False) -> str:
    """Extract the MEASURED FINDINGS section from the original user turn.

    Cuts applied, in order:
      1. Directive tail: strip everything from "=== INFORMED MODE ..." onward
         (writer instructions the base LLM never saw a chat template for).
      2. Classifier tail: strip everything from "# CLASSIFIER" onward IF
         `include_classifier=False` (hybrid v1 default). If True (hybrid v2),
         keep CLASSIFIER + ADDITIONAL PRESENCE SIGNALS sections.
      3. Head: strip the leading "STRUCTURED FINDINGS:\\n" so the collator
         owns the section header (avoids double-heading when the collator's
         worksheet_prefix_template also prepends "STRUCTURED FINDINGS:\\n").
    """
    idx = user_content.find(_WORKSHEET_END_MARKER)
    body = (user_content[:idx] if idx >= 0 else user_content).strip()
    if not include_classifier:
        cidx = body.find(_WORKSHEET_CLASSIFIER_MARKER)
        if cidx >= 0:
            body = body[:cidx].rstrip()
    if body.startswith(_WORKSHEET_START_MARKER):
        body = body[len(_WORKSHEET_START_MARKER):].lstrip("\n").rstrip()
    return body


def load_worksheet_map(
    jsonl_paths,
    include_system_prompt: bool = False,
    include_classifier: bool = False,
) -> dict[str, str]:
    """Read one or more jsonl files (the original SFT format) and return a dict
    stem -> worksheet text. If a stem appears in multiple files, the LAST
    occurrence wins (call with paths in preferred-fallback order).

    we keys by stem (`train_10000_a_1`); our dataset keys by VolumeName
    (`train_10000_a_1.nii.gz`). Callers convert VolumeName -> stem via
    `.replace(".nii.gz", "")`.

    Args:
      include_system_prompt: if True, prepend the original system prompt
        (messages[0], the "You are an experienced thoracic radiologist..."
        cue-interpretation message) to the worksheet body with a blank-line
        separator. Used by hybrid v2 to preserve the base LLM's pretrained
        ability to read [cue] tags under LoRA fine-tuning.
      include_classifier: forwarded to `_extract_worksheet_block`. If True,
        keep the # CLASSIFIER + ADDITIONAL PRESENCE SIGNALS sections in the
        worksheet body. Used by hybrid v2.
    """
    if isinstance(jsonl_paths, (str, Path)):
        jsonl_paths = [jsonl_paths]
    out: dict[str, str] = {}
    for p in jsonl_paths:
        p = Path(p)
        with open(p) as fh:
            for line in fh:
                obj = json.loads(line)
                stem = obj["stem"]
                messages = obj["messages"]
                # user turn = messages[1] in the original schema (system, user, assistant)
                user_content = next(
                    m["content"] for m in messages if m["role"] == "user"
                )
                body = _extract_worksheet_block(
                    user_content, include_classifier=include_classifier,
                )
                if include_system_prompt:
                    system_content = next(
                        (m["content"] for m in messages if m["role"] == "system"),
                        "",
                    )
                    if system_content:
                        # Restore the original SFT order: SYSTEM, then USER starting
                        # with "STRUCTURED FINDINGS:". When include_system_prompt
                        # is True, the loader owns the full prompt structure;
                        # the collator's `worksheet_prefix_template` should be
                        # set to "" (empty string) in the config so the collator
                        # doesn't duplicate the "STRUCTURED FINDINGS:" header.
                        body = (
                            f"{system_content.strip()}\n\n"
                            f"{_WORKSHEET_START_MARKER}\n{body}"
                        )
                out[stem] = body
    return out


_VNAME_RE = re.compile(r"^(?P<split>train|valid)_(?P<pt>\d+)_(?P<study>[a-z])_(?P<recon>\d+)\.nii\.gz$")


def _parse_volume_name(volume_name: str) -> dict:
    m = _VNAME_RE.match(volume_name)
    if m is None:
        raise ValueError(f"VolumeName does not match expected pattern: {volume_name!r}")
    return {
        "split": m["split"],
        "patient": int(m["pt"]),
        "study": m["study"],
        "recon": int(m["recon"]),
    }


def resolve_volume_path(root: Path | str, volume_name: str) -> Path:
    root = Path(root)
    parts = _parse_volume_name(volume_name)
    split_dir_map = {"train": "train", "valid": "validation"}
    split_dir = split_dir_map[parts["split"]]
    prefix = parts["split"]
    pt = parts["patient"]
    study = parts["study"]
    return root / split_dir / f"{prefix}_{pt}" / f"{prefix}_{pt}_{study}" / volume_name


def _lowest_recon_per_study(df: pd.DataFrame) -> pd.DataFrame:
    parsed = df["VolumeName"].apply(_parse_volume_name).apply(pd.Series)
    df = df.reset_index(drop=True).join(parsed)
    df = df.sort_values(["patient", "study", "recon"]).drop_duplicates(
        subset=["patient", "study"], keep="first"
    )
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Preprocessing config: paper uses 160^3 @ 2mm (not the shipped 192^3 default)
# --------------------------------------------------------------------------- #

def paper_preprocess_config() -> PreprocessConfig:
    """PreprocessConfig for RRG downstream.

    Uses 192^3 -- the released microsoft/colipri checkpoint has RoPE cached at
    192^3 and crashes on 160^3 input. Paper Section 3.2 mentions 160^3 for
    pretraining, but the SHIPPED model expects 192^3 (matches
    colipri.get_processor() default). Verified empirically 2026-09-02.
    """
    return PreprocessConfig(pipeline="colipri", input_size=192, spacing=2.0)


class CTRateDataset(Dataset):
    """Yields dicts: ``volume``, ``findings``, ``volume_name``.

    ``volume`` is (1, 160, 160, 160) float32 in [-1, 1] (COLIPRI-native).
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        reports_csv: str | Path,
        cache_dir: str | Path | None = None,
        preprocess_config: PreprocessConfig | None = None,
        dedup_recons: bool = True,
        max_samples: int | None = None,
        embeddings_dir: str | Path | None = None,
        weights_dir: str | Path | None = None,
        expected_labels_yaml: str | Path | None = None,
        worksheet_jsonl: str | Path | list | None = None,
        worksheet_include_system_prompt: bool = False,
        worksheet_include_classifier: bool = False,
        train_subset_size: int | None = None,
        train_subset_seed: int = 0,
    ) -> None:
        """
        embeddings_dir: if set, __getitem__ returns precomputed COLIPRI patch
        embeddings from `.pt` files under this dir (one file per VolumeName,
        keyed `tokens`, shape (N_patches, 768)). In this mode the raw image
        is NOT loaded and no on-the-fly preprocessing / encoder forward runs.
        Massively faster training loop; requires the extraction script to have
        been run first (image_route/scripts/extract_colipri_embeddings.py).

        weights_dir: if set (only meaningful together with embeddings_dir
        pointing at the WHOLE-SCAN 13824-token cache), __getitem__ also loads
        the (K, 13824) fp16 fractional-occupancy tensor produced by
        image_route/scripts/extract_anatomical_token_labels.py. Consumed by the medarc
        vision_pool_mode variants. Filters the dataframe to only rows that
        have BOTH a token cache and a weights cache.

        expected_labels_yaml: if set (only meaningful with weights_dir), the
        labels YAML path stamped into the weights cache payload is compared
        against this at first-load. A mismatch raises to prevent the
        silent-drift trap where the config's `anatomical_labels_config` is
        edited (renamed slots, reordered anatomies) without rebuilding the
        weights cache.
        """
        assert split in {"train", "validation"}
        self.root = Path(root)
        self.split = split

        df = pd.read_csv(reports_csv)
        required = {"VolumeName", "Findings_EN"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Reports CSV missing columns: {missing}")
        df = df.dropna(subset=["Findings_EN"]).reset_index(drop=True)
        if dedup_recons:
            df = _lowest_recon_per_study(df)
        # max_samples is applied AFTER cache filters below so smoke runs
        # actually get N samples, not "N minus whatever was missing on disk".
        self._max_samples = max_samples if (max_samples is not None and max_samples > 0) else None
        self.df = df

        self.preprocess_config = preprocess_config or paper_preprocess_config()
        self._transform = build_transform(self.preprocess_config)

        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.embeddings_dir = Path(embeddings_dir) if embeddings_dir else None
        self.weights_dir = Path(weights_dir) if weights_dir else None
        self.expected_labels_yaml = (
            str(expected_labels_yaml) if expected_labels_yaml else None
        )
        # Only validated once, at first _load_weights() call; None afterward.
        self._weights_labels_yaml_verified: bool = False
        if self.weights_dir is not None and self.embeddings_dir is None:
            raise ValueError(
                "weights_dir requires embeddings_dir (both caches loaded per scan)."
            )
        # Silent-drift guard: warn if the weights cache is older than the
        # whole-scan token cache -- likely means someone re-ran the whole-scan
        # extractor with different preprocessing, invalidating the (K, 13824)
        # spatial mapping. Cheap mtime comparison on the two directories.
        if self.weights_dir is not None and self.embeddings_dir is not None:
            try:
                emb_mtime = self.embeddings_dir.stat().st_mtime
                w_mtime = self.weights_dir.stat().st_mtime
                if w_mtime < emb_mtime:
                    print(f"[CTRateDataset] WARN: weights_dir ({self.weights_dir}) "
                          f"is OLDER than embeddings_dir ({self.embeddings_dir}). "
                          f"If the whole-scan cache was rebuilt with different "
                          f"preprocessing (image_size, spacing, patch grid), the "
                          f"weights map to WRONG patches. Rebuild the sidecar with "
                          f"image_route/scripts/extract_anatomical_token_labels.py.")
            except FileNotFoundError:
                pass       # will fail loud on first __getitem__ anyway
        # If embeddings mode, filter rows to only those with a cached embedding
        # on disk. Prevents dataloader stalls on missing scans (e.g., the
        # corrupt train_9510_a_1.nii.gz that failed extraction). If weights_dir
        # is also set, additionally require the weights cache to exist.
        if self.embeddings_dir is not None:
            def _exists(vn: str) -> bool:
                stem = vn.replace(".nii.gz", ".pt")
                if not (self.embeddings_dir / stem).exists():
                    return False
                if self.weights_dir is not None and not (self.weights_dir / stem).exists():
                    return False
                return True
            keep = self.df["VolumeName"].apply(_exists)
            n_before = len(self.df)
            self.df = self.df[keep].reset_index(drop=True)
            n_dropped = n_before - len(self.df)
            if n_dropped > 0:
                what = "embedding" if self.weights_dir is None else "embedding+weights"
                print(f"[CTRateDataset] {n_dropped} scans dropped (no {what} on disk); "
                      f"{len(self.df)} remain")

        # Symbolic-worksheet filter: intersect with the original rendered stems.
        self._worksheets: dict[str, str] | None = None
        if worksheet_jsonl is not None:
            self._worksheets = load_worksheet_map(
                worksheet_jsonl,
                include_system_prompt=worksheet_include_system_prompt,
                include_classifier=worksheet_include_classifier,
            )
            def _has_worksheet(vn: str) -> bool:
                return vn.replace(".nii.gz", "") in self._worksheets
            keep = self.df["VolumeName"].apply(_has_worksheet)
            n_before = len(self.df)
            self.df = self.df[keep].reset_index(drop=True)
            n_dropped = n_before - len(self.df)
            print(f"[CTRateDataset] worksheet map: {len(self._worksheets)} stems "
                  f"loaded; {n_dropped} scans dropped for missing worksheet; "
                  f"{len(self.df)} remain")

        # Apply max_samples AFTER all cache/worksheet filters so smoke runs
        # actually get N samples, not fewer.
        if self._max_samples is not None and len(self.df) > self._max_samples:
            self.df = self.df.head(self._max_samples).reset_index(drop=True)

        # train_subset_size: training-sample scaling ablation. Takes a
        # VolumeName-hash-ordered subset of the (already-filtered, deduped)
        # training set, so subset[N] is a strict subset of subset[M] for N<M
        # EVEN IF the available pool later grows/shrinks (because the order
        # is a stable function of the VolumeName strings, not row positions).
        # Applies only when split=='train'. If the requested size exceeds
        # the available pool, we KEEP the full pool and emit a warning.
        if (train_subset_size is not None
                and max_samples is not None
                and train_subset_size > 0 and max_samples > 0):
            raise ValueError(
                "CTRateDataset: setting both `max_samples` (deterministic head) "
                "and `train_subset_size` (seeded random subset) at the same time "
                "is ambiguous. Pick one."
            )
        self._train_subset_size = train_subset_size if (
            train_subset_size is not None and train_subset_size > 0
        ) else None
        self._train_subset_seed = int(train_subset_seed)
        if self._train_subset_size is not None and split == "train":
            n_pool = len(self.df)
            if self._train_subset_size > n_pool:
                print(f"[CTRateDataset] WARN: train_subset_size={self._train_subset_size} "
                      f"> available pool {n_pool}; using the full pool.")
            else:
                # Stable, pool-growth-safe nesting: order each VolumeName by a
                # SHA1 hash prefixed with the seed. The sort is on string
                # identity, so adding/removing scans later shifts positions
                # but keeps the sort key the same for every scan still in
                # the pool. subset[N] remains a strict subset of subset[M].
                import hashlib
                def _key(vn: str) -> str:
                    s = f"{self._train_subset_seed}:{vn}".encode()
                    return hashlib.sha1(s).hexdigest()
                ordered = sorted(self.df["VolumeName"].tolist(), key=_key)
                chosen_names = set(ordered[: self._train_subset_size])
                keep = self.df["VolumeName"].isin(chosen_names)
                self.df = self.df[keep].reset_index(drop=True)
                print(f"[CTRateDataset] train_subset: {self._train_subset_size}/{n_pool} "
                      f"scans sampled with seed={self._train_subset_seed} "
                      f"(nested-on-VolumeName across subset sizes).")

    def __len__(self) -> int:
        return len(self.df)

    def _expected_shape(self) -> tuple[int, int, int, int]:
        s = self.preprocess_config.input_size
        if isinstance(s, int):
            return (1, s, s, s)
        return (1, *tuple(int(x) for x in s))

    def _load_volume(self, volume_name: str) -> torch.Tensor:
        expected = self._expected_shape()
        if self.cache_dir is not None:
            cache_path = self.cache_dir / (volume_name.replace(".nii.gz", ".pt"))
            if cache_path.exists():
                tensor = torch.load(cache_path, map_location="cpu", weights_only=True)
                # Silent-bug guard: if cached tensor doesn't match config's input_size,
                # recompute (config changed since last preprocess). Prevents shipping
                # 192^3 tensors when config says 160^3, which happened 2026-09-01.
                if tuple(tensor.shape) == expected:
                    return tensor

        path = resolve_volume_path(self.root, volume_name)
        image = preprocess_ct(path, config=self.preprocess_config, transform=self._transform)
        tensor = image.data.float()

        if self.cache_dir is not None:
            cache_path = self.cache_dir / (volume_name.replace(".nii.gz", ".pt"))
            torch.save(tensor, cache_path)
        return tensor

    def _load_embedding(self, volume_name: str) -> dict:
        """Load precomputed vision embedding for this scan.

        Returns the full payload dict. Two cache formats supported:
          - whole-scan (used by the "global"/Perceiver arm and by the medarc
            variants when combined with a weights cache): keys are
            {"tokens": (N=13824, 768) bf16}
          - anatomical (used by the "anatomical" mask-pool arm): keys are
            {"tokens": (K=47, 768) bf16, "presence": (K,) uint8,
             "format_version": "anatomical_v1", "num_slots": 47}
        Caller distinguishes via the "format_version" key (absent -> whole-scan).

        Runtime validation: if the payload carries a `format_version`, hard-check
        it against the expected tag. Prevents the silent-drift failure mode where
        the labels YAML is edited between extraction and training (so cache K
        no longer matches config K but load succeeds and the model quietly
        pools wrong slots).
        """
        path = self.embeddings_dir / (volume_name.replace(".nii.gz", ".pt"))
        payload = torch.load(path, map_location="cpu", weights_only=True)
        fv = payload.get("format_version")
        if fv is not None and fv != "anatomical_v1":
            raise ValueError(
                f"Unexpected cache format_version={fv!r} at {path}; "
                f"expected 'anatomical_v1' or an unversioned whole-scan cache."
            )
        return payload

    def _load_weights(self, volume_name: str) -> torch.Tensor:
        """Load the sidecar (K, 13824) fp16 fractional-occupancy tensor.

        Written by image_route/scripts/extract_anatomical_token_labels.py with
        format_version='anatomical_weights_v1'. Consumed by the medarc pool
        modes. Fails loud on a version mismatch so a stale cache cannot be
        silently paired with a newer training config.

        On the first successful load, if `expected_labels_yaml` was passed to
        the Dataset constructor, cross-check the payload's stamped
        `labels_yaml` field. Mismatch => raise. This catches the silent-drift
        trap where the labels YAML is renamed/edited (adds anatomies, changes
        slot ordering, etc.) without the cache being rebuilt.
        """
        assert self.weights_dir is not None, "weights_dir must be set to call _load_weights"
        path = self.weights_dir / (volume_name.replace(".nii.gz", ".pt"))
        payload = torch.load(path, map_location="cpu", weights_only=True)
        fv = payload.get("format_version")
        # v1 -> original K=63 cache from extract_anatomical_token_labels.py
        # v3 -> K=64 cache from extend_anatomical_weights_v3.py (drops dead
        #       lung_tumor + bone_lesion, appends LUNA nodule + TotalSeg effusions)
        if fv not in ("anatomical_weights_v1", "anatomical_weights_v3"):
            raise ValueError(
                f"Unexpected weights cache format_version={fv!r} at {path}; "
                f"expected 'anatomical_weights_v1' or 'anatomical_weights_v3'."
            )
        if not self._weights_labels_yaml_verified and self.expected_labels_yaml is not None:
            stamped = payload.get("labels_yaml")
            if stamped != self.expected_labels_yaml:
                raise ValueError(
                    f"Weights cache was built from labels_yaml={stamped!r}, "
                    f"but this training run uses "
                    f"anatomical_labels_config={self.expected_labels_yaml!r}. "
                    f"Rebuild the cache with "
                    f"image_route/scripts/extract_anatomical_token_labels.py --labels-yaml {self.expected_labels_yaml}."
                )
            self._weights_labels_yaml_verified = True
        return payload["weights"]     # (K, 13824) fp16

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        volume_name: str = row["VolumeName"]
        if self.embeddings_dir is not None:
            # Fast path: load precomputed embedding, skip image + encoder.
            payload = self._load_embedding(volume_name)
            out = {
                "vision_embeds": payload["tokens"],   # (N, 768) or (K, 768)
                "findings": str(row["Findings_EN"]).strip(),
                "volume_name": volume_name,
            }
            # Anatomical cache: forward presence mask so the collator + model
            # can turn off attention on absent anatomies.
            if "presence" in payload:
                out["presence"] = payload["presence"]  # (K,) uint8
            # Sidecar weights cache: only present in the medarc-arm path.
            if self.weights_dir is not None:
                out["weights"] = self._load_weights(volume_name)   # (K, 13824) fp16
            if self._worksheets is not None:
                out["worksheet"] = self._worksheets[volume_name.replace(".nii.gz", "")]
            return out
        volume = self._load_volume(volume_name)
        out = {
            "volume": volume,
            "findings": str(row["Findings_EN"]).strip(),
            "volume_name": volume_name,
        }
        if self._worksheets is not None:
            out["worksheet"] = self._worksheets[volume_name.replace(".nii.gz", "")]
        return out


# --------------------------------------------------------------------------- #
# Collator: base LLM, no chat template, Findings only.
# --------------------------------------------------------------------------- #

@dataclass
class ReportCollator:
    """Batches into the tensors ColipriQwenRRG.forward expects.

    Output dict:
      volumes    : (B, 1, X, Y, Z) float32
      input_ids  : (B, L) long   -- Findings text tokens, RIGHT-padded
      attn_mask  : (B, L) long   -- 1 real, 0 pad
      labels     : (B, L) long   -- copy of input_ids with pad -> -100

    The model prepends projected visual tokens (with labels=-100) to these
    text tensors; the collator does NOT know how many vision tokens there
    will be. That means the vision-side padding/label handling lives in the
    model, not here.

    Hybrid mode: if `worksheet_prefix_template` is set AND the sample carries
    a `worksheet` field, the collator prepends the rendered worksheet as a
    prompt prefix (labels=-100) so the LLM sees "STRUCTURED FINDINGS: <ws>
    ... FINDINGS: <target>" and only the target-report tokens contribute
    to the loss.
    """

    tokenizer: object
    max_length: int = 640
    append_eos: bool = True
    worksheet_prefix_template: str | None = None
    # Header stitching around the worksheet prompt. Defaults reproduce
    # "STRUCTURED FINDINGS:\n{worksheet}\n\nFINDINGS:\n".
    worksheet_target_sep: str = "\n\nFINDINGS:\n"

    def __post_init__(self):
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self._pad_id: int = self.tokenizer.pad_token_id
        self._eos_id: int = self.tokenizer.eos_token_id
        self._n_truncated: int = 0
        self._bpe_boundary_checked: bool = False

    def _tokenize(self, text: str) -> torch.Tensor:
        # No special tokens (no BOS): the base LLM sees a raw sequence and
        # LLaVA-style downstream prepends visual embeddings, so a BOS in the
        # text position would be wrong.
        ids = self.tokenizer(
            text, add_special_tokens=False, truncation=True,
            max_length=self.max_length - (1 if self.append_eos else 0),
        ).input_ids
        if self.append_eos and self._eos_id is not None:
            ids = ids + [self._eos_id]
        return torch.tensor(ids, dtype=torch.long)

    def _tokenize_hybrid(self, worksheet: str, findings: str) -> tuple[torch.Tensor, int]:
        """Tokenize [worksheet-prompt] + [target findings + EOS] and return
        (full_ids, prompt_len). Prompt ids will be masked (-100) in labels.

        Budget policy: target report is treated as sacred (never truncated);
        worksheet is truncated from its END (drops classifier tail before
        numeric-findings head, since the original format lists numeric MEASURED
        FINDINGS first, then CLASSIFIER, then ADDITIONAL PRESENCE SIGNALS).
        Header + separator are also sacred.
        """
        header = self.worksheet_prefix_template  # e.g. "STRUCTURED FINDINGS:\n"
        sep = self.worksheet_target_sep          # e.g. "\n\nFINDINGS:\n"

        header_ids = self.tokenizer(header, add_special_tokens=False).input_ids
        sep_ids = self.tokenizer(sep, add_special_tokens=False).input_ids
        target_ids = self.tokenizer(findings, add_special_tokens=False).input_ids
        if self.append_eos and self._eos_id is not None:
            target_ids = target_ids + [self._eos_id]

        # One-time BPE boundary check: piece-wise tokenization can diverge
        # from end-to-end at merge boundaries. Warn (not raise) if the joined
        # tokenization drifts -- the model still sees valid tokens, but
        # `prompt_len` math is only exact when boundaries are clean.
        if not self._bpe_boundary_checked:
            self._bpe_boundary_checked = True
            joined_prompt = self.tokenizer(
                header + worksheet + sep, add_special_tokens=False,
            ).input_ids
            piece_prompt = header_ids + \
                self.tokenizer(worksheet, add_special_tokens=False).input_ids + \
                sep_ids
            drift = len(joined_prompt) - len(piece_prompt)
            if drift != 0:
                print(f"[collator] WARN: BPE boundary drift = {drift} tokens "
                      f"(joined={len(joined_prompt)} vs piece-sum={len(piece_prompt)}). "
                      f"prompt_len may be off by this many; usually harmless "
                      f"(<3 tokens) but flag if drift grows.")

        # Budget for worksheet tokens
        fixed = len(header_ids) + len(sep_ids) + len(target_ids)
        ws_budget = max(0, self.max_length - fixed)
        # Tokenize once without truncation to know the true length; use that
        # to detect actual truncation events (not exact-fit false positives).
        ws_ids_full = self.tokenizer(
            worksheet, add_special_tokens=False,
        ).input_ids
        if len(ws_ids_full) > ws_budget:
            ws_ids = ws_ids_full[:ws_budget]
            self._n_truncated += 1
        else:
            ws_ids = ws_ids_full

        # Fail loud if target alone (header + sep + target) exceeds budget;
        # silent truncation would eat the target and corrupt labels. Should
        # never fire with sane max_length (>= ~1200): CT-RATE Findings_EN max
        # is ~1150 tokens with a ~10-token fixed overhead.
        if fixed > self.max_length:
            raise RuntimeError(
                f"[collator] fixed prompt+target ({fixed} tokens) exceeds "
                f"max_length ({self.max_length}). Would silently truncate the "
                f"target. Raise max_length or drop this sample."
            )
        prompt_ids = header_ids + ws_ids + sep_ids
        full_ids = prompt_ids + target_ids
        prompt_len = len(prompt_ids)
        return torch.tensor(full_ids, dtype=torch.long), prompt_len

    def build_hybrid_prompt_ids(
        self, worksheet: str, prompt_budget: int | None = None,
    ) -> torch.Tensor:
        """Inference-time: build hybrid prompt-only ids (no target, no EOS).

        Returns a 1-D LongTensor of shape (L_prompt,) containing
        `header_ids + ws_ids + sep_ids`. ws_ids is truncated from the end if
        its length exceeds `prompt_budget - fixed`. Used by `infer.py` to
        feed the SAME worksheet-conditioned prompt the model saw at training
        time (minus the target) into `model.generate(prompt_ids=...)`.

        prompt_budget defaults to self.max_length. For infer, a smaller
        budget (e.g. 2500) leaves room for max_new_tokens generation.
        """
        if prompt_budget is None:
            prompt_budget = self.max_length
        header = self.worksheet_prefix_template or ""
        sep = self.worksheet_target_sep
        header_ids = self.tokenizer(header, add_special_tokens=False).input_ids
        sep_ids = self.tokenizer(sep, add_special_tokens=False).input_ids
        fixed = len(header_ids) + len(sep_ids)
        ws_budget = max(0, prompt_budget - fixed)
        ws_ids_full = self.tokenizer(worksheet, add_special_tokens=False).input_ids
        if len(ws_ids_full) > ws_budget:
            ws_ids = ws_ids_full[:ws_budget]
            self._n_truncated += 1
        else:
            ws_ids = ws_ids_full
        prompt_ids = header_ids + ws_ids + sep_ids
        return torch.tensor(prompt_ids, dtype=torch.long)

    def __call__(self, batch: list[dict]) -> dict:
        B = len(batch)
        # Dual-mode: cached-embeddings path (vision_embeds) or online-encode
        # path (volumes). The dataset returns exactly one of the two keys.
        if "vision_embeds" in batch[0]:
            vision_embeds = torch.stack([b["vision_embeds"] for b in batch], dim=0)
            volumes = None
        else:
            vision_embeds = None
            volumes = torch.stack([b["volume"] for b in batch], dim=0)

        # Anatomical arm: propagate (K,) presence mask per sample. Only present
        # in that cache format; whole-scan cache omits it.
        if "presence" in batch[0]:
            presence = torch.stack([b["presence"] for b in batch], dim=0)  # (B, K) uint8
        else:
            presence = None
        # Medarc arm: propagate (K, N) fractional weights per sample.
        if "weights" in batch[0]:
            weights = torch.stack([b["weights"] for b in batch], dim=0)   # (B, K, N) fp16
        else:
            weights = None

        hybrid = (
            self.worksheet_prefix_template is not None
            and "worksheet" in batch[0]
        )
        if hybrid:
            id_list = []
            prompt_lens = []
            for b in batch:
                ids, plen = self._tokenize_hybrid(b["worksheet"], b["findings"])
                id_list.append(ids)
                prompt_lens.append(plen)
        else:
            id_list = [self._tokenize(b["findings"]) for b in batch]
            prompt_lens = [0] * B
        L = max(t.numel() for t in id_list)

        input_ids = torch.full((B, L), self._pad_id, dtype=torch.long)
        attn_mask = torch.zeros((B, L), dtype=torch.long)
        for i, t in enumerate(id_list):
            input_ids[i, :t.numel()] = t
            attn_mask[i, :t.numel()] = 1

        labels = input_ids.clone()
        labels[attn_mask == 0] = -100
        # Hybrid: mask prompt-prefix tokens so only target-report tokens
        # contribute to the LM loss.
        if hybrid:
            for i, plen in enumerate(prompt_lens):
                labels[i, :plen] = -100

        out = {
            "input_ids": input_ids,
            "attn_mask": attn_mask,
            "labels": labels,
        }
        if vision_embeds is not None:
            out["vision_embeds"] = vision_embeds
        else:
            out["volumes"] = volumes
        if presence is not None:
            out["presence"] = presence
        if weights is not None:
            out["weights"] = weights
        return out


# --------------------------------------------------------------------------- #
# Qwen3-VL chat-template collator (for -Instruct model reproduction of
# Suprijadi et al. arXiv:2608.08713 whole-scan pipeline).
# --------------------------------------------------------------------------- #

@dataclass
class Qwen3VLChatCollator:
    """Wraps (vision, findings) in Qwen3-VL-Instruct chat template with
    <|image_pad|> placeholders that the model splices with projected vision
    embeddings at forward time (LLaVA / Qwen3-VL native pattern).

    Format:
        <|im_start|>system
        {system_message}<|im_end|>
        <|im_start|>user
        <|vision_start|><|image_pad|>×L<|vision_end|>{prompt}<|im_end|>
        <|im_start|>assistant
        {findings}<|im_end|>

    Label mask: -100 on everything except the assistant's findings response
    (findings tokens + closing <|im_end|> so the model learns to stop).

    Emits input_ids with L `<|image_pad|>` slots; the model MUST replace those
    positions with projected vision embeddings at forward time. Fails loud if
    the tokenizer doesn't have <|image_pad|> (i.e. non-Qwen3-VL family).
    """

    tokenizer: object
    num_vision_tokens: int
    prompt: str = "Write the Findings section of this chest CT report."
    max_findings_tokens: int = 640
    system_message: str = "You are a helpful assistant."

    def __post_init__(self):
        tok = self.tokenizer
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        self._pad_id: int = tok.pad_token_id
        self._image_pad_id: int = tok.convert_tokens_to_ids("<|image_pad|>")
        self._im_end_id: int = tok.convert_tokens_to_ids("<|im_end|>")
        if self._image_pad_id is None or self._image_pad_id == tok.unk_token_id:
            raise ValueError(
                "Qwen3VLChatCollator requires a tokenizer with <|image_pad|>; "
                "got unk — use Qwen3-VL-Instruct family."
            )
        prefix_str = (
            f"<|im_start|>system\n{self.system_message}<|im_end|>\n"
            f"<|im_start|>user\n<|vision_start|>"
        )
        mid_str = (
            f"<|vision_end|>{self.prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        self._prefix_ids: list[int] = tok(prefix_str, add_special_tokens=False).input_ids
        self._mid_ids: list[int] = tok(mid_str, add_special_tokens=False).input_ids
        self._image_pad_block: list[int] = [self._image_pad_id] * self.num_vision_tokens

    def __call__(self, batch: list[dict]) -> dict:
        B = len(batch)
        if "vision_embeds" in batch[0]:
            vision_embeds = torch.stack([b["vision_embeds"] for b in batch], dim=0)
            volumes = None
        else:
            vision_embeds = None
            volumes = torch.stack([b["volume"] for b in batch], dim=0)

        # Build per-sample full sequences with recorded (start, end) of the
        # findings span so we can mask everything else to -100.
        prefix_len = len(self._prefix_ids) + len(self._image_pad_block) + len(self._mid_ids)
        rows = []
        for b in batch:
            findings_ids = self.tokenizer(
                b["findings"], add_special_tokens=False,
                truncation=True, max_length=self.max_findings_tokens - 1,
            ).input_ids
            full = (
                self._prefix_ids
                + self._image_pad_block
                + self._mid_ids
                + findings_ids
                + [self._im_end_id]
            )
            f_start = prefix_len
            f_end = len(full)  # inclusive of closing <|im_end|>
            rows.append((full, f_start, f_end))

        L = max(len(f) for f, _, _ in rows)
        input_ids = torch.full((B, L), self._pad_id, dtype=torch.long)
        attn_mask = torch.zeros((B, L), dtype=torch.long)
        labels = torch.full((B, L), -100, dtype=torch.long)
        for i, (full, f_start, f_end) in enumerate(rows):
            n = len(full)
            input_ids[i, :n] = torch.tensor(full, dtype=torch.long)
            attn_mask[i, :n] = 1
            labels[i, f_start:f_end] = input_ids[i, f_start:f_end]

        out = {"input_ids": input_ids, "attn_mask": attn_mask, "labels": labels}
        if vision_embeds is not None:
            out["vision_embeds"] = vision_embeds
        else:
            out["volumes"] = volumes
        return out

    def build_inference_prompt_ids(self) -> torch.Tensor:
        """Returns (1, T) input_ids ending at `<|im_start|>assistant\\n`, ready
        for `model.generate(...)`. Vision splicing happens in the model."""
        ids = (
            self._prefix_ids + self._image_pad_block + self._mid_ids
        )
        return torch.tensor(ids, dtype=torch.long).unsqueeze(0)
