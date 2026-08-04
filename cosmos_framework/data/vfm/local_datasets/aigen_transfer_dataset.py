# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Aigen local transfer dataset: (depth/seg control images, target RGB, caption) pairs.

Reads the Aigen "canonical layout" used by ml-aigen-alchemy datasets:

    <root>/images/<id>.jpg                          — target RGB (real camera capture)
    <root>/depth/<id>.png                           — uint8 grayscale depth, far=bright
    <root>/labels/<id>.png                          — uint8 index segmentation mask (0-9)
    <root>/labels/<id>_caption_structured.json      — structured caption (dict)

Each yielded sample is in the ``image_transfer`` joint-dataloader format that
``TransferToTrainingFormat`` produces and ``build_transfer_batch`` mirrors at
inference: ``images = [*control_items, target]`` as uint8 (C, H, W) tensors with
a shared-temporal-position SequencePlan. All vision items except the last are
automatically treated as clean conditioning by sequence packing (no noise, no
loss), so no loss masking is needed here.

Control-signal conventions (must match inference-time preprocessing):
  * depth is inverted (255 - x) to the near=bright disparity convention Cosmos3
    transfer was pretrained with, then replicated to 3 channels;
  * segmentation index masks are colorized with the Aigen 10-class palette.

Per-sample control mix: with probabilities ``(p_depth, p_seg, p_depth_seg,
p_none)`` the sample carries depth only, seg only, both (depth first, matching
``TransferHintKey`` enum order at inference), or no control at all (a plain
text-to-image sample — keeps CFG usable and counteracts control shortcutting).
Set ``(0, 0, 0, 1)`` for style-only training.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from PIL import Image

from cosmos_framework.data.vfm.sequence_packing import SequencePlan, add_special_tokens
from cosmos_framework.model.vfm.vlm.qwen3_vl.utils import tokenize_caption
from cosmos_framework.utils import log
from cosmos_framework.utils.lazy_config import instantiate as lazy_instantiate

# Aigen 10-class segmentation palette (index -> RGB), mirrors
# ml-aigen-alchemy/src/preprocessing.py SEG_COLORS_RGB.
_SEG_COLORS_RGB: list[tuple[int, int, int]] = [
    (0, 0, 0),  # 0 background/soil
    (255, 0, 0),  # 1 weed
    (0, 255, 0),  # 2 crop
    (0, 255, 255),  # 3 grass
    (255, 255, 255),  # 4 occlusion
    (255, 255, 0),  # 5 weed stem
    (255, 0, 255),  # 6 crop stem
    (0, 0, 255),  # 7 grass stem
    (0, 128, 128),  # 8 barrier
    (255, 155, 0),  # 9 obstruction
]

_SEG_LUT = np.zeros((256, 3), dtype=np.uint8)
for _i, _c in enumerate(_SEG_COLORS_RGB):
    _SEG_LUT[_i] = _c


def _load_target_rgb(path: Path) -> torch.Tensor:
    """Target RGB as uint8 (3, H, W)."""
    with Image.open(path) as im:
        arr = np.array(im.convert("RGB"))
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _load_depth_control(path: Path) -> torch.Tensor:
    """Depth control as uint8 (3, H, W): invert to near=bright, replicate channels."""
    with Image.open(path) as im:
        arr = np.asarray(im.convert("L"))
    inv = (255 - arr).astype(np.uint8)
    return torch.from_numpy(np.ascontiguousarray(np.stack([inv] * 3, axis=0)))


def _load_seg_control(path: Path) -> torch.Tensor:
    """Seg control as uint8 (3, H, W): colorize index mask with the Aigen palette."""
    with Image.open(path) as im:
        if im.mode in ("L", "P"):
            arr = _SEG_LUT[np.asarray(im.convert("L"))]
        else:
            arr = np.array(im.convert("RGB"))  # already color-coded
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class AigenTransferDataset(torch.utils.data.IterableDataset):
    """Infinite iterable over Aigen (control, target, caption) image-transfer samples."""

    def __init__(
        self,
        roots: list[str],
        control_mix: tuple[float, float, float, float] = (0.2, 0.3, 0.4, 0.1),
        cfg_dropout_rate: float = 0.1,
        require_structured_caption: bool = True,
        max_samples: int | None = None,
        seed: int = 0,
        tokenizer_config: Optional[Any] = None,
        max_caption_tokens: int = 2048,
        target: str = "rgb",
    ):
        """
        Args:
            roots: Dataset root directories in the Aigen canonical layout.
            control_mix: Probabilities for (depth-only, seg-only, depth+seg, no-control).
                Arms whose control file is missing for a sample are renormalized away.
            cfg_dropout_rate: Probability of dropping the caption (empty string) for CFG.
            require_structured_caption: Skip samples without a structured caption JSON
                (plain YOLO bbox .txt labels are not usable captions).
            max_samples: Optional cap on the discovered sample list (deterministic head
                after a seeded shuffle) — used for overfit smoke tests.
            seed: Base seed for sample-list shuffling and per-worker RNG.
            tokenizer_config: Lazy config for the VLM processor (same node the model
                uses, e.g. ``${model.config.vlm_config.tokenizer}``); provides the
                tokenizer for ``text_token_ids`` that PackingDataLoader budgets with.
            max_caption_tokens: Truncation cap for tokenized captions.
            target: "rgb" (default; controls -> RGB, the pretrained transfer direction) or
                "depth" — the depth-GENERATION experiment: ``images = [rgb, depth]``, RGB
                clean conditioning, inverted depth as the generated last item.
                ``control_mix`` is ignored and depth-less samples are skipped.
        """
        if target not in ("rgb", "depth"):
            raise ValueError(f"target must be 'rgb' or 'depth', got {target!r}")
        self.target = target
        if len(control_mix) != 4 or any(p < 0 for p in control_mix) or sum(control_mix) <= 0:
            raise ValueError(f"control_mix must be 4 non-negative probs with positive sum, got {control_mix}")
        self.control_mix = tuple(float(p) / sum(control_mix) for p in control_mix)
        self.cfg_dropout_rate = cfg_dropout_rate
        self.seed = seed
        self.max_caption_tokens = max_caption_tokens

        if tokenizer_config is None:
            raise ValueError("AigenTransferDataset requires tokenizer_config (for text_token_ids)")
        _vlm_proc = lazy_instantiate(tokenizer_config)
        self.vlm_tokenizer, _ = add_special_tokens(_vlm_proc.tokenizer)

        self.samples: list[dict[str, str | None]] = []
        for root in roots:
            root_path = Path(root)
            image_dir = root_path / "images"
            if not image_dir.is_dir():
                raise FileNotFoundError(f"AigenTransferDataset: no images/ directory under {root}")
            n_before = len(self.samples)
            for image_path in sorted(image_dir.glob("*.jpg")):
                stem = image_path.stem
                depth_path = root_path / "depth" / f"{stem}.png"
                seg_path = root_path / "labels" / f"{stem}.png"
                caption_path = root_path / "labels" / f"{stem}_caption_structured.json"
                prose_path = root_path / "labels" / f"{stem}_caption_prose.txt"
                if not depth_path.exists() and not seg_path.exists():
                    continue
                if target == "depth" and not depth_path.exists():
                    continue
                if require_structured_caption and not caption_path.exists():
                    continue
                self.samples.append(
                    dict(
                        image=str(image_path),
                        depth=str(depth_path) if depth_path.exists() else None,
                        seg=str(seg_path) if seg_path.exists() else None,
                        caption=str(caption_path) if caption_path.exists() else None,
                        # Dense prose (from scripts/convert_captions_to_prose.py) is
                        # preferred when present — it matches a caption distribution
                        # Cosmos3 was pretrained on; the compact crop_cam JSON is the
                        # fallback.
                        prose=str(prose_path) if prose_path.exists() else None,
                    )
                )
            log.info(f"AigenTransferDataset: {len(self.samples) - n_before} samples from {root}")

        if not self.samples:
            raise ValueError(f"AigenTransferDataset: no usable samples under {roots}")
        if max_samples is not None:
            random.Random(seed).shuffle(self.samples)
            self.samples = self.samples[:max_samples]
        log.info(f"AigenTransferDataset: {len(self.samples)} samples total, control_mix={self.control_mix}")

    def __len__(self) -> int:
        # Nominal epoch size for dataloader bookkeeping; iteration is infinite.
        return len(self.samples)

    def _pick_arm(self, rng: random.Random, has_depth: bool, has_seg: bool) -> tuple[bool, bool]:
        """Pick (use_depth, use_seg) from the mix, renormalizing over available arms."""
        arms = [(True, False), (False, True), (True, True), (False, False)]
        weights = [
            self.control_mix[0] if has_depth else 0.0,
            self.control_mix[1] if has_seg else 0.0,
            self.control_mix[2] if (has_depth and has_seg) else 0.0,
            self.control_mix[3],
        ]
        if sum(weights) <= 0:
            return (has_depth, has_seg)
        return rng.choices(arms, weights=weights, k=1)[0]

    def _build_sample(self, meta: dict[str, str | None], rng: random.Random) -> dict | None:
        rgb = _load_target_rgb(Path(meta["image"]))
        if self.target == "depth":
            # Depth generation: RGB is the (auto-clean) conditioning item, inverted depth
            # is the generated last item. Same inversion as the control loader — the
            # generated distribution must match the conditioning convention used elsewhere.
            controls = [rgb]
            target = _load_depth_control(Path(meta["depth"]))
        else:
            target = rgb
            use_depth, use_seg = self._pick_arm(rng, meta["depth"] is not None, meta["seg"] is not None)
            controls = []
            if use_depth:
                controls.append(_load_depth_control(Path(meta["depth"])))
            if use_seg:
                controls.append(_load_seg_control(Path(meta["seg"])))
        for control in controls:
            if control.shape != target.shape:
                log.warning(f"AigenTransferDataset: control/target shape mismatch for {meta['image']}, skipping")
                return None

        caption = ""
        if rng.random() >= self.cfg_dropout_rate:
            if meta["prose"] is not None:
                caption = Path(meta["prose"]).read_text().strip()
            elif meta["caption"] is not None:
                with open(meta["caption"]) as f:
                    caption = json.dumps(json.load(f))
        text_ids = tokenize_caption(caption, self.vlm_tokenizer, is_video=False)[: self.max_caption_tokens]

        h, w = target.shape[1], target.shape[2]
        image_size = torch.tensor([h, w, h, w], dtype=torch.float32)
        sample: dict = dict(
            ai_caption=caption,
            text_token_ids=torch.tensor(text_ids),
            selected_caption_type="transfer_caption",
            fps=30.0,
            padding_mask=torch.zeros((1, h, w), dtype=torch.float32),
            sequence_plan=SequencePlan(
                has_text=True,
                has_vision=True,
                condition_frame_indexes_vision=[],
                # Control and target items are pixel-aligned; shared temporal mRoPE
                # positions are what the transfer pretraining used (see
                # TransferToTrainingFormat and build_transfer_batch).
                share_vision_temporal_positions=True,
            ),
        )
        if controls:
            sample["images"] = [*controls, target]
            sample["num_frames"] = len(controls) + 1
            sample["dataset_name"] = "image_transfer"
            sample["image_size"] = [image_size] * (len(controls) + 1)
        else:
            # Plain text-to-image sample (style training / no-control arm).
            sample["images"] = target
            sample["num_frames"] = 1
            sample["dataset_name"] = "image_data"
            sample["image_size"] = image_size
        return sample

    def __iter__(self):
        # Shard across (dp rank x dataloader workers), mirroring SFTDataset.
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            dp_rank = torch.distributed.get_rank()
            dp_world = torch.distributed.get_world_size()
        else:
            dp_rank, dp_world = 0, 1
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            data_rank = dp_rank * worker_info.num_workers + worker_info.id
            total_ranks = dp_world * worker_info.num_workers
        else:
            data_rank, total_ranks = dp_rank, dp_world

        samples = list(self.samples)
        rng = random.Random(self.seed + data_rank * 12345 + 1)
        while True:
            rng.shuffle(samples)
            for meta in samples[data_rank::total_ranks] if total_ranks > 1 else samples:
                try:
                    sample = self._build_sample(meta, rng)
                except Exception as e:  # corrupt file etc. — skip, don't kill the run
                    log.warning(f"AigenTransferDataset: failed to build sample {meta['image']}: {e}")
                    continue
                if sample is not None:
                    yield sample
