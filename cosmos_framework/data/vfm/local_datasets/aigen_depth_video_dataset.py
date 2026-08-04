# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Aigen paired RGB+depth video clips for depth-GENERATION training.

Reads the clip datasets built by ml-aigen-etl ``scripts/cosmos/build_depth_video_dataset.py``:

    <root>/<split>/videos/rgb/<clip_id>.mp4     — RGB clip (correct timebase, native fps)
    <root>/<split>/videos/depth/<clip_id>.mp4   — frame-paired depth, ALREADY inverted to
                                                  the near=bright disparity convention
                                                  (invalid depth = 0/far, unlike the image
                                                  datasets which invert at load time)
    <root>/<split>/clips.jsonl                  — one row per clip (fps, sizes, captions)

Each sample is the transfer format with the item order FLIPPED relative to the pretrained
depth->RGB transfer direction: ``video = [rgb, depth]`` with
``share_vision_temporal_positions=True``. Sequence packing auto-conditions every vision
item except the last, so the model learns RGB -> depth video generation with no loss
masking and no model surgery.

Captions describe the RGB scene (that is the conditioning content); the structured
``caption_json`` is preferred and serialized exactly like the SFT loader does.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from cosmos_framework.data.vfm.local_datasets.helper import ffmpeg_decode_video
from cosmos_framework.data.vfm.sequence_packing import SequencePlan, add_special_tokens
from cosmos_framework.data.vfm.utils import VIDEO_RES_SIZE_INFO
from cosmos_framework.model.vfm.vlm.qwen3_vl.utils import tokenize_caption
from cosmos_framework.utils import log
from cosmos_framework.utils.lazy_config import instantiate as lazy_instantiate


def _pick_bucket(width: int, height: int, resolution: str) -> tuple[int, int]:
    """Nearest aspect bucket (target_h, target_w) for a clip at the given resolution tier."""
    buckets = VIDEO_RES_SIZE_INFO[resolution]
    ar = width / height
    best_key = min(
        (k for k in buckets if "," in k),
        key=lambda k: abs(math.log(ar / (int(k.split(",")[0]) / int(k.split(",")[1])))),
    )
    w, h = buckets[best_key]
    return h, w


def _cover_resize_hw(width: int, height: int, target_h: int, target_w: int) -> tuple[int, int]:
    """Resize dims (aspect-preserving) so the frame COVERS the target; center-crop follows."""
    scale = max(target_w / width, target_h / height)
    return int(round(height * scale)), int(round(width * scale))


def _decode_clip(path: str, start: int, n_frames: int, resize_hw: tuple[int, int],
                 crop: tuple[int, int, int, int]) -> Optional[torch.Tensor]:
    """Decode frames [start, start+n_frames) as uint8 (3, T, H, W), resized and cropped."""
    y, x, h, w = crop
    frames = []
    for idx, frame in enumerate(ffmpeg_decode_video(path, scale_hw=resize_hw, num_threads=2)):
        if idx < start:
            continue
        if idx >= start + n_frames:
            break
        frames.append(frame[y : y + h, x : x + w])
    if len(frames) < n_frames:
        return None
    arr = np.transpose(np.stack(frames, axis=0), (3, 0, 1, 2))  # THWC -> CTHW
    # float32 in [-1, 1]: the multi-vision-item VIDEO path requires pre-normalized items —
    # get_data_and_condition flattens each item with unsqueeze(0) and only skips the
    # (broken for lists) re-stack in _normalize_video_databatch_inplace when it sees
    # float32 (`is_preprocessed`); uint8 multi-item video ends up 6-D at the VAE.
    return torch.from_numpy(np.ascontiguousarray(arr)).float() / 127.5 - 1.0


class AigenDepthVideoDataset(torch.utils.data.IterableDataset):
    """Infinite iterable over Aigen (RGB video -> depth video) transfer samples."""

    def __init__(
        self,
        roots: list[str],
        split: str = "train",
        resolution: str = "480",
        num_video_frames: int = -1,
        min_clip_frames: int = 29,
        require_caption: bool = True,
        cfg_dropout_rate: float = 0.1,
        max_samples: int | None = None,
        seed: int = 0,
        tokenizer_config: Optional[Any] = None,
        max_caption_tokens: int = 2048,
    ):
        """
        Args:
            roots: Dataset roots (each containing ``<split>/clips.jsonl``).
            split: "train" or "val".
            resolution: VIDEO_RES_SIZE_INFO tier; clips resize-cover + center-crop to the
                nearest aspect bucket.
            num_video_frames: Frames per sample. -1 uses each clip's full length. Always
                truncated to 4N+1 (the tokenizer's temporal compression); clips shorter
                than the request are truncated, shorter than ``min_clip_frames`` skipped.
            min_clip_frames: Minimum usable clip length (pre-truncation).
            require_caption: Skip clips that have not been captioned yet.
            cfg_dropout_rate: Probability of an empty caption (CFG).
            max_samples: Deterministic cap after a seeded shuffle (smoke tests).
            tokenizer_config: Lazy config for the VLM processor (``${model.config.vlm_config.tokenizer}``).
        """
        if tokenizer_config is None:
            raise ValueError("AigenDepthVideoDataset requires tokenizer_config")
        _vlm_proc = lazy_instantiate(tokenizer_config)
        self.vlm_tokenizer, _ = add_special_tokens(_vlm_proc.tokenizer)

        self.resolution = resolution
        self.num_video_frames = num_video_frames
        self.min_clip_frames = min_clip_frames
        self.cfg_dropout_rate = cfg_dropout_rate
        self.max_caption_tokens = max_caption_tokens
        self.seed = seed

        self.clips: list[dict] = []
        for root in roots:
            split_dir = Path(root) / split
            clips_path = split_dir / "clips.jsonl"
            if not clips_path.exists():
                raise FileNotFoundError(f"AigenDepthVideoDataset: {clips_path} missing")
            n_before = len(self.clips)
            for line in clips_path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["n_frames"] < min_clip_frames:
                    continue
                if require_caption and not (row.get("caption") or row.get("caption_json")):
                    continue
                rgb = split_dir / "videos" / "rgb" / f"{row['clip_id']}.mp4"
                depth = split_dir / "videos" / "depth" / f"{row['clip_id']}.mp4"
                if not (rgb.exists() and depth.exists()):
                    continue
                row["_rgb"], row["_depth"] = str(rgb), str(depth)
                self.clips.append(row)
            log.info(f"AigenDepthVideoDataset: {len(self.clips) - n_before} clips from {split_dir}")

        if not self.clips:
            raise ValueError(f"AigenDepthVideoDataset: no usable clips under {roots} ({split=})")
        if max_samples is not None:
            random.Random(seed).shuffle(self.clips)
            self.clips = self.clips[:max_samples]
        log.info(f"AigenDepthVideoDataset: {len(self.clips)} clips total ({split=}, {resolution=})")

    def __len__(self) -> int:
        return len(self.clips)

    def _build_sample(self, row: dict, rng: random.Random) -> dict | None:
        n_avail = row["n_frames"]
        want = n_avail if self.num_video_frames <= 0 else min(self.num_video_frames, n_avail)
        t = (want - 1) // 4 * 4 + 1  # temporal compression wants 4N+1
        start = rng.randint(0, n_avail - t) if n_avail > t else 0

        target_h, target_w = _pick_bucket(row["width"], row["height"], self.resolution)
        resize_hw = _cover_resize_hw(row["width"], row["height"], target_h, target_w)
        y = (resize_hw[0] - target_h) // 2
        x = (resize_hw[1] - target_w) // 2
        crop = (y, x, target_h, target_w)

        rgb = _decode_clip(row["_rgb"], start, t, resize_hw, crop)
        depth = _decode_clip(row["_depth"], start, t, resize_hw, crop)
        if rgb is None or depth is None or rgb.shape != depth.shape:
            log.warning(f"AigenDepthVideoDataset: decode/pairing failure for {row['clip_id']}")
            return None

        caption = ""
        if rng.random() >= self.cfg_dropout_rate:
            if row.get("caption_json"):
                # Byte-identical to the SFT loader's structured-caption serialization.
                caption = json.dumps(row["caption_json"], ensure_ascii=False)
            elif row.get("caption"):
                caption = row["caption"]
        text_ids = tokenize_caption(caption, self.vlm_tokenizer, is_video=True)[: self.max_caption_tokens]

        image_size = torch.tensor([target_h, target_w, target_h, target_w], dtype=torch.float32)
        return dict(
            __key__=row["clip_id"],
            ai_caption=caption,
            text_token_ids=torch.tensor(text_ids),
            selected_caption_type="transfer_caption",
            fps=float(row["fps"]),
            conditioning_fps=float(row["fps"]),
            num_frames=t,
            # [rgb (conditioning), depth (generated)]: packing auto-conditions all vision
            # items except the last; shared temporal positions pin depth_t=k to rgb_t=k.
            video=[rgb, depth],
            dataset_name="video_transfer",
            padding_mask=torch.zeros((1, target_h, target_w), dtype=torch.float32),
            image_size=[image_size, image_size],
            sequence_plan=SequencePlan(
                has_text=True,
                has_vision=True,
                condition_frame_indexes_vision=[],
                share_vision_temporal_positions=True,
            ),
        )

    def __iter__(self):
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

        clips = list(self.clips)
        rng = random.Random(self.seed + data_rank * 12345 + 1)
        while True:
            rng.shuffle(clips)
            for row in clips[data_rank::total_ranks] if total_ranks > 1 else clips:
                try:
                    sample = self._build_sample(row, rng)
                except Exception as e:
                    log.warning(f"AigenDepthVideoDataset: failed sample {row['clip_id']}: {e}")
                    continue
                if sample is not None:
                    yield sample
