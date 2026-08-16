# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Aigen RGB-D dataset for the depth experiment (see ml-aigen-etl depth_experiment_plan.md).

Consumes the v1 package built by ml-aigen-etl ``scripts/cosmos/build_rgbd_dataset.py``
(clips + stills, four aligned streams each) and the RGB-only replay package from
``build_replay_dataset.py``.

**Design principle (plan §6): training "modes" are configurations of SEGMENT PRESENCE, not
code paths.** One dataset, one sample builder; a configuration sampler decides which
segments exist for each sample. Rebalancing the mixture is a table edit, never a code
change, and inference composes whichever conditional it needs from segments that were each
trained present-and-absent.

Segments a sample may carry:

  text                 the structured caption (dropped at cfg_dropout_rate)
  depth control        CLEAN, from the cleaned/degraded stream — the geometric anchor
  edge control         CLEAN, on-the-fly randomized Canny of the RGB
  RGB target           NOISY, always present except in RGB->Depth
  raw-depth target     NOISY, the sensor-realism residual

Everything is emitted in the framework's multi-item vision format: ``video=[...]`` with
clean conditioning items first and noised targets last, ``share_vision_temporal_positions``
so depth latents get the same (t,h,w) RoPE coordinates as their RGB partners.

Depth representation (plan §3): the package stores 8-bit SENSOR-LINEAR depth (holes=0); this
loader applies the metric-preserving normalization from the package's ``depth_norm.json``
(inverse depth -> [-1,1], holes -> reserved value), so the stored artifact stays
scheme-agnostic and Gate 0 can revise the mapping without re-packaging.

Degradation of the CONDITIONING depth is applied on the fly with randomized parameters
(plan §5.2 — fixed degradations teach the model to invert one operator). The target depth is
never degraded.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch

from cosmos_framework.data.vfm.local_datasets.helper import ffmpeg_decode_video
from cosmos_framework.data.vfm.sequence_packing import SequencePlan, add_special_tokens
from cosmos_framework.model.vfm.vlm.qwen3_vl.utils import tokenize_caption
from cosmos_framework.utils import log
from cosmos_framework.utils.lazy_config import instantiate as lazy_instantiate

# Shakedown mixture (plan §12). Weights are relative; they are normalized at construction.
SHAKEDOWN_MIXTURE = {
    "conditioned_generation": 0.55,
    "rgb_to_depth": 0.20,
    "replay": 0.175,
    "joint_t2rgbd": 0.075,
}

# Segment presence inside the consolidated conditioned-generation configuration (plan §6.1).
CONDITIONED_PRESENCE = {
    "text": 0.90,          # 10% CFG dropout
    "depth_control": 0.90,  # 10% dropout -> enables control-CFG at inference
    "edge_control": 0.22,
    "depth_target": 0.70,   # absent steps keep RGB-only inference in-distribution
}


def _native_target(width: int, height: int, max_side: int) -> tuple[int, int]:
    """Target (h, w) at NATIVE resolution, floored to multiples of 32.

    Cosmos handles mixed resolutions natively — ``get_vision_data_resolution`` maps a size
    to its tier by min-dim range, not by exact bucket — so there is no reason to force items
    into tier buckets and no reason to ever UPSCALE. Each camera trains at what it actually
    recorded: packaged 640x360 video -> 640x352, 640x480 nav -> 640x480 unchanged,
    1280x720 stills -> 1280x704 (alchemy's training size). %32 is required for training (16x
    VAE + 2x2 patch); the few dropped rows are a centered crop, which preserves aspect
    instead of squashing it. Downscaling happens only when an item exceeds ``max_side``."""
    if max_side and max(width, height) > max_side:
        s = max_side / max(width, height)
        width, height = int(round(width * s)), int(round(height * s))
    return max(height // 32 * 32, 32), max(width // 32 * 32, 32)


def _cover_resize(width: int, height: int, target_h: int, target_w: int) -> tuple[int, int]:
    s = max(target_w / width, target_h / height)
    return int(round(height * s)), int(round(width * s))


def _decode(path: str, start: int, n: int, resize_hw, crop, gray: bool = False) -> Optional[np.ndarray]:
    """Decode [start, start+n) frames -> (T,H,W[,3]) uint8, resized then center-cropped.

    Depth/validity use NEAREST on resize: averaging across a silhouette invents depths that
    exist nowhere in the scene."""
    y, x, h, w = crop
    frames = []
    for i, f in enumerate(ffmpeg_decode_video(path, scale_hw=None if gray else resize_hw, num_threads=2)):
        if i < start:
            continue
        if i >= start + n:
            break
        if gray:
            f = cv2.resize(f[..., 0], (resize_hw[1], resize_hw[0]), interpolation=cv2.INTER_NEAREST)
            frames.append(f[y:y + h, x:x + w])
        else:
            frames.append(f[y:y + h, x:x + w])
    if len(frames) < n:
        return None
    return np.stack(frames)


class AigenRGBDDataset(torch.utils.data.IterableDataset):
    """Configuration-sampled RGB-D samples (clips, stills, and RGB-only replay)."""

    def __init__(
        self,
        roots: list[str],
        replay_roots: Optional[list[str]] = None,
        split: str = "train",
        video_max_side: int = 0,
        still_max_side: int = 0,
        num_video_frames: int = 45,
        mixture: Optional[dict] = None,
        presence: Optional[dict] = None,
        cfg_dropout_rate: float = 0.10,
        degrade: bool = True,
        # Depth TARGETS must not teach the model to emit the hole sentinel. Nav cameras see
        # sky above the horizon (beyond the 2.54 m envelope -> invalid), so nav depth is
        # only ~50-65% valid while crop/eval are 95-98%. Rather than drop nav from depth
        # generation entirely (46% of the corpus, and the ground geometry that matters most
        # for navigation), keep the bottom `nav_depth_keep` of the frame for nav samples
        # that carry a depth target — the invalid region is spatially coherent at the top.
        # Any sample still below `min_depth_target_validity` after trimming loses its depth
        # target (it can still serve as RGB / depth-conditioning data).
        nav_depth_keep: float = 0.6,
        min_depth_target_validity: float = 0.8,
        max_samples: Optional[int] = None,
        seed: int = 0,
        tokenizer_config: Optional[Any] = None,
        max_caption_tokens: int = 2048,
    ):
        if tokenizer_config is None:
            raise ValueError("AigenRGBDDataset requires tokenizer_config")
        self.vlm_tokenizer, _ = add_special_tokens(lazy_instantiate(tokenizer_config).tokenizer)

        self.split = split
        # 0 = never downscale; items train at native %32 size (Cosmos supports mixed
        # resolutions, so there is no bucket to force and never a reason to upsample).
        self.video_max_side = video_max_side
        self.still_max_side = still_max_side
        self.num_video_frames = num_video_frames
        self.cfg_dropout_rate = cfg_dropout_rate
        self.degrade = degrade
        self.nav_depth_keep = nav_depth_keep
        self.min_depth_target_validity = min_depth_target_validity
        self.max_caption_tokens = max_caption_tokens
        self.seed = seed

        mixture = dict(mixture or SHAKEDOWN_MIXTURE)
        total = sum(mixture.values())
        self.configs = list(mixture)
        self.config_weights = [mixture[c] / total for c in self.configs]
        self.presence = dict(presence or CONDITIONED_PRESENCE)

        self.items: list[dict] = []
        for root in roots:
            self.items += self._load_index(Path(root), split, replay=False)
        for root in replay_roots or []:
            self.items += self._load_index(Path(root), split, replay=True)
        if not self.items:
            raise ValueError(f"AigenRGBDDataset: no items under {roots} + {replay_roots} ({split=})")

        self.depth_norm = json.load(open(Path(roots[0]) / "depth_norm.json"))
        self.rgbd_items = [i for i in self.items if not i["replay"]]
        self.replay_items = [i for i in self.items if i["replay"]]
        if max_samples is not None:
            rng = random.Random(seed)
            rng.shuffle(self.rgbd_items)
            rng.shuffle(self.replay_items)
            self.rgbd_items = self.rgbd_items[:max_samples]
            self.replay_items = self.replay_items[: max(1, max_samples // 8)]
        log.info(
            f"AigenRGBDDataset[{split}]: {len(self.rgbd_items)} RGB-D items "
            f"({sum(1 for i in self.rgbd_items if i['is_still'])} stills), "
            f"{len(self.replay_items)} replay items, mixture={dict(zip(self.configs, self.config_weights))}"
        )

    # -- index ----------------------------------------------------------------

    def _load_index(self, root: Path, split: str, replay: bool) -> list[dict]:
        out: list[dict] = []
        sd = root / split
        for kind, idk in (("clips", "clip_id"), ("stills", "still_id")):
            path = sd / f"{kind}.jsonl"
            if not path.exists():
                continue
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if not (row.get("caption") or row.get("caption_json")):
                    continue
                is_still = kind == "stills"
                stem = row[idk]
                if is_still:
                    media = {s: sd / "stills" / s / f"{stem}.{'jpg' if s == 'rgb' else 'png'}"
                             for s in ("rgb", "depth_raw", "depth_clean", "validity")}
                else:
                    media = {"rgb": sd / "videos" / "rgb" / f"{stem}.mp4"}
                    if not replay:
                        media.update({s: sd / "videos" / s / f"{stem}.mkv"
                                      for s in ("depth_raw", "depth_clean", "validity")})
                if not all(p.exists() for p in media.values()):
                    continue
                out.append({"row": row, "media": {k: str(v) for k, v in media.items()},
                            "is_still": is_still, "replay": replay})
        return out

    def __len__(self) -> int:
        return len(self.rgbd_items) + len(self.replay_items)

    # -- depth handling -------------------------------------------------------

    def _normalize_depth(self, raw: np.ndarray, depth_range_m: float) -> tuple[np.ndarray, np.ndarray]:
        """8-bit sensor-linear -> [-1,1] via the package's versioned scheme + validity."""
        C = self.depth_norm
        valid = raw > 3
        d = np.clip(raw.astype(np.float32) * (depth_range_m / 255.0), C["d_min_m"], C["d_max_m"])
        lo, hi = 1.0 / C["d_max_m"], 1.0 / C["d_min_m"]
        n = (2.0 * (1.0 / d - lo) / (hi - lo) - 1.0).astype(np.float32)
        n[~valid] = C["hole_norm_value"]
        return n, valid

    def _degrade(self, depth_u8: np.ndarray, rng: random.Random) -> np.ndarray:
        """Randomized degradation of the CONDITIONING depth toward sim-depth statistics.

        Measured against alchemy sim depth (OctoNet Shards): sim is simultaneously
        SMOOTHER on surfaces and SHARPER at silhouettes than our sensor. So a median filter
        (edge-preserving speckle removal) is the right primitive, not a Gaussian blur;
        optional quantization mimics mesh-flat surfaces. Parameters are resampled per
        sample so the model cannot learn to invert one fixed operator."""
        out = depth_u8
        k = rng.choice([3, 3, 5, 7])
        out = np.stack([cv2.medianBlur(f, k) for f in out]) if out.ndim == 3 else cv2.medianBlur(out, k)
        if rng.random() < 0.35:  # light quantization
            step = rng.choice([2, 4, 8])
            out = (out // step * step).astype(np.uint8)
        if rng.random() < 0.25:  # mild edge crisping: unsharp on the depth gradient
            blur = (np.stack([cv2.GaussianBlur(f, (5, 5), 0) for f in out]) if out.ndim == 3
                    else cv2.GaussianBlur(out, (5, 5), 0))
            out = np.clip(1.5 * out.astype(np.float32) - 0.5 * blur.astype(np.float32), 0, 255).astype(np.uint8)
        return out

    @staticmethod
    def _to_item(x: np.ndarray, is_still: bool) -> torch.Tensor:
        """(T,H,W) or (T,H,W,3) uint8/float -> float32 (C,T,H,W) in [-1,1].

        Multi-item VIDEO samples must be pre-normalized float32: the framework only skips
        its own re-stacking path when it sees float (see cosmos3-multiitem-video-float32)."""
        if x.ndim == 3:  # depth/validity/edge: replicate to 3 channels (Marigold-style)
            x = np.repeat(x[..., None], 3, axis=-1)
        t = torch.from_numpy(np.ascontiguousarray(np.transpose(x, (3, 0, 1, 2))))
        if t.dtype == torch.uint8:
            t = t.float() / 127.5 - 1.0
        return t.float()

    # -- sample construction --------------------------------------------------

    def _build(self, item: dict, config: str, rng: random.Random) -> Optional[dict]:
        row, media, is_still = item["row"], item["media"], item["is_still"]
        target_h, target_w = _native_target(
            row["width"], row["height"], self.still_max_side if is_still else self.video_max_side)
        # Resize only when the item exceeds the cap; otherwise this is a pure centered crop
        # to %32 (no interpolation of the source pixels at all).
        rh, rw = _cover_resize(row["width"], row["height"], target_h, target_w)
        crop = ((rh - target_h) // 2, (rw - target_w) // 2, target_h, target_w)

        # Will this sample carry a noised DEPTH TARGET? Decided before decoding so a nav
        # sample can be sky-trimmed once, rather than decoded twice.
        wants_depth_target = (not item["replay"]) and (
            config in ("rgb_to_depth", "joint_t2rgbd")
            or (config == "conditioned_generation" and rng.random() < self.presence["depth_target"])
        )
        if wants_depth_target and row.get("camera_type") == "nav" and 0 < self.nav_depth_keep < 1:
            keep_h = max(int(target_h * self.nav_depth_keep) // 32 * 32, 32)
            crop = (crop[0] + (target_h - keep_h), crop[1], keep_h, target_w)  # bottom-aligned
            target_h = keep_h

        if is_still:
            n_frames, start = 1, 0
        else:
            avail = row["n_frames"]
            want = min(self.num_video_frames, avail)
            n_frames = (want - 1) // 4 * 4 + 1
            start = rng.randint(0, avail - n_frames) if avail > n_frames else 0

        def load(stream: str, gray: bool) -> Optional[np.ndarray]:
            p = media.get(stream)
            if p is None:
                return None
            if is_still:
                img = cv2.imread(p, cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
                if img is None:
                    return None
                img = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_NEAREST if gray else cv2.INTER_AREA)
                y, x, h, w = crop
                return img[y:y + h, x:x + w][None]
            return _decode(p, start, n_frames, (rh, rw), crop, gray=gray)

        rgb = load("rgb", gray=False)
        if rgb is None:
            return None

        controls: list[torch.Tensor] = []
        targets: list[torch.Tensor] = []
        segments: list[str] = []

        if config == "replay" or item["replay"]:
            targets.append(self._to_item(rgb, is_still))
            segments.append("rgb_target")
        elif config == "rgb_to_depth":
            controls.append(self._to_item(rgb, is_still))
            raw = load("depth_raw", gray=True)
            if raw is None:
                return None
            n, valid = self._normalize_depth(raw, row["depth_range_m"])
            if valid.mean() < self.min_depth_target_validity:
                return None  # sentinel-heavy target; caller resamples
            targets.append(self._to_item(n, is_still))
            segments += ["rgb_control", "depth_target"]
        elif config == "joint_t2rgbd":
            raw = load("depth_raw", gray=True)
            if raw is None:
                return None
            n, valid = self._normalize_depth(raw, row["depth_range_m"])
            if valid.mean() < self.min_depth_target_validity:
                return None  # sentinel-heavy target; caller resamples
            targets += [self._to_item(rgb, is_still), self._to_item(n, is_still)]
            segments += ["rgb_target", "depth_target"]
        else:  # conditioned_generation (plan §6.1)
            if rng.random() < self.presence["depth_control"]:
                clean = load("depth_clean", gray=True)
                if clean is not None:
                    if self.degrade:
                        clean = self._degrade(clean, rng)
                    n, _ = self._normalize_depth(clean, row["depth_range_m"])
                    controls.append(self._to_item(n, is_still))
                    segments.append("depth_control")
            if rng.random() < self.presence["edge_control"]:
                lo = rng.randint(40, 90)
                edges = np.stack([cv2.Canny(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), lo, lo * 2) for f in rgb])
                controls.append(self._to_item(edges, is_still))
                segments.append("edge_control")
            targets.append(self._to_item(rgb, is_still))
            segments.append("rgb_target")
            if wants_depth_target:
                raw = load("depth_raw", gray=True)
                if raw is not None:
                    n, valid = self._normalize_depth(raw, row["depth_range_m"])
                    if valid.mean() >= self.min_depth_target_validity:
                        targets.append(self._to_item(n, is_still))
                        segments.append("depth_target")

        caption = ""
        if rng.random() >= self.cfg_dropout_rate:
            cj = row.get("caption_json")
            caption = json.dumps(cj, ensure_ascii=False) if cj else (row.get("caption") or "")
        text_ids = tokenize_caption(caption, self.vlm_tokenizer, is_video=not is_still)[: self.max_caption_tokens]

        items = controls + targets
        image_size = torch.tensor([target_h, target_w, target_h, target_w], dtype=torch.float32)
        sample = dict(
            __key__=f"{row.get('clip_id') or row.get('still_id')}::{config}",
            ai_caption=caption,
            text_token_ids=torch.tensor(text_ids),
            selected_caption_type="transfer_caption",
            fps=float(row.get("fps") or 30.0),
            conditioning_fps=float(row.get("fps") or 30.0),
            num_frames=n_frames,
            padding_mask=torch.zeros((1, target_h, target_w), dtype=torch.float32),
            image_size=[image_size] * len(items),
            # Which segments exist, and how many leading items are clean conditioning —
            # the model/loss side needs this to build per-item sigmas and slice losses by
            # configuration (plan §6: "all losses and evals logged sliced by configuration").
            aigen_config=config,
            aigen_segments=segments,
            aigen_num_control_items=len(controls),
            sequence_plan=SequencePlan(
                has_text=True,
                has_vision=True,
                condition_frame_indexes_vision=[],
                share_vision_temporal_positions=True,
                # Item roles in emission order (controls then targets) — the model reads
                # these to tag depth items and to give RGB/depth targets independent sigma.
                vision_item_roles=list(segments),
                config_name=config,
            ),
        )
        # Stills are emitted as SINGLE-FRAME VIDEO items, not as `images`. A packed batch
        # mixes stills and clips, and the model asserts that only one of the image/video
        # keys is present in a data batch -- so a mixed batch is fatal. Cosmos represents
        # images as (1,C,1,H,W) internally anyway (`_augment_image_dim_inplace`), and the
        # VAE explicitly accepts T==1, so a 1-frame video is the same computation with a
        # uniform key. Cost: stills take the video sigma distribution rather than the image
        # one; acceptable, and it keeps one homogeneous stream.
        sample["video"] = items
        sample["dataset_name"] = "video_transfer" if len(items) > 1 else "video_data"
        return sample

    def __iter__(self):
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            dp_rank, dp_world = torch.distributed.get_rank(), torch.distributed.get_world_size()
        else:
            dp_rank, dp_world = 0, 1
        wi = torch.utils.data.get_worker_info()
        rank = dp_rank * (wi.num_workers if wi else 1) + (wi.id if wi else 0)
        total = dp_world * (wi.num_workers if wi else 1)

        rng = random.Random(self.seed + rank * 12345 + 1)
        rgbd = self.rgbd_items[rank::total] if total > 1 else list(self.rgbd_items)
        replay = self.replay_items[rank::total] if total > 1 else list(self.replay_items)
        if not rgbd:
            rgbd = list(self.rgbd_items)
        while True:
            config = rng.choices(self.configs, weights=self.config_weights, k=1)[0]
            pool = replay if (config == "replay" and replay) else rgbd
            item = pool[rng.randrange(len(pool))]
            if item["replay"] and config != "replay":
                config = "replay"
            try:
                sample = self._build(item, config, rng)
            except Exception as e:
                log.warning(f"AigenRGBDDataset: failed {item['media']['rgb']}: {e}")
                continue
            if sample is not None:
                yield sample
