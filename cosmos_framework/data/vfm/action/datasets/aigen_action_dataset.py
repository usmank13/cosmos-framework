# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Aigen robot action dataset (navigation driving + 2-DoF weeding arms).

Consumes the clip datasets built by ml-aigen-etl ``scripts/cosmos/build_action_dataset.py``:

    <root>/<embodiment>/<split>/videos/<clip_id>.mp4      — RGB clip, correct timebase
    <root>/<embodiment>/<split>/actions/<clip_id>.parquet — per-frame action table (row N
                                                            <-> decoded frame N)
    <root>/<embodiment>/<split>/clips.jsonl               — clip metadata + captions
    <root>/aigen_<embodiment>_normalization.json          — train-split quantile stats

Action vectors (per frame k = motion/state from frame k to k+1):

* ``aigen_nav`` (9-D, the AV ego-pose-delta convention): ``[dx_body, dy_body, dz=0,
  rot6d(dyaw)]``.  Translation dims are quantile-normalized ([q01,q99] -> [-1,1], the
  ee_pose precedent); the rot6d block is cos/sin-bounded and stays raw.
* ``aigen_arm`` (13-D): the nav block + per in-view arm ``[pitch, yaw]`` measured joint
  angles (radians, motor convention).  Joint angles stay raw — the ``joint_pos``
  precedent — and absent arm slots are zero (``raw_action_dim`` masking is per-domain,
  so the slot count is fixed at 2).

Each ``__getitem__`` returns the raw action sample contract (video uint8 (C,T,H,W) of
``chunk_length+1`` frames, action (chunk_length, dim), ai_caption, conditioning_fps, mode,
domain_id, viewpoint, idle_frames) — wrap with ``ActionSFTDataset`` +
``ActionTransformPipeline`` exactly like the DROID recipe.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from cosmos_framework.data.vfm.action.domain_utils import get_domain_id
from cosmos_framework.data.vfm.local_datasets.helper import ffmpeg_decode_video
from cosmos_framework.utils import log

_NAV_DIM = 9
_ARM_SLOTS = 2
_ARM_DIM = _NAV_DIM + 2 * _ARM_SLOTS
_IDLE_SPEED_MS = 0.05
_IDLE_ARM_DELTA_RAD = 0.005


def _rot6d_from_yaw(dyaw: np.ndarray) -> np.ndarray:
    """Column-based 6D rotation (pose_utils convention) for a planar yaw delta:
    columns 0 and 1 of Rz(dyaw) -> [cos, sin, 0, -sin, cos, 0]."""
    c, s = np.cos(dyaw), np.sin(dyaw)
    zeros = np.zeros_like(dyaw)
    return np.stack([c, s, zeros, -s, c, zeros], axis=1)


class AigenActionDataset(Dataset):
    """Map-style dataset over fixed-stride windows of the Aigen action clips."""

    def __init__(
        self,
        root: str,
        embodiment: str,
        split: str = "train",
        chunk_length: int = 16,
        stride: int | None = None,
        mode: str = "forward_dynamics",
        normalization_path: str | None = None,
        require_caption: bool = True,
    ):
        if embodiment not in ("aigen_nav", "aigen_arm"):
            raise ValueError(f"embodiment must be aigen_nav|aigen_arm, got {embodiment!r}")
        self._embodiment = embodiment
        self._kind = embodiment.removeprefix("aigen_")
        self._chunk_length = chunk_length
        self._mode = mode
        self._domain_id = get_domain_id(embodiment)
        self._split_dir = Path(root) / self._kind / split

        norm_path = Path(normalization_path) if normalization_path else Path(root) / f"aigen_{self._kind}_normalization.json"
        with norm_path.open() as f:
            stats = json.load(f)
        cols = stats["columns"]
        self._q01 = dict(zip(cols, stats["global"]["q01"]))
        self._q99 = dict(zip(cols, stats["global"]["q99"]))

        clips_path = self._split_dir / "clips.jsonl"
        if not clips_path.exists():
            raise FileNotFoundError(f"AigenActionDataset: {clips_path} missing")
        window = chunk_length + 1  # T observation frames for chunk_length actions
        stride = stride or chunk_length
        self._clips: list[dict] = []
        self._index: list[tuple[int, int]] = []  # (clip_idx, start_frame)
        for line in clips_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if require_caption and not row.get("caption"):
                continue
            if row["n_frames"] < window:
                continue
            ci = len(self._clips)
            self._clips.append(row)
            for start in range(0, row["n_frames"] - window + 1, stride):
                self._index.append((ci, start))
        if not self._index:
            raise ValueError(f"AigenActionDataset: no usable windows under {self._split_dir}")
        log.info(
            f"AigenActionDataset[{embodiment}]: {len(self._clips)} clips, {len(self._index)} windows "
            f"(chunk_length={chunk_length}, {split=})"
        )

    def __len__(self) -> int:
        return len(self._index)

    def _norm(self, col: str, v: np.ndarray) -> np.ndarray:
        q01, q99 = self._q01[col], self._q99[col]
        return np.clip(2.0 * (v - q01) / max(q99 - q01, 1e-8) - 1.0, -1.0, 1.0)

    def _action_matrix(self, table: dict[str, np.ndarray], row: dict, start: int) -> tuple[np.ndarray, int]:
        """(chunk_length, dim) action matrix + idle-frame count for the window."""
        sl = slice(start, start + self._chunk_length)
        dx = np.nan_to_num(table["ego_dx_body"][sl])
        dy = np.nan_to_num(table["ego_dy_body"][sl])
        dyaw = np.nan_to_num(table["ego_dyaw"][sl])
        nav = np.concatenate(
            [
                np.stack([self._norm("ego_dx_body", dx), self._norm("ego_dy_body", dy), np.zeros_like(dx)], axis=1),
                _rot6d_from_yaw(dyaw),
            ],
            axis=1,
        )
        speed = np.abs(np.nan_to_num(table["odom_v"][sl]))
        idle = speed <= _IDLE_SPEED_MS

        if self._kind == "nav":
            return nav.astype(np.float32), int(idle.sum())

        arm_cols = []
        for p in (row.get("arms_in_view") or [])[:_ARM_SLOTS]:
            pitch = np.nan_to_num(table[f"{p}_angle_pitch"][sl])
            yaw = np.nan_to_num(table[f"{p}_angle_yaw"][sl])
            arm_cols.append(np.stack([pitch, yaw], axis=1))
            moving = (np.abs(np.diff(pitch, append=pitch[-1])) + np.abs(np.diff(yaw, append=yaw[-1]))) > _IDLE_ARM_DELTA_RAD
            idle = idle & ~moving
        while len(arm_cols) < _ARM_SLOTS:
            arm_cols.append(np.zeros((self._chunk_length, 2)))
        return np.concatenate([nav, *arm_cols], axis=1).astype(np.float32), int(idle.sum())

    def __getitem__(self, idx: int) -> dict:
        ci, start = self._index[idx]
        row = self._clips[ci]
        window = self._chunk_length + 1

        frames = []
        for i, frame in enumerate(ffmpeg_decode_video(str(self._split_dir / "videos" / f"{row['clip_id']}.mp4"))):
            if i < start:
                continue
            if i >= start + window:
                break
            frames.append(frame)
        if len(frames) < window:
            raise IndexError(f"decode short for {row['clip_id']} (window at {start})")
        video = torch.from_numpy(np.transpose(np.stack(frames), (3, 0, 1, 2))).to(torch.uint8)  # CTHW

        import pyarrow.parquet as pq

        t = pq.read_table(self._split_dir / "actions" / f"{row['clip_id']}.parquet")
        table = {name: t[name].to_numpy(zero_copy_only=False) for name in t.column_names}
        action, idle_frames = self._action_matrix(table, row, start)

        return {
            "ai_caption": row["caption"],
            "video": video,
            "action": torch.from_numpy(action),
            "conditioning_fps": torch.tensor(int(round(row["fps"])), dtype=torch.long),
            "mode": self._mode,
            "domain_id": torch.tensor(self._domain_id, dtype=torch.long),
            "viewpoint": "ego_view",
            "idle_frames": torch.tensor(idle_frames, dtype=torch.long),
        }


def get_aigen_action_sft_dataset(
    *,
    root: str,
    embodiment: str,
    split: str = "train",
    chunk_length: int = 16,
    stride: int | None = None,
    mode: str = "forward_dynamics",
    normalization_path: str | None = None,
    resolution: str | int = "480",
    max_action_dim: int = 64,
    tokenizer_config: dict | None = None,
    cfg_dropout_rate: float = 0.1,
    append_idle_frames: bool = True,
):
    """Compose ``AigenActionDataset`` with ``ActionTransformPipeline`` (DROID pattern)."""
    from cosmos_framework.data.vfm.action.datasets.action_sft_dataset import ActionSFTDataset
    from cosmos_framework.data.vfm.action.transforms import ActionTransformPipeline

    dataset = AigenActionDataset(
        root=root,
        embodiment=embodiment,
        split=split,
        chunk_length=chunk_length,
        stride=stride,
        mode=mode,
        normalization_path=normalization_path,
    )
    transform = ActionTransformPipeline(
        tokenizer_config=tokenizer_config,
        cfg_dropout_rate=cfg_dropout_rate,
        max_action_dim=max_action_dim,
        append_viewpoint_info=True,
        append_duration_fps_timestamps=True,
        append_resolution_info=True,
        append_idle_frames=append_idle_frames,
    )
    return ActionSFTDataset(dataset, transform, resolution)
