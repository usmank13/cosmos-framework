# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Aigen depth-GENERATION LoRA recipes on Cosmos3-Nano.

Depth becomes a *generated* vision item instead of a control input — the exact transfer
mechanism with the item order flipped: ``[rgb (clean conditioning), depth (noised target)]``
with shared temporal mRoPE positions. No model surgery; LoRA on the generator attention
projections, warm-started from the released Cosmos3-Nano DCP.

* ``aigen_depth_image_lora_nano`` — image pairs from the alchemy canonical layout
  (``AigenTransferDataset(target="depth")``); fastest validation of the direction flip.
* ``aigen_depth_video_lora_nano`` — paired RGB+depth video clips from the ml-aigen-etl
  ``build_depth_video_dataset.py`` output (``AigenDepthVideoDataset``); 480-tier resize,
  clip-native fps, structured captions.

Launch::

    torchrun --nproc_per_node=1 -m cosmos_framework.scripts.train \
        --config=cosmos_framework/configs/base/config.py -- \
        experiment=aigen_depth_video_lora_nano

Smoke run: append ``dataloader_train.dataloader.datasets.depth.dataset.max_samples=20
trainer.max_iter=60``.
"""

import copy

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.experiment.sft.aigen_transfer_lora import _make_aigen_experiment
from cosmos_framework.data.vfm.joint_dataloader import (
    PackingDataLoader,
    RankPartitionedDataLoader,
)
from cosmos_framework.data.vfm.local_datasets.aigen_depth_video_dataset import AigenDepthVideoDataset
from cosmos_framework.utils.lazy_config import LazyCall as L

cs = ConfigStore.instance()

_DEPTH_IMAGE_ROOTS = ["/data/train/soybean_intrarow"]
_DEPTH_VIDEO_ROOTS = ["/data/cosmos3_datasets/depth_video/v0"]

# ---------------------------------------------------------------------------
# Image variant: reuse the transfer experiment wholesale, flip the dataset direction.
# ---------------------------------------------------------------------------

aigen_depth_image_lora_nano = _make_aigen_experiment(
    name="aigen_depth_image_lora_nano",
    lora_target_modules="q_proj_moe_gen,k_proj_moe_gen,v_proj_moe_gen,o_proj_moe_gen",
    control_mix=(1.0, 0.0, 0.0, 0.0),  # ignored under target="depth"
    lr=1.0e-4,
)
aigen_depth_image_lora_nano["dataloader_train"]["dataloader"]["datasets"]["transfer"]["dataset"]["roots"] = (
    _DEPTH_IMAGE_ROOTS
)
aigen_depth_image_lora_nano["dataloader_train"]["dataloader"]["datasets"]["transfer"]["dataset"]["target"] = "depth"

# ---------------------------------------------------------------------------
# Video variant: new dataset node + a bigger packing budget (two video items).
# ---------------------------------------------------------------------------

aigen_depth_video_lora_nano = _make_aigen_experiment(
    name="aigen_depth_video_lora_nano",
    lora_target_modules="q_proj_moe_gen,k_proj_moe_gen,v_proj_moe_gen,o_proj_moe_gen",
    control_mix=(1.0, 0.0, 0.0, 0.0),  # unused; dataloader replaced below
    lr=1.0e-4,
)
aigen_depth_video_lora_nano["dataloader_train"] = L(PackingDataLoader)(
    audio_sample_rate=48000,
    dataset_name="default",
    max_samples_per_batch=None,
    # A 480-tier 16:9 video item (832x480) is 390 tokens per latent frame; at 49 frames
    # (latent_t=13) that is ~5.1k tokens per item, ~10.2k for [rgb, depth] + caption.
    # 12288 packs one sample per step on the GB10; raise on H100s.
    max_sequence_length=12288,
    patch_spatial=2,
    sound_latent_fps=0,
    tokenizer_spatial_compression_factor=16,
    tokenizer_temporal_compression_factor=4,
    dataloader=L(RankPartitionedDataLoader)(
        batch_size=1,
        in_order=True,
        num_workers=2,
        persistent_workers=True,
        pin_memory=True,
        prefetch_factor=2,
        sampler=None,
        datasets=dict(
            depth=dict(
                ratio=1,
                dataset=L(AigenDepthVideoDataset)(
                    roots=_DEPTH_VIDEO_ROOTS,
                    split="train",
                    resolution="480",
                    num_video_frames=49,
                    min_clip_frames=29,
                    require_caption=True,
                    cfg_dropout_rate=0.1,
                    max_samples=None,
                    seed=0,
                    tokenizer_config="${model.config.vlm_config.tokenizer}",
                    max_caption_tokens=2048,
                ),
            ),
        ),
    ),
)

for _item, _name in [
    (aigen_depth_image_lora_nano, "aigen_depth_image_lora_nano"),
    (aigen_depth_video_lora_nano, "aigen_depth_video_lora_nano"),
]:
    cs.store(group="experiment", package="_global_", name=_name, node=_item)
