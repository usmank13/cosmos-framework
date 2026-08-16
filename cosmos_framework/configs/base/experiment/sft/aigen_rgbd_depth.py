# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Aigen RGB-D depth experiment — Phase 0 shakedown SKU (ml-aigen-etl depth_experiment_plan.md).

Joint RGB-D generative post-training of Cosmos3-Nano on real sensor RGB-D, with depth as a
generated modality rather than a control input. One dataset + one configuration sampler
implements the whole §12 shakedown mixture (conditioned generation 55% / RGB->Depth 20% /
RGB-only replay 17.5% / joint T2(RGB-D) 7.5%).

Trainable surface (plan §2):
  * generator tower  — LoRA r=64 on attention INCLUDING W_Q (q_proj carries the new
    Q_DM . K_AR(depth) routing) plus the generator MLP
  * depth modality embedding — new, zero-init, FULL training (one hidden_size vector)
  * reasoner tower, ViT, Wan VAE — all frozen

Noise (plan §7): probability-gated RGB/depth coupling. ``depth_coupling_prob=0.5`` keeps
joint generation (both modalities integrating from sigma=1 in lockstep) in distribution
while giving the soft-conditioning operating points their own decoupled sigma_D draws from
the refinement band.

Launch (local smoke, 1 GPU — LoRA-only so the GB10 is safe, unlike the action FD SKUs)::

    torchrun --nproc_per_node=1 -m cosmos_framework.scripts.train \
        --sft-toml=examples/toml/sft_config/aigen_rgbd_depth_nano.toml -- \
        dataloader_train.dataloader.datasets.rgbd.dataset.max_samples=40 trainer.max_iter=60

8xH100: set ``model.config.parallelism.data_parallel_shard_degree=8`` and raise
``trainer.max_iter`` / ``scheduler.cycle_lengths`` from the measured throughput.
"""

import copy

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.experiment.sft.models.nano_model_config import NANO_MODEL_CONFIG
from cosmos_framework.configs.base.experiment.sft.vision_sft_nano import vision_sft_nano
from cosmos_framework.data.vfm.joint_dataloader import (
    PackingDataLoader,
    RankPartitionedDataLoader,
)
from cosmos_framework.data.vfm.local_datasets.aigen_rgbd_dataset import (
    CONDITIONED_PRESENCE,
    SHAKEDOWN_MIXTURE,
    AigenRGBDDataset,
)
from cosmos_framework.utils.lazy_config import LazyCall as L

cs = ConfigStore.instance()

_RGBD_ROOTS = ["/data/cosmos3_datasets/depth_rgbd/v1"]
_REPLAY_ROOTS = ["/data/cosmos3_datasets/replay/v1"]
_BASE_CHECKPOINT = "/home/aigen/roy/checkpoints/Cosmos3-Nano-dcp"

_MODEL = copy.deepcopy(NANO_MODEL_CONFIG)
_MODEL.update(
    lora_enabled=True,
    lora_rank=64,
    lora_alpha=128,
    # W_Q is REQUIRED here (plan §2): it carries the new query routing onto depth tokens.
    # MLP included for appearance adaptation of the new modality.
    lora_target_modules=(
        "q_proj_moe_gen,k_proj_moe_gen,v_proj_moe_gen,o_proj_moe_gen,"
        "mlp_moe_gen.gate_proj,mlp_moe_gen.up_proj,mlp_moe_gen.down_proj"
    ),
    # Instantiate the depth modality tag (zero-init; see cosmos3_vfm_network).
    depth_modality_embed=True,
)
_MODEL["parallelism"] = dict(_MODEL["parallelism"], data_parallel_shard_degree=1)
# Base is frozen apart from LoRA + one vector; an EMA copy of 16B buys nothing.
_MODEL["ema"] = dict(enabled=False, iteration_shift=0, rate=0.1)
_MODEL["rectified_flow_training_config"] = dict(
    _MODEL["rectified_flow_training_config"],
    # Probability that a depth target shares its RGB partner's sigma. 1.0 == legacy
    # (fully coupled); 0.5 trains both the coupled diagonal and the decoupled interior.
    depth_coupling_prob=0.5,
    # Decoupled sigma_D band — the plan's refinement region.
    depth_sigma_range=(0.2, 0.6),
)

aigen_rgbd_depth_nano = copy.deepcopy(vision_sft_nano)
def _rewrite_default(d):
    if isinstance(d, dict) and "override /checkpoint" in d:
        return {"override /checkpoint": "local"}
    if isinstance(d, dict) and "override /callbacks" in d:
        # Drop the 'generation' callback group (EveryNDrawSample): at every_n=5000 it
        # renders a sample and dumps it through easy_io's MSC backend, which is not
        # configured on the Brev box -- it killed an otherwise-healthy run at exactly
        # iter 5000. The action recipes ship without it for the same reason; sample
        # generations are rendered offline from checkpoints instead.
        return {"override /callbacks": ["basic", "optimization", "job_monitor"]}
    return d


aigen_rgbd_depth_nano["defaults"] = [_rewrite_default(d) for d in aigen_rgbd_depth_nano["defaults"]]
aigen_rgbd_depth_nano["job"] = dict(
    project="cosmos3", group="aigen_rgbd", name="aigen_rgbd_depth_nano", wandb_mode="online"
)
aigen_rgbd_depth_nano["model"] = dict(config=_MODEL)
# LoRA + the new depth tag. Without the second entry the embedding would stay at its
# zero init forever and the modality tag would never exist.
aigen_rgbd_depth_nano["optimizer"]["keys_to_select"] = ["lora_", "depth_modality_embed"]
aigen_rgbd_depth_nano["optimizer"]["lr"] = 1.0e-4
aigen_rgbd_depth_nano["scheduler"]["cycle_lengths"] = [4000]
aigen_rgbd_depth_nano["scheduler"]["warm_up_steps"] = [200]
aigen_rgbd_depth_nano["trainer"]["max_iter"] = 4000
aigen_rgbd_depth_nano["trainer"]["grad_accum_iter"] = 1
aigen_rgbd_depth_nano["trainer"]["logging_iter"] = 10
aigen_rgbd_depth_nano["checkpoint"]["load_path"] = _BASE_CHECKPOINT
aigen_rgbd_depth_nano["checkpoint"]["load_training_state"] = False
aigen_rgbd_depth_nano["checkpoint"]["strict_resume"] = False
aigen_rgbd_depth_nano["checkpoint"]["keys_to_skip_loading"] = ["net_ema."]
aigen_rgbd_depth_nano["checkpoint"]["save_iter"] = 500
aigen_rgbd_depth_nano["dataloader_train"] = L(PackingDataLoader)(
    audio_sample_rate=48000,
    dataset_name="aigen_rgbd",
    max_samples_per_batch=None,
    # Plan §8: token-packed sequences <= ~25K (E.1's ablation setting). A 3 s 640x352 clip
    # is ~2.6K tokens per item, so a 3-item conditioned-generation sample is ~8K and a
    # 1280x704 still triple is ~2.6K — 24576 packs 2-3 samples per step.
    max_sequence_length=24576,
    patch_spatial=2,
    sound_latent_fps=0,
    tokenizer_spatial_compression_factor=16,
    tokenizer_temporal_compression_factor=4,
    dataloader=L(RankPartitionedDataLoader)(
        batch_size=1,
        in_order=True,
        num_workers=4,
        persistent_workers=True,
        pin_memory=True,
        prefetch_factor=2,
        sampler=None,
        datasets=dict(
            rgbd=dict(
                ratio=1,
                dataset=L(AigenRGBDDataset)(
                    roots=_RGBD_ROOTS,
                    replay_roots=_REPLAY_ROOTS,
                    split="train",
                    video_max_side=0,   # native resolution; Cosmos handles mixed sizes
                    still_max_side=0,
                    num_video_frames=45,
                    mixture=dict(SHAKEDOWN_MIXTURE),
                    presence=dict(CONDITIONED_PRESENCE),
                    cfg_dropout_rate=0.10,
                    degrade=True,
                    max_samples=None,
                    seed=0,
                    tokenizer_config="${model.config.vlm_config.tokenizer}",
                    max_caption_tokens=2048,
                ),
            ),
        ),
    ),
)

cs.store(group="experiment", package="_global_", name="aigen_rgbd_depth_nano", node=aigen_rgbd_depth_nano)
