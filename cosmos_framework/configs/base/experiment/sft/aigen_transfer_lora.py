# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Aigen sim2real LoRA recipes on Cosmos3-Nano.

Two-stage post-training for Aigen depth/seg -> photoreal RGB transfer
(see cosmos repo docs/controlbridge_cosmos3_options.md):

* ``aigen_style_lora_nano``  — stage 1 "camera style" adapter: plain
  text-to-image on real camera RGBs (no control items), LoRA on the
  generator-side MLP projections only (appearance, not attention routing).
  Its merge scale is the camera-match dial at inference.
* ``aigen_transfer_lora_nano`` — stage 2 "control" adapter: image-transfer
  samples ``[depth?, seg?, target]`` with control-mix sampling
  (depth-only / seg-only / depth+seg / no-control), LoRA on the generator
  attention projections. Fixes palette/domain gap and makes dual-hint
  conditioning in-distribution.

Both warm-start from the released Cosmos3-Nano converted to DCP once via::

    python -m cosmos_framework.scripts.convert_model_to_dcp \
        --checkpoint-path Cosmos3-Nano -o <ckpt_dir>

Launch (single GB10 GPU)::

    torchrun --nproc_per_node=1 -m cosmos_framework.scripts.train \
        --config=cosmos_framework/configs/base/config.py -- \
        experiment=aigen_transfer_lora_nano \
        checkpoint.load_path=<ckpt_dir>

Smoke/overfit run: append
``dataloader_train.dataloader.datasets.transfer.dataset.max_samples=20 trainer.max_iter=60``.
"""

import copy

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.experiment.sft.models.nano_model_config import NANO_MODEL_CONFIG
from cosmos_framework.configs.base.experiment.sft.vision_sft_nano import vision_sft_nano
from cosmos_framework.data.vfm.joint_dataloader import (
    PackingDataLoader,
    RankPartitionedDataLoader,
)
from cosmos_framework.data.vfm.local_datasets.aigen_transfer_dataset import AigenTransferDataset
from cosmos_framework.utils.lazy_config import LazyCall as L
from cosmos_framework.utils.lazy_config import LazyDict

cs = ConfigStore.instance()

_AIGEN_DATA_ROOTS = ["/data/train/soybean_intrarow"]

_LORA_MODEL_CONFIG = copy.deepcopy(NANO_MODEL_CONFIG)
_LORA_MODEL_CONFIG.update(
    lora_enabled=True,
    lora_rank=16,
    lora_alpha=32,
    # Overridden per stage below.
    lora_target_modules="q_proj_moe_gen,k_proj_moe_gen,v_proj_moe_gen,o_proj_moe_gen",
)
# Single-GPU GB10: no sharding, and no EMA — the base is frozen under LoRA, so an
# EMA copy of the full 16B model is 32GB of memory for nothing.
_LORA_MODEL_CONFIG["parallelism"] = dict(_LORA_MODEL_CONFIG["parallelism"], data_parallel_shard_degree=1)
_LORA_MODEL_CONFIG["ema"] = dict(enabled=False, iteration_shift=0, rate=0.1)


def _make_aigen_experiment(*, name: str, lora_target_modules: str, control_mix: tuple, lr: float) -> LazyDict:
    experiment = copy.deepcopy(vision_sft_nano)
    experiment["defaults"] = [
        d if not (isinstance(d, dict) and "override /checkpoint" in d) else {"override /checkpoint": "local"}
        for d in experiment["defaults"]
    ]
    experiment["job"] = dict(
        project="cosmos3",
        group="aigen",
        name=name,
        wandb_mode="disabled",
    )
    experiment["model"] = dict(
        config=copy.deepcopy(_LORA_MODEL_CONFIG) | dict(lora_target_modules=lora_target_modules),
    )
    # Per-key assignment: the copied node is an OmegaConf DictConfig whose
    # load_path is MISSING ("???"), so dict(...)-style merges (which read every
    # key) would raise MissingMandatoryValue.
    experiment["optimizer"]["keys_to_select"] = ["lora_"]
    experiment["optimizer"]["lr"] = lr
    experiment["scheduler"]["cycle_lengths"] = [2000]
    experiment["scheduler"]["warm_up_steps"] = [100]
    experiment["trainer"]["max_iter"] = 2000
    experiment["trainer"]["grad_accum_iter"] = 1
    experiment["trainer"]["logging_iter"] = 10
    experiment["checkpoint"]["load_path"] = "/home/aigen/roy/checkpoints/Cosmos3-Nano-dcp"
    experiment["checkpoint"]["load_training_state"] = False
    # The base DCP has no lora_A/lora_B keys (they start at zero-effect init)
    # and no net_ema branch; partial load is the intended semantics here.
    experiment["checkpoint"]["strict_resume"] = False
    experiment["checkpoint"]["keys_to_skip_loading"] = ["net_ema."]
    experiment["checkpoint"]["save_iter"] = 500
    experiment["dataloader_train"] = L(PackingDataLoader)(
        audio_sample_rate=48000,
        dataset_name="default",
        max_samples_per_batch=None,
        # 720p image item ≈ 920 tokens after 16x VAE + 2x patchify; [depth, seg, target]
        # ≈ 2.8k vision tokens + caption. 8192 packs 1-2 samples per step, which fits
        # a 16B model + activations on a single 128GB GB10.
        max_sequence_length=8192,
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
                transfer=dict(
                    ratio=1,
                    dataset=L(AigenTransferDataset)(
                        roots=_AIGEN_DATA_ROOTS,
                        control_mix=list(control_mix),
                        cfg_dropout_rate=0.1,
                        require_structured_caption=True,
                        max_samples=None,
                        seed=0,
                        tokenizer_config="${model.config.vlm_config.tokenizer}",
                        max_caption_tokens=2048,
                    ),
                ),
            ),
        ),
    )
    return experiment


aigen_transfer_lora_nano = _make_aigen_experiment(
    name="aigen_transfer_lora_nano",
    lora_target_modules="q_proj_moe_gen,k_proj_moe_gen,v_proj_moe_gen,o_proj_moe_gen",
    control_mix=(0.2, 0.3, 0.4, 0.1),
    lr=1.0e-4,
)

aigen_style_lora_nano = _make_aigen_experiment(
    name="aigen_style_lora_nano",
    # Generator-side MLP only (appearance without attention routing); requires the
    # qualified-suffix targeting support in utils/vfm/lora.py.
    lora_target_modules="mlp_moe_gen.gate_proj,mlp_moe_gen.up_proj,mlp_moe_gen.down_proj",
    control_mix=(0.0, 0.0, 0.0, 1.0),
    lr=1.0e-4,
)

for _item, _name in [
    (aigen_transfer_lora_nano, "aigen_transfer_lora_nano"),
    (aigen_style_lora_nano, "aigen_style_lora_nano"),
]:
    cs.store(group="experiment", package="_global_", name=_name, node=_item)
