# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Aigen forward-dynamics recipes on Cosmos3-Nano (navigation + arm actuation).

Forward dynamics: first frame + per-frame actions (clean) -> predict the video. This
teaches the world model the robot's dynamics before any policy work. Two embodiments
(one experiment each; mix later with dataset ratios if desired):

* ``aigen_action_fd_nav``  — driving, nav cameras; action = 9-D planar ego-pose delta.
* ``aigen_action_fd_arm``  — weeding actuation, crop/eval cameras; action = 13-D
  (nav block + two arms x [pitch, yaw] joints).

Derived from ``action_policy_droid_nano`` (same optimizer selection: generation + action
heads, 5x lr on the fresh action heads which the base checkpoint does not train — LoRA
alone cannot train freshly-initialized modules), with mode="forward_dynamics",
chunk_length=16 (17 observation frames, ``encode_exact_durations=[17]``), and the Aigen
clip dataset. Hyperparameters follow the upstream FD cookbook TOML
(action_fd_droid_posttrain: 480p, chunk 16, selective activation checkpointing).

Local smoke (single GPU)::

    torchrun --nproc_per_node=1 -m cosmos_framework.scripts.train \
        --config=cosmos_framework/configs/base/config.py -- \
        experiment=aigen_action_fd_nav \
        checkpoint.load_path=<Cosmos3-Nano DCP dir> \
        model.config.parallelism.data_parallel_shard_degree=1 trainer.max_iter=60

8xH100: leave ``data_parallel_shard_degree=8`` (the default below) and raise
``trainer.max_iter`` / ``scheduler.cycle_lengths``.
"""

import copy

from hydra.core.config_store import ConfigStore

from cosmos_framework.configs.base.experiment.action.posttrain_config.action_policy_droid_nano import (
    action_policy_droid_nano,
)
from cosmos_framework.data.vfm.action.datasets.aigen_action_dataset import get_aigen_action_sft_dataset
from cosmos_framework.utils.lazy_config import LazyCall as L

cs = ConfigStore.instance()

_AIGEN_ACTION_ROOT = "/data/cosmos3_datasets/action/v0"


def _make_fd_experiment(*, name: str, embodiment: str):
    experiment = copy.deepcopy(action_policy_droid_nano)
    experiment["defaults"] = [
        d if not (isinstance(d, dict) and "override /checkpoint" in d) else {"override /checkpoint": "local"}
        for d in experiment["defaults"]
    ]
    experiment["job"] = dict(
        project="cosmos3",
        group="aigen_action",
        name=name,
        wandb_mode="disabled",
    )
    # chunk_length=16 -> 17 observation frames (the internal chunk-16 setting).
    experiment["model"]["config"]["tokenizer"]["encode_exact_durations"] = [17]
    experiment["checkpoint"]["load_path"] = "/home/aigen/roy/checkpoints/Cosmos3-Nano-dcp"
    experiment["checkpoint"]["save_iter"] = 250
    experiment["trainer"]["max_iter"] = 2000
    experiment["scheduler"]["cycle_lengths"] = [2000]
    experiment["dataloader_train"]["dataset_name"] = f"action_{embodiment}"
    # Aigen v0 is tiny compared to DROID: count-capped batches keep steps deterministic.
    experiment["dataloader_train"]["max_samples_per_batch"] = 8
    experiment["dataloader_train"]["dataloader"]["num_workers"] = 2
    experiment["dataloader_train"]["dataloader"]["datasets"] = dict(
        aigen=dict(
            ratio=1,
            dataset=L(get_aigen_action_sft_dataset)(
                root=_AIGEN_ACTION_ROOT,
                embodiment=embodiment,
                split="train",
                chunk_length=16,
                stride=None,
                mode="forward_dynamics",
                normalization_path=None,
                resolution="480",
                max_action_dim="${model.config.max_action_dim}",
                tokenizer_config="${model.config.vlm_config.tokenizer}",
                cfg_dropout_rate=0.1,
                append_idle_frames=True,
            ),
        ),
    )
    return experiment


aigen_action_fd_nav = _make_fd_experiment(name="aigen_action_fd_nav", embodiment="aigen_nav")
aigen_action_fd_arm = _make_fd_experiment(name="aigen_action_fd_arm", embodiment="aigen_arm")

for _item, _name in [
    (aigen_action_fd_nav, "aigen_action_fd_nav"),
    (aigen_action_fd_arm, "aigen_action_fd_arm"),
]:
    cs.store(group="experiment", package="_global_", name=_name, node=_item)
