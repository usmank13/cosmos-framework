# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Merge one or more trained LoRA adapters into a base Cosmos3 checkpoint.

Loads the base checkpoint (HF snapshot or registry name, e.g. ``Cosmos3-Nano``)
through :meth:`Cosmos3OmniModel.from_pretrained_dcp` — which handles all
layout/naming translation — then applies each adapter's low-rank deltas
directly onto the model state dict::

    W <- W + scale * (alpha / rank) * (lora_B @ lora_A)

and writes a DCP checkpoint (``<out>/model`` + ``checkpoint.json`` +
``model/config.json``) shaped like the output of ``convert_model_to_dcp``.

Adapters are DCP training checkpoints from LoRA runs (e.g.
``.../checkpoints/iter_000000060``); only their ``*.lora_A/lora_B`` keys are
read. Multiple adapters compose additively — pass independent scales to tune
each contribution (e.g. style adapter at 0.5, control adapter at 1.0)::

    python -m cosmos_framework.scripts.aigen_merge_lora \\
        --base Cosmos3-Nano \\
        --adapter /path/to/style_ckpt/iter_000002000:0.5 \\
        --adapter /path/to/control_ckpt/iter_000002000:1.0 \\
        -o /path/to/merged
"""

from cosmos_framework.inference.common.init import init_script

init_script(
    env={
        "COSMOS_DEVICE": "cpu",
    }
)

import math
import shutil
from pathlib import Path
from typing import Annotated

import pydantic
import torch
import torch.distributed.checkpoint as dcp
import tyro
from torch.distributed.checkpoint.filesystem import FileSystemReader, FileSystemWriter
from torch.distributed.checkpoint.state_dict import get_model_state_dict

from cosmos_framework.checkpoint.dcp import CustomSavePlanner
from cosmos_framework.inference.args import OmniSetupOverrides
from cosmos_framework.inference.common.args import CheckpointOverrides, ResolvedPath
from cosmos_framework.inference.common.public_model_config import build_public_model_config
from cosmos_framework.inference.model import Cosmos3OmniConfig, Cosmos3OmniModel
from cosmos_framework.scripts.convert_model_to_dcp import _redirect_avae_to_local


class Args(pydantic.BaseModel):
    checkpoint: CheckpointOverrides
    """Base checkpoint (registry name like Cosmos3-Nano, or local HF snapshot path)."""
    adapter: list[str]
    """LoRA adapter(s) as '<dcp_checkpoint_dir>[:scale]' (scale defaults to 1.0)."""
    output_path: Annotated[ResolvedPath, tyro.conf.arg(aliases=("-o",))]
    """Output DCP checkpoint directory."""

    lora_rank: int = 16
    """Rank the adapters were trained with (sets the alpha/rank scale)."""
    lora_alpha: int = 32
    """Alpha the adapters were trained with."""


def _read_lora_state_dict(checkpoint_dir: Path) -> dict[str, torch.Tensor]:
    """Read only the lora_A/lora_B tensors from a DCP training checkpoint."""
    model_dir = checkpoint_dir / "model"
    if not model_dir.is_dir():
        model_dir = checkpoint_dir  # already points at the model subdir
    reader = FileSystemReader(str(model_dir))
    metadata = reader.read_metadata()
    template: dict[str, torch.Tensor] = {}
    for key, tensor_md in metadata.state_dict_metadata.items():
        if ".lora_A.weight" not in key and ".lora_B.weight" not in key:
            continue
        template[key] = torch.empty(tuple(tensor_md.size), dtype=tensor_md.properties.dtype)
    if not template:
        raise ValueError(f"No lora_A/lora_B keys found in {model_dir}")
    dcp.load(state_dict=template, storage_reader=reader)
    return template


def merge_lora(args: Args):
    adapters: list[tuple[Path, float]] = []
    for entry in args.adapter:
        path_str, _, scale_str = entry.rpartition(":")
        if not path_str:  # no ':' present
            path_str, scale_str = entry, "1.0"
        adapters.append((Path(path_str), float(scale_str)))

    print("Loading base model...")
    checkpoint_config = args.checkpoint.build_checkpoint(checkpoints=OmniSetupOverrides.CHECKPOINTS)
    hf_path = checkpoint_config.download_checkpoint()
    _redirect_avae_to_local(hf_path)
    model_dict = checkpoint_config.load_model_config_dict()
    hf_config = Cosmos3OmniConfig(model=build_public_model_config(model_dict))
    hf_model = Cosmos3OmniModel.from_pretrained_dcp(hf_path, config=hf_config)
    state_dict = get_model_state_dict(hf_model.model)

    lora_scale = args.lora_alpha / args.lora_rank
    for adapter_dir, user_scale in adapters:
        print(f"Applying adapter {adapter_dir} at scale {user_scale} (x {lora_scale} alpha/rank)...")
        lora_sd = _read_lora_state_dict(adapter_dir)
        pairs = 0
        for key_a, tensor_a in lora_sd.items():
            if ".lora_A.weight" not in key_a:
                continue
            key_b = key_a.replace(".lora_A.weight", ".lora_B.weight")
            base_key = key_a.replace(".lora_A.weight", ".weight")
            if base_key not in state_dict:
                raise KeyError(f"Adapter key {key_a} has no base weight {base_key} in the base model")
            delta = (lora_sd[key_b].float() @ tensor_a.float()) * (user_scale * lora_scale)
            base = state_dict[base_key]
            state_dict[base_key] = (base.float() + delta).to(base.dtype)
            pairs += 1
        print(f"  merged {pairs} weight deltas")

    # Match transformers default max shard size = 5GB (same as convert_model_to_dcp).
    max_shard_size = 5 * 1024**3
    model_size = sum(p.numel() * p.element_size() for p in state_dict.values() if isinstance(p, torch.Tensor))
    thread_count = math.ceil(model_size / max_shard_size)

    print("Saving merged model...")
    storage_writer = FileSystemWriter(args.output_path / "model", thread_count=thread_count)
    dcp.save(state_dict=state_dict, storage_writer=storage_writer, planner=CustomSavePlanner())
    shutil.copy(hf_path / "checkpoint.json", args.output_path / "checkpoint.json")
    hf_config.save_pretrained(args.output_path / "model")
    print(f"Saved merged checkpoint to {args.output_path}")


def main():
    args = tyro.cli(Args, description=__doc__, config=(tyro.conf.OmitArgPrefixes,))
    merge_lora(args)


if __name__ == "__main__":
    main()
