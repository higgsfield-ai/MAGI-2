# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""Building a MAGI-2 model from a released checkpoint.

A checkpoint is a directory of ``*.safetensors`` shards holding every tensor whole, under the model's parameter names,
and the ``model.safetensors.index.json`` mapping each name to its shard. The MoE expert tensors hold every head,
head-major ([num_heads * num_experts, ...]); each rank reads only its heads' rows
(:class:`inference.model.magi2.MultiHeadMoE`), and the heads padded for expert parallelism are zeros.

The experts may instead be GPTQ INT4 (RadixArk/MAGI-2-INT4), streamed as they are while the model runs
(:mod:`inference.infra.offload`). For each of ``w13`` (W_gate_up, its gate and up rows interleaved) and ``w2`` (W_down),
all [num_heads, ...]: ``_q`` two codes per byte, low nibble first, [num_experts * rows, inputs / 2]; ``_s`` and ``_z`` a
scale and zero point per 64 inputs, [inputs / 64, num_experts * rows]. A weight is (code - zero) * scale.
"""

from __future__ import annotations

import functools
import json
import os
from collections import defaultdict

import torch
from safetensors import safe_open

from inference.common.magi2_config import ModelConfig, OffloadConfig
from inference.infra import parallel
from inference.infra.offload import ExpertStreamer, LayerStreamer
from inference.model.magi2 import Magi2Transformer, MultiHeadMoE
from inference.utils import print_rank_0

INDEX_FILE = "model.safetensors.index.json"
_EXPERT_WEIGHTS = ("W_gate_up", "W_down")
_ROUTER_ROWS = ("router.weight", "router.expert_bias")


def _checkpoint_index(ckpt_dir: str) -> dict[str, str]:
    path = os.path.join(ckpt_dir, INDEX_FILE)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no {INDEX_FILE} under {ckpt_dir}")
    with open(path) as f:
        weight_map = json.load(f)["weight_map"]
    return {name: os.path.join(ckpt_dir, shard) for name, shard in weight_map.items()}


def _moe_owner(model: Magi2Transformer, name: str) -> tuple[MultiHeadMoE, str] | None:
    """The MoE a parameter name belongs to and its name inside it, if any."""
    prefix, sep, local = name.partition(".moe_mlp.")
    if not sep:
        return None
    return model.get_submodule(prefix + ".moe_mlp"), local


def _read(f, model: Magi2Transformer, name: str, target: torch.Tensor) -> torch.Tensor:
    owner = _moe_owner(model, name)
    if owner is None or not (owner[1] in _EXPERT_WEIGHTS or owner[1] in _ROUTER_ROWS):
        return f.get_tensor(name)
    moe, local = owner
    E = moe.num_experts
    if local in _ROUTER_ROWS:
        first, last = 0, moe.num_heads
    else:
        first, last = moe.head_start, min(moe.head_start + moe.local_heads, moe.num_heads)
    rows = f.get_slice(name)[first * E : max(first, last) * E]
    if rows.shape[0] < target.shape[0]:
        rows = torch.cat([rows, rows.new_zeros(target.shape[0] - rows.shape[0], *rows.shape[1:])])
    return rows


def _stream_int4_experts_(
    model: Magi2Transformer, index: dict[str, str], device: torch.device, offload: OffloadConfig, tokens: int
) -> set[str]:
    """Have the MoEs take their experts from an :class:`ExpertStreamer`; returns the names of the tensors it reads."""
    moes, files = [], []
    for prefix, moe in model.named_modules():
        if not isinstance(moe, MultiHeadMoE):
            continue
        names = {f"{w}_{part}": f"{prefix}.experts.{w}_{part}" for w in ("w13", "w2") for part in "qsz"}
        paths = {index.get(name) for name in names.values()}
        if None in paths or len(paths) != 1:
            raise KeyError(f"expert_weights int4 needs an INT4 checkpoint with the experts of {prefix} in one shard")
        moes.append(moe)
        files.append((paths.pop(), names))
    heads = slice(moes[0].head_start, min(moes[0].head_start + moes[0].local_heads, moes[0].num_heads))

    def stream_layers() -> None:
        model.layer_streamer = LayerStreamer(model.block.layers, device)

    model.streamer = ExpertStreamer(files, heads, offload, device, tokens, stream_layers)
    for i, moe in enumerate(moes):
        moe.stream_experts = functools.partial(model.streamer.experts, i)
    return {name for _, names in files for name in names.values()}


@torch.no_grad()
def load_model(
    config: ModelConfig,
    ckpt_dir: str,
    device: torch.device,
    offload: OffloadConfig = OffloadConfig(),
    tokens: int = 0,
) -> Magi2Transformer:
    """Build the model on ``device`` and fill it from ``ckpt_dir``; every parameter and buffer must be found. With
    ``offload``, the INT4 experts are streamed while the model runs instead, with room on the GPU for sequences of
    ``tokens``."""
    with torch.device("meta"):
        model = Magi2Transformer(config)
    model.to_empty(device=device)
    model.reset_buffers()

    index = _checkpoint_index(ckpt_dir)
    targets = model.state_dict()
    missing = sorted(set(targets) - set(index))
    if missing:
        raise KeyError(f"{len(missing)} tensors missing from {ckpt_dir}, e.g. {missing[:5]}")
    by_file = defaultdict(list)
    for name in targets:
        by_file[index[name]].append(name)
    for path, names in sorted(by_file.items()):
        with safe_open(path, framework="pt") as f:
            for name in names:
                target = targets[name]
                tensor = _read(f, model, name, target)
                if tensor.shape != target.shape or tensor.dtype != target.dtype:
                    raise ValueError(
                        f"{name}: checkpoint {tuple(tensor.shape)} {tensor.dtype}, model {tuple(target.shape)} {target.dtype}"
                    )
                target.copy_(tensor)
    loaded = set(targets)
    del targets, target, tensor  # they would keep the memory of layers that are streamed from here on
    streamed = set()
    if offload.enabled:
        streamed = _stream_int4_experts_(model, index, device, offload, tokens)
    else:
        for module in model.modules():
            if isinstance(module, MultiHeadMoE):
                module.interleave_gate_up_()
    unused = len(set(index) - loaded - streamed)
    print_rank_0(
        f"[magi2] loaded {len(loaded)} tensors from {ckpt_dir} ({len(streamed)} more are streamed, {unused} unused)"
    )
    return model.eval()
