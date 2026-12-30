# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""The one process group MAGI-2 runs on.

Every rank of the world is at once a context-parallel rank (it holds an even, contiguous share of the sequence rows
and attends a share of the heads, Ulysses style) and an expert-parallel rank (it holds a share of the MoE heads'
experts). Dense weights are replicated.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import torch
import torch.distributed as dist


def init_distributed() -> torch.device:
    """Join the torchrun world (if any) and pick this rank's GPU."""
    if "WORLD_SIZE" in os.environ and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    return torch.device("cuda", local_rank)


def world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def is_main() -> bool:
    return rank() == 0


def barrier() -> None:
    if world_size() > 1:
        dist.barrier()


def broadcast_object(obj: Any) -> Any:
    """``obj`` of rank 0 on every rank."""
    if world_size() == 1:
        return obj
    box = [obj]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def min_over_ranks(value: int) -> int:
    if world_size() == 1:
        return value
    box = torch.tensor(value, dtype=torch.int64, device=torch.cuda.current_device())
    dist.all_reduce(box, op=dist.ReduceOp.MIN)
    return int(box)


def broadcast_tensor(x: Optional[torch.Tensor], device: torch.device) -> torch.Tensor:
    """``x`` of rank 0 on every rank's ``device``; the other ranks' ``x`` is ignored and may be None."""
    if world_size() == 1:
        return x.to(device)
    shape, dtype = broadcast_object((x.shape, x.dtype) if is_main() else None)
    x = x.to(device).contiguous() if is_main() else torch.empty(shape, dtype=dtype, device=device)
    dist.broadcast(x, src=0)
    return x


# ---------------------------------------------------------------------------
# Sequence rows
# ---------------------------------------------------------------------------


def row_range(num_rows: int) -> tuple[int, int]:
    """[start, end) of this rank's contiguous share of ``num_rows`` rows, which must divide by the world size."""
    ws = world_size()
    if num_rows % ws:
        raise ValueError(f"{num_rows} rows do not split evenly over {ws} ranks")
    share = num_rows // ws
    return rank() * share, (rank() + 1) * share


def gather_rows(x: torch.Tensor) -> torch.Tensor:
    """Every rank's rows (its :func:`row_range` share), in rank order."""
    ws = world_size()
    if ws == 1:
        return x
    out = x.new_empty(ws * x.shape[0], *x.shape[1:])
    dist.all_gather_into_tensor(out, x.contiguous())
    return out


# Rows of every rank exchanged at a time.
_EXCHANGE_ROWS = 1 << 14


def _exchange_(x: torch.Tensor) -> torch.Tensor:
    """All-to-all of x [ws, s, ...] in its own memory: block r, for rank r, becomes the block rank r had for this one."""
    for a in range(0, x.shape[1], _EXCHANGE_ROWS):
        rows = slice(a, a + _EXCHANGE_ROWS)
        send = x[:, rows].contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send)
        x[:, rows] = recv
    return x


def by_rank(s: int, heads: int, *shape: int, like: torch.Tensor) -> torch.Tensor:
    """Memory for ``s`` rows of ``heads`` heads as :func:`seq_to_head_` takes them: [ws, s, heads / ws, *shape]."""
    return like.new_empty(world_size(), s, heads // world_size(), *shape)


def split_heads(x: torch.Tensor) -> torch.Tensor:
    """[n, heads, ...] -> the same rows as they go in memory of :func:`by_rank`: [ws, n, heads / ws, ...]."""
    return x.unflatten(1, (world_size(), -1)).transpose(0, 1)


def merge_heads(x: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`split_heads`."""
    return x.transpose(0, 1).flatten(1, 2)


def seq_to_head_(x: torch.Tensor) -> torch.Tensor:
    """x [ws, s, H / ws, ...], this rank's rows with every head as :func:`split_heads` orders them -> [ws * s, H / ws, ...],
    every row with this rank's heads, in the same memory."""
    return (_exchange_(x) if world_size() > 1 else x).flatten(0, 1)


def head_to_seq_(x: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`seq_to_head_`, in the memory of ``x``."""
    x = x.unflatten(0, (world_size(), -1))
    return _exchange_(x) if world_size() > 1 else x
