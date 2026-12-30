# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""The routed experts of an INT4 checkpoint, computed in the 8-bit format of the GPU's tensor cores.

Hopper (H100) multiplies plain E4M3: a row of weights and a row of activations have one fp32 scale each, applied to the
accumulators, and the GEMMs are SGLang's (:func:`magi2_moe_sm103_fp8_ranked`: WGMMA, 128-row tiles of one expert).

Blackwell multiplies MXFP8: E4M3 weights and activations with one UE8M0 scale per 32 inputs. A head's rows are quantized once and sorted by expert; one grouped QuACK GEMM applies gate and up, the clamped SwiGLU
and the quantization of its output, a second one applies down and writes bf16. The scale factors of a grouped operand
sit in 128-row tiles: those of expert e start at tile offsets[e] // 128 + e.

The weights stay in the checkpoint's INT4 and are unpacked (:func:`unpack`) one head at a time: the tensor core reads its
operands from shared memory, so a decode inside the GEMM would run once per tile of rows.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from quack.activation import swiglu_oai_tanh
from quack.blockscaled.operand import MXFP8_E4M3, BlockScaledOperand
from quack.blockscaled.quantize import quantize_mx
from quack.epilogue.frontend import gemm_epilogue, unpack
from quack.epilogue.ops import Scalar, TileStore
from quack.epilogue.quantize_out import BlockScaleFactorStore
from quack.gemm_interface import gemm

import inference.third_party  # noqa: F401
from inference.model import quack_sm120
from sglang.kernels.ops.diffusion.gemm.magi2_moe_triton import _combine_kernel, magi2_moe_sm103_fp8_ranked

quack_sm120.apply()


@gemm_epilogue(
    outputs=(TileStore("postact", elems_per_acc=0.5),),
    mode="acc_pair",
    extra_ops=(
        BlockScaleFactorStore("postact_sf", output="postact", norm_const_name="postact_norm"),
        Scalar("postact_norm", neutral=1.0),
    ),
)
def _swiglu7_mxfp8(acc):
    gate, up = unpack(acc)
    return {"postact": swiglu_oai_tanh(gate, up, limit=7.0)}


@triton.jit(do_not_specialize=["n_rows"])
def _scatter_kernel(
    x_ptr, sf_ptr, ids_ptr, rank_ptr, off_ptr, a_ptr, asf_ptr, pos_ptr, n_rows,
    D: tl.constexpr, SF: tl.constexpr, TOP_K: tl.constexpr, R: tl.constexpr,
):  # fmt: skip
    r = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    rm = r < n_rows
    d, s = tl.arange(0, D), tl.arange(0, SF)
    x = tl.load(x_ptr + r[:, None] * D + d[None, :], mask=rm[:, None], other=0)
    sf = tl.load(sf_ptr + r[:, None] * SF + s[None, :], mask=rm[:, None], other=0)
    for k in tl.static_range(TOP_K):
        e = tl.load(ids_ptr + r * TOP_K + k, mask=rm, other=0)
        rank = tl.load(rank_ptr + r * TOP_K + k, mask=rm, other=0)
        first = tl.load(off_ptr + e, mask=rm, other=0)
        dest = first + rank
        tl.store(a_ptr + dest.to(tl.int64)[:, None] * D + d[None, :], x, mask=rm[:, None])
        tl.store(pos_ptr + r * TOP_K + k, dest, mask=rm)
        tile = (first // 128 + e + rank // 128).to(tl.int64)
        m = rank % 128
        at = (tile * (SF // 4) * 512 + (m % 32) * 16 + (m // 32) * 4)[:, None] + ((s // 4) * 512 + s % 4)[None, :]
        tl.store(asf_ptr + at, sf, mask=rm[:, None])


@torch.compile(dynamic=True)
def _quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return quantize_mx(x, MXFP8_E4M3.name)


class Int4Weight(NamedTuple):
    """A head's [rows, inputs] weights ``(code - zero) * scale``, rows = E * outputs, as the checkpoint stores them."""

    codes: torch.Tensor  # [rows, inputs / 2] uint8, low nibble first
    scale: torch.Tensor  # [inputs / 64, rows] bf16
    zero: torch.Tensor  # [inputs / 64, rows] uint8


@triton.jit
def _to_bf16(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _code(q, i, offset):
    # 2^23 | code is the fp32 2^23 + code: offset takes 2^23 + zero off
    return (((q >> (4 * i)) & 15) | 0x4B000000).to(tl.float32, bitcast=True) - offset


@triton.jit
def _e4m3(n, scale):
    # scale carries 2^-120, which makes the fp32 exponent field E4M3's. Round to bf16, as the quantizer's input is,
    # then to 3 mantissa bits, half to even.
    v = n * scale
    b = _to_bf16(v).to(tl.int32, bitcast=True) & 0x7FFFFFFF
    b = (b + 0x7FFFF + ((b >> 20) & 1)) >> 20
    return b | ((v.to(tl.int32, bitcast=True) >> 24) & 128)


@triton.jit
def _unpack_kernel(q_ptr, s_ptr, z_ptr, out_ptr, sf_ptr, ROWS: tl.constexpr, K: tl.constexpr, R: tl.constexpr):
    r, block = (tl.program_id(0).to(tl.int64) * R + tl.arange(0, R))[:, None], tl.arange(0, K // 32)[None, :]
    at = (r * (K // 8) + block * 4)[:, :, None] + tl.arange(0, 4)[None, None, :]
    q = tl.load(q_ptr + at)
    offset = (tl.load(z_ptr + (block // 2) * ROWS + r).to(tl.float32) + 8388608.0)[:, :, None]
    s = tl.load(s_ptr + (block // 2) * ROWS + r).to(tl.float32)
    n0, n1, n2, n3 = _code(q, 0, offset), _code(q, 1, offset), _code(q, 2, offset), _code(q, 3, offset)
    n4, n5, n6, n7 = _code(q, 4, offset), _code(q, 5, offset), _code(q, 6, offset), _code(q, 7, offset)
    a = tl.maximum(tl.maximum(tl.abs(n0), tl.abs(n1)), tl.maximum(tl.abs(n2), tl.abs(n3)))
    a = tl.maximum(a, tl.maximum(tl.maximum(tl.abs(n4), tl.abs(n5)), tl.maximum(tl.abs(n6), tl.abs(n7))))
    # The block's UE8M0 scale: its largest weight over 448, rounded up to a power of two
    top = (_to_bf16(tl.max(a, axis=2) * s) / 448.0).to(tl.int32, bitcast=True)
    e = (top >> 23) + ((top & 0x7FFFFF) != 0).to(tl.int32)
    atom = ((r // 128) * (K // 128) + block // 4) * 512
    tl.store(sf_ptr + atom + (r % 32) * 16 + (r // 32 % 4) * 4 + block % 4, e.to(tl.int8))
    s = (s * ((134 - e) << 23).to(tl.float32, bitcast=True))[:, :, None]  # 2^-120 over the block's scale
    low = _e4m3(n0, s) | (_e4m3(n1, s) << 8) | (_e4m3(n2, s) << 16) | (_e4m3(n3, s) << 24)
    high = _e4m3(n4, s) | (_e4m3(n5, s) << 8) | (_e4m3(n6, s) << 16) | (_e4m3(n7, s) << 24)
    out = (low.to(tl.int64) & 0xFFFFFFFF) | (high.to(tl.int64) << 32)
    tl.store(out_ptr + at, out)


def unpack_int4(w: Int4Weight, num_experts: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The weights' E4M3 values [E, outputs, inputs] and UE8M0 scales, bit for bit what Quack's quantizer gives for them
    in bf16."""
    rows, k, dev = w.codes.shape[0], w.codes.shape[1] * 2, w.codes.device
    q = torch.empty(num_experts, rows // num_experts, k, dtype=torch.float8_e4m3fn, device=dev)
    sf = torch.empty(num_experts, rows // num_experts // 128, k // 128, 32, 4, 4, dtype=torch.float8_e8m0fnu, device=dev)
    R = 2048 // k
    _unpack_kernel[(rows // R,)](
        w.codes.view(torch.int32), w.scale, w.zero, q.view(torch.int64), sf.view(torch.uint8),
        ROWS=rows, K=k, R=R, enable_fp_fusion=False, num_warps=2,
    )  # fmt: skip
    return q, sf


@triton.jit
def _unpack_fp8_kernel(
    q_ptr, s_ptr, z_ptr, out_ptr, sf_ptr, ROWS: tl.constexpr, K: tl.constexpr, R: tl.constexpr
):  # fmt: skip
    r, group = tl.program_id(0) * R + tl.arange(0, R), tl.arange(0, K // 64)[None, :]
    rows = r.to(tl.int64)[:, None]
    q = tl.load(q_ptr + (rows * (K // 8) + group * 8)[:, :, None] + tl.arange(0, 8)[None, None, :])
    offset = (tl.load(z_ptr + group.to(tl.int64) * ROWS + rows).to(tl.float32) + 8388608.0)[:, :, None]
    s = tl.load(s_ptr + group.to(tl.int64) * ROWS + rows).to(tl.float32)[:, :, None]
    # [rows, groups, words, 8 codes]
    n = (((q[:, :, :, None] >> (4 * tl.arange(0, 8))[None, None, None, :]) & 15) | 0x4B000000).to(tl.float32, bitcast=True)
    v = (n - offset[:, :, :, None]) * s[:, :, :, None]
    v = tl.reshape(v, (R, K))
    # The row's largest weight becomes the largest E4M3 value.
    scale = tl.maximum(tl.max(tl.abs(v), axis=1) / 448.0, 1e-30)
    v = tl.minimum(tl.maximum(v * (1.0 / scale)[:, None], -448.0), 448.0)
    tl.store(out_ptr + rows * K + tl.arange(0, K)[None, :], v.to(tl.float8e4nv))
    tl.store(sf_ptr + r, scale)


def unpack_fp8(w: Int4Weight, num_experts: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The weights' E4M3 values [E, outputs, inputs] and the fp32 scale of every row [E, outputs]."""
    rows, k, dev = w.codes.shape[0], w.codes.shape[1] * 2, w.codes.device
    q = torch.empty(num_experts, rows // num_experts, k, dtype=torch.float8_e4m3fn, device=dev)
    scale = torch.empty(num_experts, rows // num_experts, dtype=torch.float32, device=dev)
    R = 4096 // k
    _unpack_fp8_kernel[(rows // R,)](
        w.codes.view(torch.int32), w.scale, w.zero, q, scale, ROWS=rows, K=k, R=R, num_warps=4
    )  # fmt: skip
    return q, scale


def _is_hopper(device: torch.device) -> bool:
    return torch.cuda.get_device_capability(device)[0] == 9


def chunk_rows(device: torch.device) -> int:
    """The rows of a head that run at a time: each takes ``top_k`` slots of some 2 KB."""
    return 1 << 17 if _is_hopper(device) else 1 << 15


def unpack(w_gate_up: Int4Weight, w_down: Int4Weight, num_experts: int) -> tuple:
    """A head's weights as :func:`experts` takes them; w_gate_up with rows g0, u0, g1, u1, ..."""
    if _is_hopper(w_down.codes.device):
        return *unpack_fp8(w_gate_up, num_experts), *unpack_fp8(w_down, num_experts)
    return tuple(BlockScaledOperand(*unpack_int4(w, num_experts), MXFP8_E4M3).mT for w in (w_gate_up, w_down))


def experts(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    ranks: torch.Tensor,
    counts: torch.Tensor,
    unpacked: tuple,
    out: torch.Tensor,
) -> None:
    """The weighted sum of every row's routed experts of one head: x [T, d] bf16, its routes as SGLang's router gives them
    (ids, weights and ranks [T, top_k], counts [E]), the weights as :func:`unpack` gives them, out [T, d] bf16, which may
    be x."""
    if _is_hopper(x.device):
        magi2_moe_sm103_fp8_ranked(x, ids, ranks, counts, weights, *unpacked, out=out, sm90=True, tanh=True)
        return
    w_gate_up, w_down = unpacked
    (T, d), top_k, dev = x.shape, ids.shape[1], x.device
    E, f = counts.shape[0], w_down.shape[-2]
    rows, sf_tiles = T * top_k, triton.cdiv(T * top_k, 128) + E - 1
    offsets = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))

    def scales(k: int) -> torch.Tensor:
        return torch.empty(1, sf_tiles, k // 128, 32, 4, 4, dtype=torch.float8_e8m0fnu, device=dev)

    x8, sf = _quantize_rows(x.contiguous())
    a, a_sf = torch.empty(rows, d, dtype=torch.float8_e4m3fn, device=dev), scales(d)
    pos = torch.empty(rows, dtype=torch.int32, device=dev)
    _scatter_kernel[(triton.cdiv(T, 16),)](
        x8.view(torch.uint8), sf.view(torch.uint8), ids, ranks, offsets, a.view(torch.uint8), a_sf.view(torch.uint8),
        pos, T, D=d, SF=d // 32, TOP_K=top_k, R=16, num_warps=4,
    )  # fmt: skip
    hidden, hidden_sf = torch.empty(rows, f, dtype=torch.float8_e4m3fn, device=dev), scales(f)
    _swiglu7_mxfp8(
        BlockScaledOperand(a, a_sf, MXFP8_E4M3),
        w_gate_up,
        out={"postact": hidden},
        postact_sf=hidden_sf,
        cu_seqlens_m=offsets,
        tuned=False,
        store_d=False,  # or Quack also writes the bf16 gate and up features, four times the size of ``hidden``
    )
    y = gemm(
        BlockScaledOperand(hidden, hidden_sf, MXFP8_E4M3),
        w_down,
        cu_seqlens_m=offsets,
        out_dtype=torch.bfloat16,
        tuned=False,
    )
    _combine_kernel[(T,)](
        y, pos, weights, out, out.stride(0), D=d, BLOCK_D=d, TOP_K=top_k, enable_fp_fusion=False, num_warps=1
    )
