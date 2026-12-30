# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""The MAGI-2 diffusion transformer.

One sequence of tokens (video, audio, text, references) runs through ``num_layers`` layers. Every layer keeps
``num_stream`` residual streams (manifold-constrained hyper-connections, mHC) and has

* attention: dense grouped-query attention over every valid token, with a sigmoid output gate and attention sinks;
* an MLP: a dense SwiGLU MLP in the first and last layers, a multi-head MoE in the others.

Layers listed in ``mm_layers`` keep one weight per modality (video, audio, text) for their norms and projections.

Parallelism (see :mod:`inference.infra.parallel`): every rank holds an even share of the rows; attention gathers
every row of its share of the heads (Ulysses), the MoE gathers every row of its share of the MoE heads (expert
parallel). Parameter names follow the released checkpoints.

Where the experts do not fit next to the rows, they run as INT4 weights streamed from the host
(:mod:`inference.infra.offload`). What is several times as wide as the streams is computed for some rows at a time
(:func:`row_chunks`).
"""

from __future__ import annotations

import atexit
import contextlib
import functools
import itertools
import math
from typing import Callable, Iterator, Optional

import torch
import torch.nn.functional as F
from flash_attn.cute import flash_attn_func
from quack.activation import swiglu_oai
from quack.epilogue.frontend import gemm_epilogue
from quack.epilogue.math import unpack
from quack.epilogue.ops import TileStore
from quack.gemm_interface import gemm as quack_gemm
from torch import nn

from inference.common.magi2_config import ModelConfig, MoEConfig
from inference.infra import parallel
from inference.model import experts_int4
from inference.model.mhc import tile_pre, tile_post

# The compiled helpers see a new shape per modality split and clip length; past the limit (8) they run eagerly.
torch._dynamo.config.recompile_limit = 64

VIDEO, AUDIO, TEXT = 0, 1, 2
NUM_MODALITY = 3


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


_MAX_ROWS = 1 << 15  # a multiple of the 128 rows a tile of MXFP8 scales covers


def row_chunks(num_rows: int) -> list[slice]:
    """All rows in slices of at most ``_MAX_ROWS``."""
    return [slice(i, min(i + _MAX_ROWS, num_rows)) for i in range(0, max(num_rows, 1), _MAX_ROWS)]


def by_rows(f: Callable[[slice], torch.Tensor], num_rows: int) -> torch.Tensor:
    """``f`` of all rows, computed for one of :func:`row_chunks` at a time."""
    chunks = row_chunks(num_rows)
    if len(chunks) == 1:
        return f(chunks[0])
    out = None
    for rows in chunks:
        part = f(rows)
        if out is None:
            out = part.new_empty(num_rows, *part.shape[1:])
        out[rows] = part
    return out


class ForwardContext:
    """This rank's rows of one forward. Inside the layers the rows are sorted by modality (video, audio, text), so a
    per-modality weight applies to a contiguous slice; ``sizes`` are the slice lengths. The first ``valid`` rows of
    the whole sequence are tokens, the rest padding."""

    def __init__(self, modality: torch.Tensor, valid: int) -> None:
        self.perm = torch.argsort(modality, stable=True)
        self.inv_perm = torch.argsort(self.perm)
        self.sizes = torch.bincount(modality, minlength=NUM_MODALITY).tolist()
        self.valid = valid

    def sizes_of(self, rows: slice) -> list[int]:
        """The slice lengths of ``rows`` of the sorted rows."""
        ends = [0, *itertools.accumulate(self.sizes)]
        return [max(0, min(rows.stop, b) - max(rows.start, a)) for a, b in zip(ends, ends[1:])]


@torch.compile
def rms_norm(
    x: torch.Tensor, weight: Optional[torch.Tensor], sizes: list[int], eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """RMSNorm over the last dim, unscaled if ``weight`` is None; a weight of several modalities [E * dim] applies to
    the modality-sorted rows of ``x`` by ``sizes``."""
    t = x.float()
    t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)
    if weight is None:
        return t.to(out_dtype)
    w = weight.float().view(-1, x.shape[-1])
    if w.shape[0] > 1:
        w = w.repeat_interleave(torch.tensor(sizes, device=x.device), dim=0, output_size=x.shape[0])
        w = w.view(x.shape[0], *([1] * (x.dim() - 2)), x.shape[-1])
    return (t * w).to(out_dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, num_modality: int = 1, out_dtype: Optional[torch.dtype] = None, eps: float = 1e-6):
        super().__init__()
        self.num_modality, self.out_dtype, self.eps = num_modality, out_dtype, eps
        self.weight = nn.Parameter(torch.ones(num_modality * dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        return rms_norm(x, self.weight, sizes, self.eps, self.out_dtype or x.dtype)


class GroupedLinear(nn.Module):
    """A bias-free linear with one weight per modality ([E * out, in]) over modality-sorted rows."""

    def __init__(self, in_features: int, out_features: int, num_modality: int = 1, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.in_features, self.out_features, self.num_modality = in_features, out_features, num_modality
        self.weight = nn.Parameter(torch.empty(num_modality * out_features, in_features, dtype=dtype))

    def forward(self, x: torch.Tensor, sizes: Optional[list[int]] = None) -> torch.Tensor:
        if self.num_modality == 1:
            return F.linear(x, self.weight)
        weight = self.weight.view(self.num_modality, self.out_features, self.in_features)
        out = x.new_empty(x.shape[0], self.out_features)
        for i, (rows, out_rows) in enumerate(zip(x.split(sizes), out.split(sizes))):
            if rows.shape[0]:
                torch.mm(rows, weight[i].t(), out=out_rows)
        return out

@functools.lru_cache(maxsize=64)
def _cu_seqlens(sizes: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """[0, sizes[0], sizes[0] + sizes[1], ...] int32 on ``device`` (cached: the sizes repeat every layer and step)."""
    cu = torch.zeros(len(sizes) + 1, dtype=torch.int32)
    cu[1:] = torch.tensor(sizes, dtype=torch.int32).cumsum(0)
    return cu.to(device)


def _no_quack_tf32(x: torch.Tensor) -> bool:
    """H100, RTX PRO 6000, RTX 5090: Quack has no TF32 GEMM for them, torch has."""
    return torch.cuda.get_device_capability(x.device)[0] in (9, 12)


@contextlib.contextmanager
def _tf32() -> Iterator[None]:
    """TF32 for torch's fp32 GEMMs inside the block only: the embedders and the final linears stay in fp32."""
    before = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = before


class QuackGroupedGemm(GroupedLinear):
    """:class:`GroupedLinear` on Quack GEMMs: one varlen grouped GEMM over the modality-sorted rows instead of one
    GEMM per modality. fp32 weights run as TF32."""

    def forward(self, x: torch.Tensor, sizes: Optional[list[int]] = None) -> torch.Tensor:
        if x.dtype == torch.float32 and _no_quack_tf32(x):
            with _tf32():
                return super().forward(x, sizes)
        if self.num_modality == 1:
            return quack_gemm(x, self.weight.t(), tuned=False)
        weight = self.weight.view(self.num_modality, self.out_features, self.in_features).transpose(1, 2)
        return quack_gemm(x, weight, cu_seqlens_m=_cu_seqlens(tuple(sizes), x.device), tuned=False)


@gemm_epilogue(outputs=(TileStore("postact", elems_per_acc=0.5),), mode="acc_pair")
def _swiglu7_epilogue(acc):
    """:func:`swiglu7_pair` of [gate, up] accumulator pairs (adjacent N columns), from the fp32 accumulators."""
    gate, up = unpack(acc)
    return {"postact": swiglu_oai(gate, up, 1.702, 7.0)}


def interleave_gate_up(w: torch.Tensor) -> torch.Tensor:
    """[..., 2f, d] gate rows then up rows -> rows g0, u0, g1, u1, ... (the pairing :func:`_swiglu7_epilogue` reads)."""
    two_f, d = w.shape[-2:]
    return w.unflatten(-2, (2, two_f // 2)).transpose(-3, -2).reshape(w.shape)


def swiglu7_pair(gate: torch.Tensor, linear: torch.Tensor) -> torch.Tensor:
    """Clamped SwiGLU, in fp32."""
    gate, linear = gate.float().clamp(max=7.0), linear.float().clamp(-7.0, 7.0)
    return gate * torch.sigmoid(1.702 * gate) * (linear + 1)


@torch.compile
def swiglu7(x: torch.Tensor) -> torch.Tensor:
    """:func:`swiglu7_pair` of [gate | linear] features."""
    return swiglu7_pair(*x.chunk(2, dim=-1))


@torch.compile
def apply_rope(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """Rotate the first ``rope.shape[-1]`` features of ``x`` [rows, heads, head_dim] by each row's [sin | cos]."""
    half = rope.shape[-1] // 2
    sin, cos = rope.float()[:, None].tensor_split(2, -1)
    x1, x2, rest = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1).bfloat16()


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


# These take q, k and v out of the list they come in, so that their memory is free as soon as they are quantized.


def _pad(out: torch.Tensor, S: int) -> torch.Tensor:
    """``out`` with rows of zeros up to ``S``."""
    return out if out.shape[0] == S else torch.cat([out, out.new_zeros(S - out.shape[0], *out.shape[1:])])


# The values of Q (rows x heads x head_dim) one call of an attention kernel takes: it bounds what the kernel allocates, and
# SageAttention's offsets, which are 32-bit.
_ATTENTION_VALUES = 1 << 29


def _by_heads(qkv: list[torch.Tensor], valid: int, attend: Callable[..., torch.Tensor]) -> torch.Tensor:
    """``attend(q, k, v, heads)`` of the first ``valid`` rows, [1, valid, heads, D] each, some of the heads at a time. The
    result takes the place of q; padding rows are zeros."""
    q, k, v = qkv
    (_, H, D), G = q.shape, k.shape[1]
    groups = max(1, min(G, _ATTENTION_VALUES // (valid * D * (H // G))))
    for a in range(0, G, groups):
        kv, heads = slice(a, a + groups), slice(a * (H // G), (a + groups) * (H // G))
        q[:valid, heads] = attend(*(x[None, :valid, h].contiguous() for x, h in ((q, heads), (k, kv), (v, kv))), heads)[0]
    q[valid:] = 0
    return q


def attention_with_sinks(qkv: list[torch.Tensor], sinks: torch.Tensor, valid: int) -> torch.Tensor:
    """Softmax attention of every one of the first ``valid`` rows over the same rows; q [S, H, D], k / v [S, G, D]
    bf16 (G divides H: grouped-query attention), sinks [H] fp32 logits that join every row's softmax but carry no
    value (FlashAttention-4 learnable sinks). Padding rows output zeros. The output takes the place of q."""

    def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: slice) -> torch.Tensor:
        return flash_attn_func(q, k, v, softmax_scale=q.shape[-1] ** -0.5, learnable_sink=sinks[heads])[0]

    return _by_heads(qkv, valid, attend)


_mxfp8 = None


@atexit.register
def _free_mxfp8() -> None:
    """Drop the cuDNN graphs before the interpreter shuts down: nanobind reports those still alive as leaks."""
    global _mxfp8
    if _mxfp8 is not None:
        _mxfp8.graphs.clear()
        _mxfp8 = None


def attention_with_sinks_mxfp8(qkv: list[torch.Tensor], sinks: torch.Tensor, valid: int) -> torch.Tensor:
    """:func:`attention_with_sinks` on cuDNN's MXFP8 kernels."""
    from inference.model.sdpa_mxfp8 import CudnnMxfp8Sdpa, quantize_qkv_chunked

    global _mxfp8
    if _mxfp8 is None:
        _mxfp8 = CudnnMxfp8Sdpa()
    S, D = qkv[0].shape[0], qkv[0].shape[-1]
    mx = quantize_qkv_chunked(*(x[None, :valid] for x in qkv), rows=_MAX_ROWS)
    qkv.clear()
    return _pad(_mxfp8(mx, D**-0.5, sinks=sinks)[0], S)


# The shortest sequence worth DeCo's preparation, and the rows its sinks are applied to at a time (in fp32).
DECO_MIN_ROWS, _SINK_ROWS = 8192, 1 << 16


def attention_with_sinks_deco(
    qkv: list[torch.Tensor], sinks: torch.Tensor, valid: int, qk: str = "mxfp8", pv: str = "fp8"
) -> torch.Tensor:
    """:func:`attention_with_sinks` on the kernels of DeCo-Attention (TensorRT-LLM): Q and K in the format ``qk``, P and V
    in ``pv``, and the first-order error of the quantized scores added back in a few extra channels. A sink is one more
    softmax logit without a value, so it only scales a row by its softmax mass, ``sigmoid(lse - sink)``, outside the
    kernel. The formats of a GPU: Q and K as MXFP8 or NVFP4 and V as FP8 on B200, GB300 and Rubin; Q and K as NVFP4 and V
    as FP8 or NVFP4 on RTX PRO 6000."""
    q, k, v = qkv
    S = q.shape[0]
    if valid < DECO_MIN_ROWS:
        return attention_with_sinks(qkv, sinks, valid)
    import inference.third_party  # noqa: F401
    from tensorrt_llm._torch.visual_gen.cute_dsl_kernels.blackwell.deco_attention import run_attention

    out, lse = run_attention(
        q[None, :valid], k[None, :valid], v[None, :valid], qk=qk, pv=pv, qk_smoothing=True, with_lse=True,
        q_sample_rate=1 / 64, k_sample_rate=1 / 64, min_sample_rows=1024,
    )
    out, lse = out[0], lse[0]
    for a in range(0, valid, _SINK_ROWS):
        rows = slice(a, min(a + _SINK_ROWS, valid))
        out[rows] = (out[rows].float() * torch.sigmoid(lse[:, rows].T - sinks.float())[..., None]).to(out.dtype)
    return _pad(out, S)


def attention_with_sinks_sage(qkv: list[torch.Tensor], sinks: torch.Tensor, valid: int) -> torch.Tensor:
    """:func:`attention_with_sinks` on SageAttention2's kernel for Hopper: Q and K as INT8, P and V as FP8. The sinks are left
    out: measured over a video, they take 0.001% of the softmax mass on average and 0.2% in the head where they take the
    most."""
    from sageattention.core import sageattn_qk_int8_pv_fp8_cuda_sm90

    def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: slice) -> torch.Tensor:
        return sageattn_qk_int8_pv_fp8_cuda_sm90(q, k, v, tensor_layout="NHD", smooth_k=False)

    return _by_heads(qkv, valid, attend)


# The architectures an attention kernel runs on: the major compute capability of the GPU.
_ATTENTION_ARCHS = {
    "cudnn": (10, 12), "deco": (10,), "deco_nvfp4": (10, 12), "deco_nvfp4_nvfp4": (12,), "sage": (9,)
}  # fmt: skip


def _check_kernels(config: ModelConfig) -> None:
    arch, minor = torch.cuda.get_device_capability()
    kernel = config.mxfp8_attention
    if arch not in _ATTENTION_ARCHS.get(kernel, (arch,)):
        choices = [k for k in ATTENTION if arch in _ATTENTION_ARCHS.get(k, (arch,))]
        raise ValueError(
            f"arch_config.mxfp8_attention {kernel!r} does not run on {torch.cuda.get_device_name()} (sm_{arch}{minor}): "
            f"set it to one of {choices}"
        )


ATTENTION = {
    "bf16": attention_with_sinks,
    "sage": attention_with_sinks_sage,
    "cudnn": attention_with_sinks_mxfp8,
    "deco": attention_with_sinks_deco,
    "deco_nvfp4": functools.partial(attention_with_sinks_deco, qk="nvfp4"),
    "deco_nvfp4_nvfp4": functools.partial(attention_with_sinks_deco, qk="nvfp4", pv="nvfp4"),
}


class Attention(nn.Module):
    def __init__(self, config: ModelConfig, num_modality: int, kernel: str = "bf16") -> None:
        super().__init__()
        hidden, D = config.hidden_size, config.head_dim
        self.num_heads_q, self.num_heads_kv, self.head_dim = config.num_heads_q, config.num_heads_kv, D
        self.attend = ATTENTION[kernel]
        self.q_size, self.kv_size = self.num_heads_q * D, self.num_heads_kv * D
        self.pre_norm = RMSNorm(hidden, num_modality)
        self.linear_g = QuackGroupedGemm(hidden, self.num_heads_q, num_modality, dtype=torch.float32)
        self.linear_qkv = QuackGroupedGemm(hidden, self.q_size + 2 * self.kv_size, num_modality)
        self.linear_proj = QuackGroupedGemm(self.q_size, hidden, num_modality)
        self.sinks = nn.Parameter(torch.empty(self.num_heads_q, dtype=torch.float32))
        self.q_norm = RMSNorm(D, num_modality, out_dtype=torch.float32)
        self.k_norm = RMSNorm(D, num_modality, out_dtype=torch.float32)

    def _qkv(
        self, inputs: Callable[[slice], torch.Tensor], n: int, rope: torch.Tensor, ctx: ForwardContext
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The output gate's logits [rows, H] in the modality order; q [rows, H, D], k and v [rows, G, D] in the sequence
        order, split by rank (:func:`parallel.by_rank`)."""
        H, G, D, w = self.num_heads_q, self.num_heads_kv, self.head_dim, self.linear_qkv.weight
        g = w.new_empty(n, H, dtype=torch.float32)
        q, k, v = (parallel.by_rank(n, heads, D, like=w) for heads in (H, G, G))
        for rows in row_chunks(n):
            sizes, place = ctx.sizes_of(rows), ctx.perm[rows]
            y = self.pre_norm(inputs(rows), sizes)
            g[rows] = self.linear_g(y.float(), sizes)
            qs, ks, vs = self.linear_qkv(y, sizes).split([self.q_size, self.kv_size, self.kv_size], dim=1)
            # Norms run in the modality order, RoPE and attention in the sequence order.
            q[:, place] = parallel.split_heads(apply_rope(self.q_norm(qs.reshape(-1, H, D), sizes), rope[place]))
            k[:, place] = parallel.split_heads(apply_rope(self.k_norm(ks.reshape(-1, G, D), sizes), rope[place]))
            v[:, place] = parallel.split_heads(vs.reshape(-1, G, D))
        return g, q, k, v

    def forward(
        self, inputs: Callable[[slice], torch.Tensor], n: int, rope: torch.Tensor, ctx: ForwardContext
    ) -> torch.Tensor:
        """inputs(rows): [rows, hidden], asked for once for each of the :func:`row_chunks` of the ``n`` rows, in order."""
        g, *qkv = self._qkv(inputs, n, rope, ctx)
        for i in range(3):
            qkv[i] = parallel.seq_to_head_(qkv[i])
        sinks = self.sinks.chunk(parallel.world_size(), dim=-1)[parallel.rank()]
        out = parallel.head_to_seq_(self.attend(qkv, sinks, ctx.valid))
        qkv.clear()

        def project(rows: slice) -> torch.Tensor:
            gated = parallel.merge_heads(out[:, ctx.perm[rows]]).float() * torch.sigmoid(g[rows])[..., None]
            return self.linear_proj(gated.flatten(1).bfloat16(), ctx.sizes_of(rows))

        return by_rows(project, n)


# ---------------------------------------------------------------------------
# MLPs
# ---------------------------------------------------------------------------


class MLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int, num_modality: int) -> None:
        super().__init__()
        self.pre_norm = RMSNorm(hidden, num_modality)
        self.gate_up_proj = QuackGroupedGemm(hidden, 2 * intermediate, num_modality)
        self.down_proj = QuackGroupedGemm(intermediate, hidden, num_modality)

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        def mlp(rows: slice) -> torch.Tensor:
            sizes = ctx.sizes_of(rows)
            y = self.pre_norm(x[rows], sizes)
            return self.down_proj(swiglu7(self.gate_up_proj(y, sizes)).to(y.dtype), sizes)

        return by_rows(mlp, x.shape[0])


class MultiHeadMoE(nn.Module):
    """Routed experts: the input [rows, hidden] is split into ``num_heads`` heads of ``d_head`` features; each head
    picks ``top_k`` of its own ``num_experts`` experts by a sigmoid router (an expert bias steers the choice, not the
    weights) and sums their SwiGLU outputs.

    Expert parallel: the heads, padded with zero heads to a multiple of the world size, are split over the ranks; the
    router holds every head, the expert weights only this rank's heads."""

    def __init__(self, hidden: int, config: MoEConfig, kernels: str = "sglang") -> None:
        super().__init__()
        self.kernels = kernels
        ws, r = parallel.world_size(), parallel.rank()
        if hidden % config.num_heads:
            raise ValueError(f"MoE hidden {hidden} does not split into {config.num_heads} heads")
        self.num_heads, self.num_experts, self.top_k = config.num_heads, config.num_experts, config.top_k
        self.route_scale = config.route_scale
        self.d_head, self.d_expert = hidden // config.num_heads, config.expert_intermediate_size
        self.padded_heads = math.ceil(self.num_heads / ws) * ws
        self.local_heads = self.padded_heads // ws
        self.head_start = r * self.local_heads

        E, lE, d, f = self.num_experts, self.local_heads * self.num_experts, self.d_head, self.d_expert
        self.router = nn.Module()
        self.router.weight = nn.Parameter(torch.empty(self.padded_heads * E, d, dtype=torch.float32))
        self.router.register_buffer("expert_bias", torch.zeros(self.padded_heads * E, dtype=torch.float32))
        # Per expert: gate rows, then up rows in the checkpoint; :meth:`interleave_gate_up_` (run once after loading)
        # interleaves them for the fused SwiGLU epilogue. INT4 experts are no parameters: ``stream_experts``, set by the
        # loader, gives this rank's heads' (gate / up, down) weights at every forward.
        self.int4 = config.expert_weights == "int4"
        self.W_gate_up = None if self.int4 else nn.Parameter(torch.empty(lE, 2 * f, d, dtype=torch.bfloat16))
        self.W_down = None if self.int4 else nn.Parameter(torch.empty(lE, d, f, dtype=torch.bfloat16))
        self.gate_up_interleaved = False
        self.stream_experts: Optional[Callable[[], Iterator]] = None

    @torch.no_grad()
    def interleave_gate_up_(self) -> None:
        """Reorder every expert's W_gate_up rows from [gate | up] to g0, u0, g1, u1, ... in place, one expert at a time."""
        if self.gate_up_interleaved:
            return
        for w in self.W_gate_up:
            w.copy_(interleave_gate_up(w))
        self.gate_up_interleaved = True

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x [S, lH, d] -> per local head the top-k (probs, expert ids), each [lH, S, top_k]."""
        lH, E = self.local_heads, self.num_experts
        rows = slice(self.head_start * E, (self.head_start + lH) * E)
        gate = self.router.weight[rows].view(lH, E, self.d_head).float()
        scores = torch.sigmoid(torch.einsum("shd,hed->hse", x.float(), gate))
        biased = scores + self.router.expert_bias[rows].view(lH, 1, E)
        ids = biased.topk(self.top_k, dim=-1).indices
        probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * self.route_scale
        return probs, ids

    # Routed rows per pair of grouped GEMMs: bounds the [rows, 2f] / [rows, f] intermediates.
    MAX_CHUNK_ROWS = 1 << 19

    def _experts(self, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Weighted sum of every token's routed experts, on Quack grouped GEMMs over the (head, token, slot) rows
        sorted by local expert: gate / up with a fused clamped SwiGLU (rows gathered in the GEMM), then down. The
        experts run in fixed-size chunks (stable kernel shapes, bounded memory); one host sync for the chunk bounds."""
        if not self.gate_up_interleaved:
            raise RuntimeError("call interleave_gate_up_() after loading the expert weights")
        S, lH, d = x.shape
        E, k, f = self.num_experts, self.top_k, self.d_expert
        nh = max(0, min(lH, self.num_heads - self.head_start))  # local heads that are not padding
        out = torch.zeros(S * lH, d, dtype=torch.float32, device=x.device)
        if nh == 0:
            return out.view(S, lH, d).to(x.dtype)

        lE = nh * E
        expert = (ids[:nh] + (torch.arange(nh, device=x.device) * E).view(nh, 1, 1)).flatten()
        order = torch.argsort(expert, stable=True)
        head, token = order // (S * k), order % (S * k) // k
        rows = (token * lH + head).to(torch.int32)  # rows of x.view(S * lH, d)
        weights = probs[:nh].flatten()[order]
        cu = torch.zeros(lE + 1, dtype=torch.int32, device=x.device)
        cu[1:] = torch.bincount(expert, minlength=lE).cumsum(0)

        G = lE  # experts per chunk: halve while the expected rows exceed MAX_CHUNK_ROWS
        while G % 2 == 0 and nh * S * k * G > self.MAX_CHUNK_ROWS * lE:
            G //= 2
        bounds = cu[::G].tolist()
        x_rows = x.reshape(S * lH, d)
        for c in range(lE // G):
            r0, r1 = bounds[c], bounds[c + 1]
            if r0 == r1:
                continue
            experts = slice(c * G, (c + 1) * G)
            cu_chunk = cu[c * G : (c + 1) * G + 1] - r0
            idx = rows[r0:r1].clone()  # A_idx must be 16-byte aligned
            hidden = x.new_empty(r1 - r0, f)
            _swiglu7_epilogue(
                x_rows, self.W_gate_up[experts].transpose(1, 2), out={"postact": hidden}, store_d=False,
                tuned=False, cu_seqlens_m=cu_chunk, A_idx=idx,
            )
            y = quack_gemm(hidden, self.W_down[experts].transpose(1, 2), cu_seqlens_m=cu_chunk, tuned=False)
            # out.index_add_(0, idx.long(), y.float() * weights[r0:r1, None])
            # determinitic version of index_add_
            out.index_put_((idx.long(),), y.float() * weights[r0:r1, None], accumulate=True)
        return out.view(S, lH, d).to(x.dtype)

    def _logits(self, x: torch.Tensor, heads: slice) -> torch.Tensor:
        """x [S, h, d], the rows of the local ``heads`` -> the router's [h, S, E] fp32 logits."""
        E, first = self.num_experts, self.head_start
        gate = self.router.weight[(first + heads.start) * E : (first + heads.stop) * E].view(-1, E, self.d_head)
        return torch.bmm(x.transpose(0, 1).float(), gate.transpose(1, 2))

    def _bias(self, heads: slice) -> torch.Tensor:
        E, first = self.num_experts, self.head_start
        return self.router.expert_bias[(first + heads.start) * E : (first + heads.stop) * E].view(-1, E)

    def _int4_experts(self, x: torch.Tensor) -> torch.Tensor:
        """:meth:`_sglang_experts` on the streamed INT4 weights (:mod:`inference.model.experts_int4`), in the memory of
        ``x``. A head's weights are unpacked once, for all of its rows, which run some at a time."""
        import inference.third_party  # noqa: F401
        from sglang.kernels.ops.diffusion.routing.magi2_route_triton import magi2_route_post_exact

        stream = self.stream_experts()
        try:
            for h, weights in enumerate(stream):
                head, weights = slice(h, h + 1), experts_int4.unpack(*weights, self.num_experts)
                for part in x.split(experts_int4.chunk_rows(x.device)):
                    ids, probs, ranks, counts = magi2_route_post_exact(
                        self._logits(part[:, head], head), self._bias(head), self.top_k, self.route_scale, True, 1e-12
                    )
                    experts_int4.experts(part[:, h], ids[0], probs[0], ranks[0], counts[0], weights, part[:, h])
        finally:
            stream.close()  # hands their memory back
        return x

    def _sglang_experts(self, x: torch.Tensor) -> torch.Tensor:
        """:meth:`_route` and :meth:`_experts` on SGLang's kernels (Triton / Gluon), one local head at a time: the same
        experts and arithmetic, but a row adds its experts up in the order of their numbers, not of their scores."""
        if not self.gate_up_interleaved:
            raise RuntimeError("call interleave_gate_up_() after loading the expert weights")
        import inference.third_party  # noqa: F401
        from sglang.kernels.ops.diffusion.gemm.magi2_moe_triton import magi2_moe_bf16_ranked
        from sglang.kernels.ops.diffusion.routing.magi2_route_triton import magi2_route_post_exact

        E, lH = self.num_experts, x.shape[1]
        nh = max(0, min(lH, self.num_heads - self.head_start))  # local heads that are not padding
        out = torch.zeros_like(x) if nh < lH else torch.empty_like(x)
        if nh == 0:
            return out
        heads = slice(0, nh)
        logits = self._logits(x[:, heads], heads)
        ids, probs, ranks, counts = magi2_route_post_exact(
            logits, self._bias(heads), self.top_k, self.route_scale, True, 1e-12
        )
        del logits
        for h in range(nh):
            own = slice(h * E, (h + 1) * E)
            magi2_moe_bf16_ranked(
                x[:, h], ids[h], ranks[h], counts[h], probs[h], self.W_gate_up[own], self.W_down[own], 1.702, 7.0,
                round_gu_bf16=True, out=out[:, h], base_mode=True,
            )
        return out

    def split(self, x: torch.Tensor, out: Optional[torch.Tensor], rows: slice, n: int) -> torch.Tensor:
        """Put ``rows`` of the ``n`` rows of input, x [rows, hidden], into the memory :meth:`forward` takes."""
        if out is None:
            out = parallel.by_rank(n, self.padded_heads, self.d_head, like=x)
        heads = x.view(-1, self.num_heads, self.d_head)
        if self.padded_heads > self.num_heads:
            heads = F.pad(heads, (0, 0, 0, self.padded_heads - self.num_heads))
        out[:, rows] = parallel.split_heads(heads)
        return out

    def merge(self, x: torch.Tensor, rows: slice) -> torch.Tensor:
        """``rows`` of what :meth:`forward` returned, [rows, hidden]."""
        return parallel.merge_heads(x[:, rows])[:, : self.num_heads].flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x as :meth:`split` gives it; the result, for :meth:`merge`, with INT4 experts in the same memory."""
        heads = parallel.seq_to_head_(x)
        if self.int4:
            out = self._int4_experts(heads)
        elif self.kernels == "sglang":
            out = self._sglang_experts(heads)
        else:
            out = self._experts(heads, *self._route(heads))
        return parallel.head_to_seq_(out)


class MoELayer(nn.Module):
    """Routed experts (between ``split_linear`` and ``merge_linear``) plus a shared expert and a per-modality shared
    expert."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden, moe = config.hidden_size, config.moe_config
        mid = moe.split_merge_intermediate_size or hidden
        self.pre_norm = RMSNorm(hidden, NUM_MODALITY)
        self.split_linear = QuackGroupedGemm(hidden, mid)
        self.merge_linear = QuackGroupedGemm(mid, hidden)
        self.moe_mlp = MultiHeadMoE(mid, moe, config.expert_kernels)
        shared, specific = moe.shared_expert_intermediate_size, moe.modality_specific_expert_intermediate_size
        self.shared_gate_up_proj = QuackGroupedGemm(hidden, 2 * shared)
        self.shared_down_proj = QuackGroupedGemm(shared, hidden)
        self.modality_gate_up_proj = QuackGroupedGemm(hidden, 2 * specific, NUM_MODALITY)
        self.modality_down_proj = QuackGroupedGemm(specific, hidden, NUM_MODALITY)

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        """The result takes the place of ``x``."""
        n, routed = x.shape[0], None
        # The experts take all rows at once: streamed weights are unpacked for every pass over them.
        for rows in row_chunks(n):
            routed = self.moe_mlp.split(self.split_linear(self.pre_norm(x[rows], ctx.sizes_of(rows))), routed, rows, n)
        routed = self.moe_mlp(routed)

        def merge(rows: slice) -> torch.Tensor:
            sizes = ctx.sizes_of(rows)
            y = self.pre_norm(x[rows], sizes)
            shared = self.shared_down_proj(swiglu7(self.shared_gate_up_proj(y)).to(y.dtype))
            specific = swiglu7(self.modality_gate_up_proj(y, sizes)).to(y.dtype)
            return self.merge_linear(self.moe_mlp.merge(routed, rows)) + (shared + self.modality_down_proj(specific, sizes))

        for rows in row_chunks(n):
            x[rows] = merge(rows)
        return x


# ---------------------------------------------------------------------------
# Layer
# ---------------------------------------------------------------------------


def _tf32_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x @ w.T on fp32 operands, as :class:`QuackGroupedGemm` runs it (TF32)."""
    if _no_quack_tf32(x):
        with _tf32():
            return F.linear(x, w)
    return quack_gemm(x, w.t(), tuned=False)


class HyperConnection(nn.Module):
    """mHC around one branch: the ``n`` residual streams are mixed into the branch input (pre), and the branch output
    is spread back over them while the streams mix (post, res). One fp32 linear of the RMS-normalized streams gives
    the pre [n], post [n] and res [n * n] logits; res becomes a doubly stochastic mixing matrix by Sinkhorn."""

    SINKHORN_ITERS = 20
    EPS = 1e-12

    def __init__(self, n: int, c: int, num_modality: int) -> None:
        super().__init__()
        self.n = n
        self.proj = QuackGroupedGemm(n * c, 2 * n + n * n, num_modality, dtype=torch.float32)
        self.bias = nn.Parameter(torch.empty(2 * n + n * n, dtype=torch.float32))
        self.register_buffer("scale", torch.ones(3, dtype=torch.float32), persistent=False)

    def reset_buffers(self) -> None:
        self.scale.fill_(1.0)

    def pre_rows(self, s: torch.Tensor, rows: slice, ctx: ForwardContext) -> tuple[torch.Tensor, ...]:
        """:meth:`pre` of some of the rows."""
        return tile_pre(s[rows], self.proj.weight, ctx.sizes_of(rows), self.bias, self.scale, gemm=_tf32_gemm)

    def pre(self, s: torch.Tensor, ctx: ForwardContext) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Streams s [T, n, c] -> (h_post [T, n], h_res [T, n, n], branch input [T, c]), all in s's dtype."""
        parts = [self.pre_rows(s, rows, ctx) for rows in row_chunks(s.shape[0])]
        return parts[0] if len(parts) == 1 else tuple(torch.cat(part) for part in zip(*parts))
        T, n = s.shape[0], self.n
        x = rms_norm(s.flatten(1), None, [], 1e-6, torch.float32)
        h = self.proj(x, ctx.sizes) + self.bias
        pre, post, res = h.split([n, n, n * n], dim=-1)
        m = torch.softmax(res.view(T, n, n), dim=-1) + self.EPS
        for _ in range(self.SINKHORN_ITERS):
            m = m / (m.sum(dim=-2, keepdim=True) + self.EPS)
            m = m / (m.sum(dim=-1, keepdim=True) + self.EPS)
        mixed = torch.einsum("tn,tnc->tc", torch.sigmoid(pre).to(s.dtype).float(), s.float())
        return (2 * torch.sigmoid(post)).to(s.dtype), m.to(s.dtype), mixed.to(s.dtype)

    @staticmethod
    def post(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        """The next streams; in the memory of ``s`` if there are several :func:`row_chunks`."""
        chunks = row_chunks(s.shape[0])
        if len(chunks) == 1:
            return tile_post(s, out, h_post, h_res)
        for rows in chunks:
            s[rows] = tile_post(s[rows], out[rows], h_post[rows], h_res[rows])
        return s
        spread = torch.einsum("tn,tc->tnc", h_post.float(), out.float())
        return (torch.einsum("tij,tjc->tic", h_res.float(), s.float()) + spread).to(s.dtype)


class TransformerLayer(nn.Module):
    """Attention and MLP, each wrapped by a :class:`HyperConnection`."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        num_modality = NUM_MODALITY if layer_idx in config.mm_layers else 1
        n, c = config.mhc_config.num_stream, config.hidden_size
        self.n = n
        # MXFP8 attention, except bf16 in the first and last layers.
        inner = 0 < layer_idx < config.num_layers - 1
        self.attention = Attention(config, num_modality, kernel=config.mxfp8_attention if inner else "bf16")
        if layer_idx in config.moe_config.moe_layers:
            self.mlp = MoELayer(config)
        else:
            self.mlp = MLP(c, config.intermediate_size, num_modality)
        self.mhc_attn = HyperConnection(n, c, num_modality)
        self.mhc_mlp = HyperConnection(n, c, num_modality)

    def forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        s = x.view(x.shape[0], self.n, -1)
        mixes = []

        def inputs(rows: slice) -> torch.Tensor:
            *mix, inp = self.mhc_attn.pre_rows(s, rows, ctx)
            mixes.append(mix)
            return inp

        out = self.attention(inputs, s.shape[0], rope, ctx)
        s = HyperConnection.post(s, out, *(torch.cat(mix) for mix in zip(*mixes)))
        del out
        h_post, h_res, inp = self.mhc_mlp.pre(s, ctx)
        s = HyperConnection.post(s, self.mlp(inp, ctx), h_post, h_res)
        return s.reshape(x.shape[0], -1)


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------


def _freq_bands(num_bands: int) -> torch.Tensor:
    exponent = torch.arange(0, num_bands, dtype=torch.int64).to(torch.float32) / num_bands
    return 1.0 / (10000.0**exponent)


class FourierRope(nn.Module):
    """[sin | cos] RoPE features of every row's coordinates.

    3-axis coords [L, 9]: (t, h, w, T, H, W, ref_T, ref_H, ref_W); 4-axis (multimodal) coords [L, 10] put a text-order
    position first. h and w are centred on the grid and every axis is rescaled from the grid size (T, H, W) to the
    reference size; the text position is used raw."""

    def __init__(self, head_dim: int, multimodal: bool) -> None:
        super().__init__()
        self.head_dim, self.multimodal = head_dim, multimodal
        self.register_buffer("bands", _freq_bands(head_dim // 8), persistent=False)

    def reset_buffers(self) -> None:
        self.bands = _freq_bands(self.head_dim // 8).to(self.bands.device)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        first = 1 if self.multimodal else 0
        thw, sizes, refs = coords[:, first : first + 3], coords[:, first + 3 : first + 6], coords[:, first + 6 : first + 9]
        scales = (refs - 1) / (sizes - 1)
        scales[(refs == 1) & (sizes == 1)] = 1
        centers = (sizes - 1) / 2
        centers[:, 0] = 0
        pos = (thw - centers) * scales
        if self.multimodal:
            pos = torch.cat([coords[:, :1], pos], dim=-1)
        proj = pos.unsqueeze(-1) * self.bands
        return torch.cat([proj.sin(), proj.cos()], dim=1).flatten(1)


class PreAdapter(nn.Module):
    """Embeds every row by its modality into the ``num_stream * hidden`` wide residual (fp32 projections)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.width = config.hidden_size * config.mhc_config.num_stream
        self.text_in_channels = config.text_in_channels
        self.video_embedder = nn.Linear(config.video_in_channels, self.width, dtype=torch.float32)
        self.text_embedder = nn.Linear(config.text_in_channels, self.width, dtype=torch.float32)
        self.audio_embedder = nn.Linear(config.audio_in_channels, self.width, dtype=torch.float32)
        self.rope = FourierRope(config.hidden_size // config.num_heads_q, config.use_multimodal_rope)

    def forward(self, x: torch.Tensor, text: torch.Tensor, modality: torch.Tensor, place: torch.Tensor) -> torch.Tensor:
        """x [L, C] latent rows, text [n, text_in_channels] the features of the n TEXT rows in row order. Row i goes to row
        ``place[i]`` of the result."""
        out = torch.zeros(x.shape[0], self.width, dtype=torch.bfloat16, device=x.device)
        out[place[modality == TEXT]] = self.text_embedder(text.float()).to(out.dtype)
        for m, linear in ((AUDIO, self.audio_embedder), (VIDEO, self.video_embedder)):
            rows = (modality == m).nonzero().flatten()
            for part in row_chunks(rows.shape[0]):
                out[place[rows[part]]] = linear(x[rows[part], : linear.in_features].float()).to(out.dtype)
        return out


class PostAdapter(nn.Module):
    """RMS-normalized video and audio rows through their final linears; other rows output zeros."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        width = config.hidden_size * config.mhc_config.num_stream
        self.out_dim = max(config.video_in_channels, config.audio_in_channels)
        self.final_linear_video = nn.Linear(width, config.video_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(width, config.audio_in_channels, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor, modality: torch.Tensor, place: torch.Tensor) -> torch.Tensor:
        """Row i of the result is of row ``place[i]`` of ``x``."""
        out = torch.zeros(x.shape[0], self.out_dim, dtype=torch.float32, device=x.device)
        for m, linear in ((VIDEO, self.final_linear_video), (AUDIO, self.final_linear_audio)):
            rows = (modality == m).nonzero().flatten()
            for part in row_chunks(rows.shape[0]):
                y = F.linear(rms_norm(x[place[rows[part]]], None, [], 1e-6, torch.float32), linear.weight.float())
                out[rows[part], : linear.out_features] = y
        return out


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class _Block(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList([TransformerLayer(config, i) for i in range(config.num_layers)])


class Magi2Transformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.num_heads_kv % parallel.world_size():
            raise ValueError(
                f"attention splits its {config.num_heads_kv} key / value heads over the ranks: run on a number of "
                f"GPUs that divides {config.num_heads_kv}, not {parallel.world_size()}"
            )
        _check_kernels(config)
        self.config = config
        self.pre_adapter = PreAdapter(config)
        self.post_adapter = PostAdapter(config)
        self.block = _Block(config)
        self.streamer = None  # the ExpertStreamer that feeds the MoE layers, when offloading
        self.layer_streamer = None  # the LayerStreamer of the layers' other weights, if they do not stay on the GPU

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        time_features: torch.Tensor,
        valid: int,
    ) -> torch.Tensor:
        """One denoising forward on the whole sequence (the same on every rank): x [L, 64] fp32 video / audio latent
        rows (zeros elsewhere), text [n, text_in_channels] the features of the n TEXT rows in row order (zeros for
        padding), coords [L, 9 or 10], modality [L], time_features [L, time_channel_dim] written over the first
        channels of the embedding; the first ``valid`` rows are tokens, the rest padding. Returns [L, 64] fp32 (video
        rows use the first ``video_in_channels``)."""
        start, end = parallel.row_range(x.shape[0])
        is_text = modality == TEXT
        text = text[int(is_text[:start].sum()) : int(is_text[:end].sum())]
        x, coords, modality, time_features = (t[start:end] for t in (x, coords, modality, time_features))
        rope = self.pre_adapter.rope(coords)
        ctx = ForwardContext(modality, valid)
        hidden = self.pre_adapter(x, text, modality, ctx.inv_perm)
        hidden[:, : time_features.shape[-1]] = time_features[ctx.perm].to(hidden.dtype)
        for i, layer in enumerate(self.block.layers):
            if self.layer_streamer is not None:
                self.layer_streamer.use(i)
            hidden = layer(hidden, rope, ctx)
        return parallel.gather_rows(self.post_adapter(hidden, modality, ctx.inv_perm))

    def reset_buffers(self) -> None:
        """Recompute the non-persistent buffers (after building on the meta device)."""
        self.pre_adapter.rope.reset_buffers()
        for module in self.modules():
            if isinstance(module, HyperConnection):
                module.reset_buffers()
