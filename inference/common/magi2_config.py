# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""MAGI-2 configuration: the model architecture, the token layout and the sampling settings."""

import json
import math
import os
from pathlib import Path
from typing import Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CKPT_ROOT_ENV = "MAGI2_CKPT_ROOT"
_REPO_ROOT = Path(__file__).resolve().parents[2]


def ckpt_root() -> str:
    """Directory holding the downloaded weights: ``$MAGI2_CKPT_ROOT``, or ``<repo>/ckpt``."""
    return os.environ.get(CKPT_ROOT_ENV) or str(_REPO_ROOT / "ckpt")


def expand_ckpt_path(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    return os.path.expanduser(os.path.expandvars(value.replace("${" + CKPT_ROOT_ENV + "}", ckpt_root())))


class _PathsModel(BaseModel):
    """Expands ``${MAGI2_CKPT_ROOT}`` in every field whose name ends with ``_path``."""

    @model_validator(mode="after")
    def _expand_paths(self):
        for name in type(self).model_fields:
            if name.endswith("_path"):
                object.__setattr__(self, name, expand_ckpt_path(getattr(self, name)))
        return self


# --------------------------------------------------------------------------
# Architecture
# --------------------------------------------------------------------------


class MHCConfig(BaseModel):
    """Manifold-constrained hyper-connections: ``num_stream`` residual streams mixed around every branch."""

    num_stream: int = 4


class MoEConfig(BaseModel):
    """Multi-head MoE: the hidden is split into ``num_heads`` heads, each routed to ``top_k`` of its own
    ``num_experts`` experts."""

    num_experts: int = 256
    top_k: int = 8
    route_scale: float = 5.16
    num_heads: int = 16
    moe_layers: list[int] = Field(default_factory=lambda: list(range(2, 38)))
    expert_intermediate_size: int = 2048
    shared_expert_intermediate_size: int = 2048
    modality_specific_expert_intermediate_size: int = 2048
    # Width the hidden is projected to before the routed experts; None keeps hidden_size.
    split_merge_intermediate_size: Optional[int] = None
    # How the routed experts are stored: bf16, or INT4 (RadixArk/MAGI-2-INT4), which runs in MXFP8 on Blackwell and in FP8
    # on Hopper, and needs evaluation_config.offload.
    expert_weights: Literal["bf16", "int4"] = "bf16"


class ModelConfig(BaseModel):
    num_layers: int = 40
    hidden_size: int = 6144
    head_dim: int = 128
    num_heads_q: int = 64
    num_heads_kv: int = 8
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    # Width of the dense SwiGLU MLPs (the layers not in moe_config.moe_layers).
    intermediate_size: int = 16384
    # Layers whose norms and projections have one weight per modality (video, audio, text).
    mm_layers: list[int] = Field(default_factory=lambda: [0, 1, 38, 39])
    # Positions carry a fourth, text-order axis next to (t, h, w).
    use_multimodal_rope: bool = True
    # Kernels of the quantized attention (every layer but the first and the last): cuDNN's MXFP8 ones, or NVIDIA's
    # DeCo-Attention, which adds the first-order quantization error of the scores back. deco: Q and K as MXFP8, V as FP8
    # (data-center GPUs only). deco_nvfp4: Q and K as NVFP4, V as FP8. deco_nvfp4_nvfp4: all as NVFP4 (RTX PRO 6000 only).
    # cuDNN's and DeCo's formats need Blackwell. sage: SageAttention2's kernel for Hopper (H100), Q and K as INT8, P and V as
    # FP8 (wheels/sageattention-2.2.0+sm90). bf16: FlashAttention-4, on any GPU.
    mxfp8_attention: Literal["deco", "deco_nvfp4", "deco_nvfp4_nvfp4", "cudnn", "sage", "bf16"] = "deco"
    # Kernels of the routed experts: SGLang's fused routing and grouped GEMMs, or Quack's grouped GEMMs.
    expert_kernels: Literal["sglang", "quack"] = "sglang"
    mhc_config: MHCConfig = Field(default_factory=MHCConfig)
    moe_config: MoEConfig = Field(default_factory=MoEConfig)

    @model_validator(mode="after")
    def _check_heads(self):
        if self.num_heads_q % self.num_heads_kv:
            raise ValueError(f"num_heads_q ({self.num_heads_q}) must be a multiple of num_heads_kv ({self.num_heads_kv})")
        if self.moe_config.expert_weights == "int4" and self.expert_kernels != "sglang":
            raise ValueError("INT4 experts are routed by SGLang's kernels: set expert_kernels to sglang")
        return self


# --------------------------------------------------------------------------
# Data layout
# --------------------------------------------------------------------------


class DataProxyConfig(BaseModel):
    # Width of the sinusoidal diffusion-time features written into the first channels of every token.
    time_channel_dim: int = 64
    audio_latent_fps: float = 44100 / 1024
    # RoPE time units per second of the shared video / audio time axis.
    time_pos_fps: float = 5.0


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------


class StepCacheConfig(BaseModel):
    """Denoising steps to skip (:mod:`inference.pipeline.step_cache`), counted from 0, and how far each one goes on along
    the last change of the velocity. The numbers belong to one schedule: fit them again for another step count or shift."""

    steps: Tuple[int, ...] = Field(min_length=1)
    video_ahead: Tuple[float, ...]
    audio_ahead: Tuple[float, ...]

    @model_validator(mode="after")
    def _check(self):
        if self.steps[0] < 1 or any(a >= b for a, b in zip(self.steps, self.steps[1:])):
            raise ValueError("step_cache.steps must rise, and the first step of a clip has to run")
        if not len(self.steps) == len(self.video_ahead) == len(self.audio_ahead):
            raise ValueError("step_cache needs one video_ahead and one audio_ahead for every step")
        return self


class OffloadConfig(BaseModel):
    """Running with the experts in host memory, streamed to the GPUs (:mod:`inference.infra.offload`). A slot holds one
    rank's experts of one layer, 7.05 GB over the number of GPUs."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    # Slots on each GPU. gpu_ring of them stream the layers that do not stay there. None: the ring, and room for 1 layer to
    # stay on a single GPU or 5 on each of several, fewer if the request leaves no room for them.
    gpu_layers: Optional[int] = Field(None, ge=1)
    gpu_ring: int = Field(2, ge=1)
    io_threads: int = Field(8, ge=1)
    # Read past the page cache. Without it, a second start is as fast as the host's memory, if that holds the checkpoint
    # twice.
    direct_io: bool = False


class EvaluationConfig(_PathsModel):
    vae_stride: Tuple[int, int, int] = (4, 16, 16)
    z_dim: int = 48

    # Euler on the shifted schedule, no classifier-free guidance.
    num_inference_steps: int = 16
    shift: float = 7.0
    audio_shift: float = 3.0
    # None: every step runs.
    step_cache: Optional[StepCacheConfig] = None
    data_proxy_config: DataProxyConfig = Field(default_factory=DataProxyConfig)

    # Request defaults.
    seed: int = 42

    # "wan": the Wan2.2 VAE's own decoder; "turbo": the distilled Turbo-VAED decoder, loaded only when chosen.
    video_decoder: Literal["turbo", "wan"] = "wan"

    offload: OffloadConfig = Field(default_factory=OffloadConfig)

    model_path: str = "${MAGI2_CKPT_ROOT}/base"
    vae_model_path: str = "${MAGI2_CKPT_ROOT}/vae/Wan2.2_VAE.pth"
    turbo_vae_model_path: str = "${MAGI2_CKPT_ROOT}/turbo_vae"
    audio_vae_model_path: str = "${MAGI2_CKPT_ROOT}/ear_vae"
    # Per-channel mean / std of the audio latents the transformer works in.
    audio_latent_stats_path: str = "${MAGI2_CKPT_ROOT}/base/audio_latent_stats.safetensors"
    txt_model_path: str = "${MAGI2_CKPT_ROOT}/text_encoder"

    @field_validator("shift", "audio_shift")
    @classmethod
    def _positive_shift(cls, value: float, info):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{info.field_name} must be a positive finite number, got {value}")
        return value

    @model_validator(mode="after")
    def _check_step_cache(self):
        if self.step_cache is not None and self.step_cache.steps[-1] >= self.num_inference_steps:
            raise ValueError(f"step_cache skips step {self.step_cache.steps[-1]} of {self.num_inference_steps} (from 0)")
        return self


class Magi2Config(BaseModel):
    arch_config: ModelConfig = Field(default_factory=ModelConfig)
    evaluation_config: EvaluationConfig = Field(default_factory=EvaluationConfig)

    @model_validator(mode="after")
    def _check_offload(self):
        if self.evaluation_config.offload.enabled != (self.arch_config.moe_config.expert_weights == "int4"):
            raise ValueError("offload.enabled and moe_config.expert_weights int4 go together")
        return self


def load_config(config_path: str) -> Magi2Config:
    with Path(config_path).open() as f:
        return Magi2Config(**json.load(f))
