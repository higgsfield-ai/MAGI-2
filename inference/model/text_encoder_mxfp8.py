# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""MXFP8 weights for the Qwen3.5-27B text encoder.

The large projections of the decoder layers are stored as E4M3 with one UE8M0 (power-of-two) scale per 32 inputs, and
run as MXFP8 GEMMs: the activations are quantized the same way on the fly, the output is bf16. Everything else (vision
tower, embeddings, norms, convolutions, the small ``in_proj_a`` / ``in_proj_b`` gates) stays bf16.

Convert a checkpoint once; :class:`inference.model.text_encoder.JointTextEncoder` recognizes the result:

    python -m inference.model.text_encoder_mxfp8 ckpt/text_encoder ckpt/text_encoder_mxfp8

``lm_head`` and the ``mtp`` layers, which the encoder never loads, are left out.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from quack.blockscaled.operand import MXFP8_E4M3, BlockScaledOperand
from quack.blockscaled.quantize import pack_scale_2d_to_blocked_contig, quantize_mx
from quack.gemm_interface import gemm as quack_gemm
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from inference.model import quack_sm120

quack_sm120.apply()

QUANT_METHOD = "mxfp8"
INDEX_FILE = "model.safetensors.index.json"
_PREFIX = "model."
_QUANTIZED = re.compile(
    r"language_model\.layers\.\d+\."
    r"(mlp\.(gate|up|down)_proj|self_attn\.[qkvo]_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))"
)


def _quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x [M, K] -> (E4M3 [M, K], UE8M0 scales in the GEMM's 128 x 4 blocked layout)."""
    data, scale = quantize_mx(x, MXFP8_E4M3.name)
    return data, pack_scale_2d_to_blocked_contig(scale).squeeze(0)


_quantize_rows = torch.compile(_quantize, dynamic=True)


class Mxfp8Linear(nn.Module):
    """A bias-free linear with MXFP8 weights and activations; bf16 in, bf16 out."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn))
        blocks = (-(-out_features // 128), -(-in_features // 128), 32, 4, 4)
        self.register_buffer("weight_scale", torch.empty(blocks, dtype=torch.float8_e8m0fnu))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = BlockScaledOperand(*_quantize_rows(x.reshape(-1, self.in_features).contiguous()), MXFP8_E4M3)
        w = BlockScaledOperand(self.weight, self.weight_scale, MXFP8_E4M3)
        return quack_gemm(a, w.mT, out_dtype=torch.bfloat16, tuned=False).view(*x.shape[:-1], self.out_features)


def is_mxfp8(model_path: str) -> bool:
    config = json.loads((Path(model_path) / "config.json").read_text())
    return config.get("quantization_config", {}).get("quant_method") == QUANT_METHOD


def load(model_path: str, device_map: dict[str, int]) -> nn.Module:
    """The ``Qwen3_5Model`` of a converted checkpoint, spread over the GPUs by ``device_map``."""
    from accelerate import dispatch_model
    from transformers import AutoConfig, Qwen3_5Model

    if torch.cuda.get_device_capability()[0] < 10:
        raise ValueError(
            f"{model_path} holds MXFP8 weights, which {torch.cuda.get_device_name()} cannot run: point "
            "evaluation_config.txt_model_path to the bf16 text encoder"
        )
    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    del config.quantization_config
    with torch.device("meta"):
        model = Qwen3_5Model._from_config(config, dtype=torch.bfloat16, attn_implementation="sdpa")
        for name, module in list(model.named_modules()):
            if _QUANTIZED.fullmatch(name):
                model.set_submodule(name, Mxfp8Linear(module.in_features, module.out_features))

    index = json.loads((Path(model_path) / INDEX_FILE).read_text())["weight_map"]
    state = {}
    for shard in sorted(set(index.values())):
        with safe_open(Path(model_path) / shard, framework="pt") as f:
            state.update({name.removeprefix(_PREFIX): f.get_tensor(name) for name in f.keys()})
    for name, target in model.state_dict().items():
        if name in state and target.dtype == torch.bfloat16:
            state[name] = state[name].to(target.dtype)
    model.load_state_dict(state, assign=True)
    for module in model.modules():
        if any(b.is_meta for b in module.buffers(recurse=False)):
            module.to_empty(device="cpu", recurse=False)
            model._init_weights(module)
    return dispatch_model(model, device_map)


@torch.no_grad()
def convert(source: Path, target: Path, device: str = "cuda") -> None:
    if target.exists():
        raise FileExistsError(f"{target} exists")
    index = json.loads((source / INDEX_FILE).read_text())["weight_map"]
    partial = target.with_name(target.name + ".partial")
    partial.mkdir()
    weight_map, total, quantized = {}, 0, 0
    for shard in sorted(set(index.values())):
        out = {}
        with safe_open(source / shard, framework="pt", device=device) as f:
            for name in f.keys():
                if not name.startswith(_PREFIX):
                    continue
                tensor = f.get_tensor(name)
                if _QUANTIZED.fullmatch(name.removeprefix(_PREFIX).removesuffix(".weight")):
                    data, scale = _quantize(tensor)
                    out[name], out[name + "_scale"] = data.cpu(), scale.contiguous().cpu()
                    quantized += 1
                else:
                    out[name] = tensor.cpu()
        if out:
            save_file(out, partial / shard, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(out, shard))
        total += sum(t.nbytes for t in out.values())
        print(f"{shard}: {len(out)} tensors", flush=True)
    for path in source.iterdir():
        if path.is_file() and path.suffix != ".safetensors" and path.name not in (INDEX_FILE, "config.json"):
            shutil.copy2(path, partial)
    (partial / INDEX_FILE).write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2))
    config = json.loads((source / "config.json").read_text())
    config["quantization_config"] = {"quant_method": QUANT_METHOD, "scale_block": MXFP8_E4M3.sf_vec_size}
    (partial / "config.json").write_text(json.dumps(config, indent=4))
    partial.rename(target)
    print(f"{quantized} weights quantized, {total / 1e9:.1f} GB -> {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantize the text encoder checkpoint to MXFP8.")
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    convert(args.source, args.target)
