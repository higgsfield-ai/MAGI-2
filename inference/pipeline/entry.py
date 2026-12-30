# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""MAGI-2 inference entry point.

    # Image-to-video, 720p 25 fps
    torchrun --nproc_per_node=8 --module inference.pipeline.entry \
        --image assets/sample_000.jpeg --prompt-file assets/sample_000.txt --output output/

    # The same at 540p 12.5 fps
    torchrun --nproc_per_node=8 --module inference.pipeline.entry --resolution 540p --fps 12.5 \
        --image assets/sample_000.jpeg --prompt-file assets/sample_000.txt --output output/

    # Text-to-video with reference media (slot order = ref_1, ref_2, ...)
    torchrun --nproc_per_node=8 --module inference.pipeline.entry --prompt "..." \
        --reference-groups '[{"image_path": "a.png"}, {"video_path": "b.mp4", "audio_path": "b.mp4"}]'

    # A batch, one model load
    torchrun --nproc_per_node=8 --module inference.pipeline.entry --samples assets/demo_samples.json --output output/

    # One H100; 2 and 4 work like 8, with their number in --nproc_per_node
    python -m inference.pipeline.entry --samples assets/demo_samples.json
"""

import argparse
import json
import os

import torch.distributed as dist

from inference.common.magi2_config import load_config
from inference.infra import parallel
from inference.pipeline.pipeline import ASPECT_RATIOS, FRAME_RATES, SIZES, Magi2Pipeline, Request
from inference.prompt_enhancement.pe_markdown import render_markdown
from inference.utils import print_rank_0

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args():
    p = argparse.ArgumentParser(description="MAGI-2 video generation")
    p.add_argument("--config", default=os.path.join(_REPO_ROOT, "configs", "magi2.json"))
    p.add_argument("--prompt", help="Prompt text.")
    p.add_argument("--prompt-file", help="File holding the prompt.")
    p.add_argument("--image", help="First-frame image (image-to-video).")
    p.add_argument(
        "--reference-groups",
        help="JSON list of reference media: {image_path} | {video_path[, audio_path]} | {audio_path}, or a file of it.",
    )
    p.add_argument(
        "--samples",
        help="JSON list of samples {prompt|prompt_file, image?, reference_groups?, seconds?, resolution?, "
        "aspect_ratio?, fps?, seed?, name?}.",
    )
    p.add_argument("--resolution", choices=list(SIZES), default="720p")
    p.add_argument("--aspect-ratio", choices=list(ASPECT_RATIOS), default="16:9")
    p.add_argument("--fps", type=float, choices=FRAME_RATES, default=25.0)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--seed", type=int, help="Default: the config's (42).")
    p.add_argument("--video-decoder", choices=["turbo", "wan"], help="Default: the config's (wan).")
    p.add_argument("--all-steps", action="store_true", help="Run every denoising step, whatever the config's step_cache.")
    p.add_argument("--output", default="output", help="Output directory.")
    p.add_argument("--skip-existing", action="store_true", help="Skip samples whose mp4 exists (resume a batch).")
    return p.parse_args()


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def _prompt(path: str) -> str:
    """A prompt file: text, or (.json) a structured caption, which the model reads as Markdown."""
    return render_markdown(_read(path)) if path.endswith(".json") else _read(path)


def _groups(value):
    if isinstance(value, str) and os.path.isfile(value):
        return _read(value)
    return value or []


def _samples(args) -> list[dict]:
    if args.samples:
        with open(args.samples, encoding="utf-8") as f:
            return json.load(f)
    return [
        {
            "prompt": args.prompt,
            "prompt_file": args.prompt_file,
            "image": args.image,
            "reference_groups": args.reference_groups,
        }
    ]


def main():
    args = parse_args()
    device = parallel.init_distributed()
    config = load_config(args.config)
    ec = config.evaluation_config
    if args.video_decoder:
        ec.video_decoder = args.video_decoder
    if args.all_steps:
        ec.step_cache = None
    pipeline = Magi2Pipeline(config, device)

    work = []
    for idx, sample in enumerate(_samples(args)):
        prompt = _prompt(sample["prompt_file"]) if sample.get("prompt_file") else sample.get("prompt")
        if not prompt:
            raise ValueError(f"sample {idx} has no prompt")
        request = Request(
            prompt=prompt,
            image=sample.get("image"),
            reference_groups=_groups(sample.get("reference_groups")),
            seconds=float(sample.get("seconds", args.seconds)),
            resolution=sample.get("resolution", args.resolution),
            aspect_ratio=sample.get("aspect_ratio", args.aspect_ratio),
            fps=float(sample.get("fps", args.fps)),
            seed=int(sample.get("seed", ec.seed if args.seed is None else args.seed)),
        )
        name = sample.get("name", f"sample_{idx:03d}")
        output_path = os.path.join(args.output, f"{name}.mp4")
        if args.skip_existing and os.path.exists(output_path):
            print_rank_0(f"[magi2] sample {idx + 1} ({name}) exists, skipped")
            continue
        work.append((idx, name, request, output_path))

    pipeline.prepare([request for _, _, request, _ in work])
    for idx, name, request, output_path in work:
        print_rank_0(
            f"[magi2] sample {idx + 1} ({name}): {request.resolution} {request.aspect_ratio} {request.fps:g} fps "
            f"{request.seconds:g}s"
        )
        pipeline.run(request, output_path)

    pipeline.close()
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
