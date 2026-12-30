# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""MAGI-2 end to end: prompt (+ first frame, + references) -> video and audio latents -> mp4.

Every rank holds its share of the transformer and runs every denoising step. The Wan2.2 VAE is on every rank too, and
splits each frame over them. Rank 0 alone holds the text encoder, the Turbo-VAED decoder and the audio VAE: it reads the
request, broadcasts the conditions and the pixels to encode, and saves the result.

With offloading, the text encoder and the transformer take turns: :meth:`Magi2Pipeline.prepare` encodes the
requests, then the transformer is loaded, with room for the longest of them.
"""

from __future__ import annotations

import gc
import hashlib
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field, fields
from typing import Optional

import numpy as np
import soundfile as sf
import torch
from PIL import Image
from tqdm import tqdm

from inference.common.magi2_config import Magi2Config, StepCacheConfig
from inference.infra import parallel
from inference.infra.checkpoint import load_model
from inference.model.ear_vae import AudioVAE
from inference.model.magi2 import Magi2Transformer
from inference.model.text_encoder import JointTextEncoder
from inference.model.turbo_vaed import get_turbo_vaed
from inference.model.wan2_2_vae_parallel_fp16 import get_vae2_2
from inference.utils import print_mem_info_rank_0, print_rank_0

from .data_proxy import References, Sequence
from .references import (
    FFMPEG,
    load_image,
    load_reference_audio,
    parse_groups,
    prepare_reference_image,
    prepare_reference_video,
    split_groups,
)
from .step_cache import StepCache

# Generated (width, height) per resolution and aspect ratio.
SIZES = {
    "540p": {
        "16:9": (896, 512),
        "9:16": (512, 896),
        "4:3": (832, 624),
        "3:4": (624, 832),
        "1:1": (720, 720),
        "21:9": (1120, 480),
    },
    "720p": {
        "16:9": (1280, 720),
        "9:16": (720, 1280),
        "4:3": (1120, 832),
        "3:4": (832, 1120),
        "1:1": (960, 960),
        "21:9": (1472, 640),
    },
}
ASPECT_RATIOS = tuple(SIZES["720p"])
FRAME_RATES = (25.0, 12.5)
# Frames of the uint8 conversion per GPU chunk after the decode.
_DECODE_CHUNK = 16


@dataclass
class Request:
    prompt: str
    # First frame (image-to-video); None for text-to-video.
    image: Optional[str] = None
    # Reference media, in slot order: [{"image_path"|"video_path"|"audio_path": path}, ...] (or the JSON of it).
    reference_groups: list = field(default_factory=list)
    seconds: float = 10.0
    resolution: str = "720p"
    aspect_ratio: str = "16:9"
    fps: float = 25.0
    seed: int = 42


def _check(request: Request) -> None:
    if request.resolution not in SIZES:
        raise ValueError(f"resolution {request.resolution!r} not in {list(SIZES)}")
    if request.aspect_ratio not in ASPECT_RATIOS:
        raise ValueError(f"aspect ratio {request.aspect_ratio!r} not in {list(ASPECT_RATIOS)}")
    if request.fps not in FRAME_RATES:
        raise ValueError(f"fps {request.fps!r} not in {list(FRAME_RATES)}")


# ---------------------------------------------------------------------------
# Geometry and media
# ---------------------------------------------------------------------------


def _snap(frames: float) -> float:
    """A frame count within 1e-6 of an integer counts as that integer."""
    return round(frames) if math.isclose(frames, round(frames), rel_tol=0.0, abs_tol=1e-6) else frames


def tail_frames(fps: float) -> int:
    """Copies of the last decoded frame that end a clip: one at 25 fps, none at 12.5 fps."""
    return 1 if fps == 25.0 else 0


def latent_lengths(seconds: float, fps: float, stride: int) -> tuple[int, int]:
    """(video, audio) latent frames of a ``seconds`` request at ``fps``. The video VAE decodes 1 + stride * k frames,
    and the ``tail_frames`` after them make the clip at least ``seconds`` long (10 s at 25 fps: 63 latents, 249
    decoded frames, 250 saved; at 12.5 fps: 32 latents, 125 frames); the audio (44.1 kHz / 1024) covers the clip."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("the duration must be positive and finite")
    tail = tail_frames(fps)
    video = max(1, math.ceil((_snap(seconds * fps) - 1 - tail) / stride) + 1)
    clip = (1 + stride * (video - 1) + tail) / fps
    return video, max(1, math.ceil(clip * 44100 / 1024))


def resizecrop(image: Image.Image, th: int, tw: int) -> Image.Image:
    """Center-crop ``image`` to the th:tw aspect ratio."""
    w, h = image.size
    if w == tw and h == th:
        return image
    if h / w > th / tw:
        new_w, new_h = int(w), int(int(w) * th / tw)
    else:
        new_w, new_h = int(int(h) * tw / th), int(h)
    left, top = (w - new_w) / 2, (h - new_h) / 2
    return image.crop((left, top, (w + new_w) / 2, (h + new_h) / 2))


def _vae_input(frames: np.ndarray, device) -> torch.Tensor:
    """[T, H, W, 3] uint8 -> [1, 3, T, H, W] fp32 in [-1, 1]."""
    value = torch.as_tensor(frames).to(device).permute(3, 0, 1, 2).unsqueeze(0)
    return value.to(torch.float32).div_(127.5).sub_(1)


def save_video(path: str, frames: np.ndarray, fps: float, audio=None, sample_rate=44100):
    """Write [T, H, W, 3] uint8 ``frames`` as H.264 at ``fps``, with the [S, 2] ``audio`` as AAC."""
    T, H, W, _ = frames.shape
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [FFMPEG, "-y", "-loglevel", "error"]
        cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:"]
        if audio is not None:
            wav = os.path.join(tmp, "audio.wav")
            sf.write(wav, audio, sample_rate)
            cmd += ["-i", wav]
        cmd += ["-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-bf", "0"]
        if audio is not None:
            cmd += ["-c:a", "aac", "-shortest"]
        # Written aside and moved in whole, so an interrupted run leaves no partial mp4 at ``path``.
        staged = os.path.join(tmp, "video.mp4")
        subprocess.run(cmd + [staged], input=np.ascontiguousarray(frames).tobytes(), check=True)
        shutil.move(staged, path)


# ---------------------------------------------------------------------------
# Denoising: Euler on a shifted schedule, no classifier-free guidance
# ---------------------------------------------------------------------------


def sample_noise(shape, *, seed: int, stream: str, device) -> torch.Tensor:
    """fp32 standard normal noise of one stream ("base_video", "base_audio") of a request seed, drawn on the host from
    the stream's own generator: the same on every GPU."""
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    generator = torch.Generator("cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
    return torch.randn(shape, generator=generator).to(device)


def _shift(t: torch.Tensor, shift: float) -> torch.Tensor:
    return shift * t / (1 + (shift - 1) * t)


@torch.no_grad()
def denoise(
    model: Magi2Transformer,
    seq: Sequence,
    *,
    video: torch.Tensor,
    audio: torch.Tensor,
    first_frame: Optional[torch.Tensor],
    steps: int,
    video_shift: float,
    audio_shift: float,
    step_cache: Optional[StepCacheConfig] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Euler from noise video [C, T, H, W] / audio [A, 64] on the shifted schedules, every step
    x <- x - v(x, t) (t - t_next). ``first_frame`` [C, 1, H, W] (image-to-video) is held clean at time 0. The steps of
    ``step_cache`` do not run the model: their v is predicted from the steps before."""
    schedule = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    video_ts, audio_ts = _shift(schedule, video_shift), _shift(schedule, audio_shift)
    T = video.shape[1]
    cache = StepCache(step_cache)

    def hold(x: torch.Tensor) -> torch.Tensor:
        return x if first_frame is None else torch.cat([first_frame.to(x), x[:, 1:]], dim=1)

    for i in tqdm(range(steps), desc="denoise", disable=not parallel.is_main()):
        video = hold(video)
        video_t = video_ts[i].repeat(T)
        if first_frame is not None:
            video_t[0] = 0
        velocity = cache.predict(i)
        if velocity is None:
            velocity = seq.forward(model, video, video_t, audio, audio_t=float(audio_ts[i]))
            cache.keep(velocity)
        v_video, v_audio = velocity
        video = hold(video - v_video * (video_ts[i] - video_ts[i + 1]).to(video.device))
        audio = audio - v_audio * (audio_ts[i] - audio_ts[i + 1]).to(audio.device)
    return video, audio


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------


@dataclass
class _Inputs:
    """What the denoising needs from a request, encoded."""

    text: torch.Tensor
    ref_audios: list[torch.Tensor]
    audio_parents: list[int]
    first_frame: Optional[torch.Tensor]
    ref_images: list[torch.Tensor]
    ref_videos: list[torch.Tensor]

    def to(self, device: torch.device | str) -> _Inputs:
        def move(value):
            if isinstance(value, list):
                return [move(v) for v in value]
            return value.to(device) if isinstance(value, torch.Tensor) else value

        return _Inputs(*(move(getattr(self, f.name)) for f in fields(self)))


class Magi2Pipeline:
    def __init__(self, config: Magi2Config, device: torch.device) -> None:
        ec = config.evaluation_config
        self.config, self.ec, self.device = config, ec, device

        self.model = None if ec.offload.enabled else self._load_model()
        # Offloading: the requests to come and their inputs, by the id of the request.
        self._prepared: dict[int, tuple[Request, _Inputs]] = {}
        self._tokens = 0  # offloading: the longest sequence there is room for on the GPU

        self.vae = get_vae2_2(ec.vae_model_path, device, weight_dtype=torch.float16)
        if parallel.is_main():
            self.text_encoder = None if ec.offload.enabled else JointTextEncoder(ec.txt_model_path, device)
            if ec.video_decoder == "turbo":
                self.turbo_vae = get_turbo_vaed(ec.turbo_vae_model_path, device, torch.bfloat16)
            self.audio_vae = AudioVAE(ec.audio_vae_model_path, ec.audio_latent_stats_path, device)
        parallel.barrier()
        print_mem_info_rank_0("[magi2] models loaded")

    def _load_model(self, tokens: int = 0) -> Magi2Transformer:
        print_rank_0("[magi2] loading the transformer")
        return load_model(self.config.arch_config, self.ec.model_path, self.device, self.ec.offload, tokens)

    # Offloading: the text encoder first, then the transformer

    def prepare(self, requests: list[Request]) -> None:
        """Encode the inputs of ``requests`` in one go, before the transformer takes the memory. Without offloading there
        is nothing to prepare."""
        if not self.ec.offload.enabled or not requests:
            return
        for request in requests:
            _check(request)
        self.close()
        if parallel.is_main():
            self.text_encoder = JointTextEncoder(self.ec.txt_model_path, self.device, transient=True)
        prepared = [self._inputs(request) for request in requests]
        self.text_encoder = None
        self._prepared = {id(request): (request, inputs.to("cpu")) for request, inputs in zip(requests, prepared)}
        self._tokens = max(self._sequence(r, i.to(self.device)).valid for r, i in zip(requests, prepared))
        del prepared
        gc.collect()
        torch.cuda.empty_cache()

    def close(self) -> None:
        """Drop the transformer and stop the threads that stream its experts."""
        if self.model is not None and self.model.streamer is not None:
            self.model.streamer.close()
            if self.model.layer_streamer is not None:
                self.model.layer_streamer.close()
        self.model = None
        gc.collect()
        torch.cuda.empty_cache()

    # Every rank: the Wan2.2 VAE's encoder

    @torch.no_grad()
    def _encode_pixels(self, pixels: Optional[torch.Tensor]) -> torch.Tensor:
        """Rank 0's [1, 3, T, H, W] fp32 pixels (None on the other ranks) -> [C, t, h, w] latent on every rank."""
        pixels = parallel.broadcast_tensor(pixels, self.device)
        # A frame with fewer latent rows or columns than ranks may not split: every rank then encodes all of it.
        cells = min(pixels.shape[-2] // self.ec.vae_stride[1], pixels.shape[-1] // self.ec.vae_stride[2])
        if 1 < parallel.world_size() <= cells:
            return self.vae.encode(pixels, parallel=True)[0]
        return parallel.broadcast_tensor(self.vae.encode(pixels)[0], self.device)

    # Rank 0: the request

    def _image_pixels(self, path: str, width: int, height: int) -> torch.Tensor:
        """First frame -> [1, 3, 1, H, W] pixels: center-cropped to the aspect ratio, then lanczos-resized."""
        image = resizecrop(load_image(path), height, width).resize((width, height), Image.Resampling.LANCZOS)
        pixels = torch.from_numpy(np.asarray(image).astype(np.float32) / 255.0).permute(2, 0, 1)
        pixels = (2.0 * pixels - 1.0).to(self.device, torch.bfloat16)
        return pixels[None, :, None].float()

    @torch.no_grad()
    def _encode_conditions(self, request: Request) -> tuple[dict, list[str], list[str]]:
        """What the denoising needs from the request besides the video latents, on the host, and the paths of the
        reference images and videos."""
        groups = parse_groups(request.reference_groups)
        images, videos, audios, parents = split_groups(groups)

        text = self.text_encoder.encode(request.prompt, groups)
        print_rank_0(f"[magi2] text features {tuple(text.shape)}")

        own_track = [p >= 0 and path == videos[p] for path, p in zip(audios, parents)]
        cond = {
            "text": text,
            "audio_parents": parents,
            "ref_audios": [
                self.audio_vae.encode(torch.from_numpy(load_reference_audio(path, own_track=own))).cpu()
                for path, own in zip(audios, own_track)
            ],
            "num_images": len(images),
            "num_videos": len(videos),
        }
        return cond, images, videos

    def _inputs(self, request: Request) -> _Inputs:
        """The encoded conditions of a request, on every rank."""
        dev, main = self.device, parallel.is_main()
        width, height = SIZES[request.resolution][request.aspect_ratio]
        cond, images, videos = self._encode_conditions(request) if main else (None, None, None)
        cond = parallel.broadcast_object(cond)

        first_frame = None
        if request.image is not None:
            first_frame = self._encode_pixels(self._image_pixels(request.image, width, height) if main else None)
        ref_images = [
            self._encode_pixels(_vae_input(prepare_reference_image(images[i]), dev) if main else None)
            for i in range(cond["num_images"])
        ]
        ref_videos = [
            self._encode_pixels(_vae_input(prepare_reference_video(videos[i]), dev) if main else None)
            for i in range(cond["num_videos"])
        ]
        return _Inputs(cond["text"], cond["ref_audios"], cond["audio_parents"], first_frame, ref_images, ref_videos)

    def _sequence(self, request: Request, inputs: _Inputs) -> Sequence:
        """The rows of a request; ``inputs`` on the GPU."""
        ec = self.ec
        width, height = SIZES[request.resolution][request.aspect_ratio]
        T, A = latent_lengths(request.seconds, request.fps, ec.vae_stride[0])
        refs = References(
            audios=inputs.ref_audios,
            images=inputs.ref_images,
            videos=inputs.ref_videos,
            audio_parents=inputs.audio_parents,
        )
        return Sequence(
            ec.data_proxy_config,
            grid=(T, height // ec.vae_stride[1], width // ec.vae_stride[2]),
            fps=request.fps,
            stride=ec.vae_stride[0],
            audio_len=A,
            text=inputs.text,
            refs=refs,
            device=self.device,
        )

    # Decoders

    @torch.no_grad()
    def _decode_video(self, latent: torch.Tensor, tail: int) -> Optional[np.ndarray]:
        """[C, T, H, W] latent -> [T' + tail, H', W', 3] uint8, ending in ``tail`` copies of the last frame. Called on
        every rank with the same latent; None on all but rank 0."""
        if self.ec.video_decoder == "turbo":
            if not parallel.is_main():
                return None
            video = self.turbo_vae.decode(latent[None].to(self.device, torch.bfloat16))[0]
        else:
            latent = latent[None].to(self.device, torch.float32)
            video = self.vae.decode(latent, parallel=parallel.world_size() > 1)
            if video is None:
                return None
            video = video[0]
        chunks = []
        for start in range(0, video.shape[1], _DECODE_CHUNK):
            chunk = video[:, start : start + _DECODE_CHUNK].float().mul(0.5).add(0.5).clamp(0, 1).mul(255)
            chunks.append(chunk.permute(1, 2, 3, 0).to(torch.uint8).cpu())
        return torch.cat(chunks + [chunks[-1][-1:]] * tail).numpy()

    @torch.no_grad()
    def _decode_audio(self, latent: torch.Tensor) -> np.ndarray:
        """[A, 64] latent -> [S, 2] float32 waveform at 44.1 kHz."""
        return self.audio_vae.decode(latent).T.float().cpu().numpy()

    # Generation

    @torch.no_grad()
    def generate(self, request: Request) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Run one request on every rank. Rank 0 returns (frames [T, H, W, 3] uint8 at ``request.fps``, audio
        [S, 2]); the other ranks return None."""
        _check(request)
        dev, ec = self.device, self.ec
        width, height = SIZES[request.resolution][request.aspect_ratio]
        T, A = latent_lengths(request.seconds, request.fps, ec.vae_stride[0])
        print_rank_0(
            f"[magi2] {width}x{height} at {request.fps:g} fps, {T} video / {A} audio latents, seed {request.seed}"
        )

        if ec.offload.enabled:
            if id(request) not in self._prepared:
                self.prepare([request])
            inputs = self._prepared.pop(id(request))[1].to(dev)
            if self.model is None:
                self.model = self._load_model(self._tokens)
        else:
            inputs = self._inputs(request).to(dev)
        seq = self._sequence(request, inputs)
        print_rank_0(f"[magi2] {seq.valid} tokens")
        video, audio = denoise(
            self.model,
            seq,
            video=sample_noise((1, ec.z_dim, *seq.grid), seed=request.seed, stream="base_video", device=dev)[0],
            audio=sample_noise((1, A, 64), seed=request.seed, stream="base_audio", device=dev)[0],
            first_frame=inputs.first_frame,
            steps=ec.num_inference_steps,
            video_shift=ec.shift,
            audio_shift=ec.audio_shift,
            step_cache=ec.step_cache,
        )
        del seq, inputs
        print_mem_info_rank_0("[magi2] denoising done")
        if self.model.streamer is not None:
            print_rank_0(f"[offload] {self.model.streamer.report()}")

        frames = self._decode_video(video, tail_frames(request.fps))
        if frames is None:
            return None
        return frames, self._decode_audio(audio)

    def run(self, request: Request, output_path: str) -> None:
        # Return the previous request's cached blocks, or a batch of long clips leaves the text encoder no room.
        gc.collect()
        torch.cuda.empty_cache()
        result = self.generate(request)
        if result is not None:
            frames, waveform = result
            save_video(output_path, frames, request.fps, waveform, self.audio_vae.sample_rate)
            print_rank_0(f"[magi2] saved {output_path}")
        parallel.barrier()
