![magi-logo](https://raw.githubusercontent.com/SandAI-org/MAGI-1/main/figures/logo_black.png)

---

# MAGI-2

MAGI-2 is an audio-video generation model: from a text prompt, optionally with a first-frame image or reference
images / videos / audio, it generates a 540p or 720p video at 25 or 12.5 fps together with its sound.
Higgsfield AI’s fork of [SandAI’s MAGI-2 inference code](https://github.com/SandAI-org/MAGI-2) adds MXFP8 attention,
fused kernels for mixture-of-experts layers and step skipping; see [Speed](#speed).

## Requirements

- 8 GPUs with about 240 GB of memory each. Every GPU holds about 146 GB of weights in bf16, and the peak is about
  233 GB for a 30 s clip.
- About 1.03 TB of free disk space for the checkpoints, plus space for the Docker image and outputs.
- A Linux x86-64 host with Docker, NVIDIA GPU support, Git LFS, Bash and curl.

MAGI-2 also runs on a single 96 GB GPU, more slowly: see [One RTX PRO 6000](#one-rtx-pro-6000), which has its own
requirements, checkpoints and commands.

## Get the code

Clone the repository on the host and fetch the `causal_conv1d` wheel required by the Docker build.

```bash
git clone https://github.com/higgsfield-ai/MAGI-2.git
cd MAGI-2
git lfs install --local
git lfs pull
```

## Checkpoints

Download the weights on the host from the repository root before starting Docker. The
[Higgsfield CLI](https://github.com/higgsfield-ai/higgs-weights-cli) downloads [MAGI-2](https://open.higgsfield.ai/models/sand/magi-2),
the Qwen3.5-27B text encoder, Wan2.2 VAE, εar-VAE and Turbo-VAED.

### 1. Install the CLI

```bash
sh -c "$(curl -fsSL https://raw.githubusercontent.com/higgsfield-ai/higgs-weights-cli/main/tools/install.sh)"
export PATH="$HOME/.local/bin:$PATH"
```

### 2. Sign in

```bash
higgs auth login
```

Create a [Higgsfield API key](https://open.higgsfield.ai/api-keys) and paste the full `id:secret` at the prompt.
On a server without a system keyring, skip `higgs auth login` and set `HIGGSFIELD_API_KEY` through your secret manager.

### 3. Download the BF16 weights for eight GPUs

For one RTX PRO 6000, follow the [Magi-2 Local instructions](#one-rtx-pro-6000).

```bash
higgs download magi-2 ckpt/ --local-dir .
```

This downloads all five components into `./ckpt/`. Repeat the command to resume. Keep `.higgs/` and `ckpt/` on
the same filesystem so the CLI can hard-link completed files.

To store the weights on a separate disk, use these commands instead. Run Docker from the same shell.

```bash
higgs download magi-2 ckpt/ --local-dir /data/magi2-weights
export MAGI2_CKPT_ROOT=/data/magi2-weights/ckpt
```

## Build and run with Docker

The [Dockerfile](Dockerfile) installs PyTorch 2.16 (CUDA 13.2) and the dependencies in
[`requirements.lock`](requirements.lock) on top of `nvcr.io/nvidia/pytorch:25.10-py3`.

```bash
docker build -t magi-2:local .
docker run --gpus all --ipc host --user "$(id -u):$(id -g)" -it \
    -v "$PWD:/workspace" \
    -v "${MAGI2_CKPT_ROOT:-$PWD/ckpt}:/workspace/ckpt:ro" \
    magi-2:local
```

## Inference

Run the following commands inside the container from `/workspace`.

**Image to video**

```bash
torchrun --nproc_per_node=8 --module inference.pipeline.entry \
    --image assets/sample_000.jpeg --prompt-file assets/sample_000.txt --output output/
```

**Text to video with references**

Replace `person.png` and `room.mp4` with your own files. The prompt refers to the groups in order as `ref_1` and `ref_2`.

```bash
torchrun --nproc_per_node=8 --module inference.pipeline.entry \
    --prompt "ref_1 walks into the room of ref_2" \
    --reference-groups '[{"image_path": "person.png"}, {"video_path": "room.mp4", "audio_path": "room.mp4"}]'
```

**Run the demo batch**

```bash
bash scripts/run_demo.sh
```

Common options: `--resolution 720p|540p` (default 720p), `--fps 25|12.5` (default 25), `--seconds` (clip length), `--aspect-ratio 16:9|9:16|4:3|3:4|1:1|21:9`, `--seed`, `--samples` (a
JSON list of requests, run with one model load) and `--video-decoder wan|turbo` (default `wan`, the Wan2.2
VAE's decoder; `turbo` decodes with Turbo-VAED instead).

## One RTX PRO 6000

[`configs/magi2_1gpu.json`](configs/magi2_1gpu.json) runs MAGI-2 on one 96 GB GPU with INT4 experts. Of the 36 layers'
experts (7.05 GB each), 28 stay in host memory, as many as fit on the GPU, and the rest are read from disk at every step,
while the layers in between are computed.

### What you need

| | Needed | Tested with |
| --- | --- | --- |
| GPU | One RTX PRO 6000 Blackwell (96 GB) with nothing else running on it: long clips use nearly all of its memory | Server Edition, driver 580.196.07 |
| Host memory | 214 GiB, of which the process takes about 194 GiB. With less, lower `ram_layers` ([settings](#settings)) | 214 GiB, no swap |
| Disk space | About 380 GB for the Magi-2 Local CLI download, including both text encoders | |
| Disk speed | 28 to 56 GB are read per denoising step, more for longer clips. A local NVMe disk of 3 GB/s or more should keep this from limiting all but the shortest clips | 0.6 GB/s |
| Software | Linux, Python 3.12, Git LFS, and `nvcc` of a CUDA 13 toolkit on the `PATH` | Ubuntu 24.04, CUDA toolkit 13.4 |

### 1. Install

This setup is tested in a virtual environment, not yet in the Docker image. After [getting the code](#get-the-code), with
`git lfs pull`:

```bash
python3.12 -m venv ~/.venv && source ~/.venv/bin/activate
pip install pip==26.2.2
pip install --no-deps -r requirements.lock
pip install --no-deps --no-index wheels/causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl
pip install --no-deps --no-build-isolation \
    "quack-kernels @ git+https://github.com/Dao-AILab/quack.git@41b9b43444dc568991a4ca0542eb769d12ac100b"
pip check && nvcc --version
```

### 2. Download the checkpoints

[Install the Higgsfield CLI](#1-install-the-cli) (v0.4.0 or later), then run these commands from the repository root.

```bash
higgs auth login
higgs download magi-2-local --local-dir .
```

[Signing in](#2-sign-in) takes a Higgsfield API key. Repeat the download command to resume.
[`configs/magi2_1gpu.json`](configs/magi2_1gpu.json) reads the weights from these folders:

| Folder | Weights |
| --- | --- |
| `ckpt/base/` | MAGI-2 with INT4 experts, and `audio_latent_stats.safetensors` |
| `ckpt/text_encoder_mxfp8/` | The Qwen3.5-27B text encoder in MXFP8 |
| `ckpt/vae/`, `ckpt/ear_vae/` | The Wan2.2 VAE and εar-VAE |

If the weights are on another disk, use its path instead of `ckpt` and set `export MAGI2_CKPT_ROOT=/path/to/ckpt`.

#### From Hugging Face instead

The experts come from [RadixArk/MAGI-2-INT4](https://huggingface.co/RadixArk/MAGI-2-INT4) (291 GB instead of 899 GB). They
go in `ckpt/base/`, in place of the bf16 weights. From the repository root:

```bash
hf download RadixArk/MAGI-2-INT4 --include "v1/MAGI-2-int4/base/*" --local-dir ckpt/int4
mv ckpt/int4/v1/MAGI-2-int4/base ckpt/base
hf download sand-ai/MAGI-2 audio_latent_stats.safetensors --local-dir ckpt/base
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir ckpt/vae
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir ckpt/ear_vae
hf download Qwen/Qwen3.5-27B --local-dir ckpt/text_encoder
```

Then convert the text encoder to MXFP8 once, on the GPU (29 GB instead of 56 GB). `ckpt/text_encoder/` can be deleted
afterwards.

```bash
python -m inference.model.text_encoder_mxfp8 ckpt/text_encoder ckpt/text_encoder_mxfp8
```

### 3. Generate

Start with a short clip, to see that everything works:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m inference.pipeline.entry --config configs/magi2_1gpu.json --output output/ \
    --prompt-file assets/sample_000.txt --resolution 540p --fps 12.5 --seconds 3
```

`--image`, `--reference-groups` and the other [options](#inference) work as on 8 GPUs.

For several clips, list them in a JSON file. The models are then loaded once, and clips that exist are skipped, so an
interrupted batch goes on where it stopped:

```json
[
  {"name": "beach", "prompt_file": "prompts/beach.txt", "seconds": 5},
  {"name": "portrait", "prompt": "...", "image": "first_frame.png", "seconds": 10, "aspect_ratio": "9:16"},
  {"name": "room", "prompt": "ref_1 walks into the room of ref_2 ...", "seconds": 15,
   "reference_groups": [{"image_path": "person.png"}, {"video_path": "room.mp4", "audio_path": "room.mp4"}]}
]
```

```bash
SAMPLES=my_samples.json OUTPUT_DIR=output/mine bash scripts/run_1gpu.sh                            # 720p, 25 fps
SAMPLES=my_samples.json OUTPUT_DIR=output/mine_540p RESOLUTION=540p FPS=12.5 bash scripts/run_1gpu.sh
bash scripts/run_1gpu.sh                                                                          # the demo batch
```

Relative paths start at the repository root. Long clips take an hour or more: run them in `tmux`, so that they survive a
lost connection.

### How long it takes

Estimated denoising time of a 16:9 clip without references, with step skipping and a disk of 0.6 GB/s:

| | 5 s | 10 s | 15 s |
| --- | --- | --- | --- |
| 720p, 25 fps | 8 min | 25 min | 50 min |
| 540p, 12.5 fps | 8 min | 8 min | 8 min |

The 8 min are the time to read experts from disk, so a faster disk shortens them. On top come about 4 min to load the
models, once per run, and 3 to 4 min for the first step, which reads all the experts. `--all-steps`, which also works
after `run_1gpu.sh`, runs all 16 steps instead of 10. References add tokens, and with them time; clips of up to 433k tokens
fit, which is 15 s at 720p and 25 fps with an image and a video as references.

After each clip, a line like this one tells what limited it:

```
[offload] waited for experts 135.36, 39.65, 40.16, ... s per step; read 676 GB from disk at 0.62 GB/s; peak GPU memory 86.8 GB
```

If the wait is most of a step, the disk is the limit: a faster disk or more `ram_layers` helps. If it is near zero, the GPU
is the limit, and only a shorter or smaller clip is faster.

### Settings

In `evaluation_config.offload` of [`configs/magi2_1gpu.json`](configs/magi2_1gpu.json):

| Setting | Default | Meaning |
| --- | --- | --- |
| `ram_layers` | 29 | Layers' experts in host memory, 7.05 GB each. Take the available memory, leave about 15 GB for everything else, and divide by 7.05 GB. Each layer less is 7 GB more to read from disk per step |
| `ram_ring` | 1 | How many of those pass the layers from disk through, instead of keeping one |
| `gpu_layers` | what fits | Layers' experts on the GPU. By default planned for the longest clip of the run, which is why `run_1gpu.sh` runs the clips over 10 s on their own (`SPLIT`) |
| `gpu_ring` | 2 | How many of those pass the other layers through |

### If something goes wrong

| What you see | What to do |
| --- | --- |
| `... tokens need about ... GB ...: ask for a shorter or smaller clip` | Check with `nvidia-smi` that nothing else uses the GPU. If nothing does, the clip is too long: shorten it, or use fewer references or 540p |
| The process is killed without a message | The host ran out of memory: lower `ram_layers` |
| `No such file or directory: '.../ckpt/...'` | Set `MAGI2_CKPT_ROOT` to the directory with the weights |
| `expert_weights int4 needs an INT4 checkpoint ...` or `... tensors missing from ...` | `base/` holds the bf16 weights or an incomplete download: check it with `sha256sum -c SHA256SUMS` in `base/` |
| pip does not accept the `causal_conv1d` wheel | It is still a Git LFS pointer of 134 bytes: run `git lfs pull` |
| `MXFP8 SDPA is only supported on Blackwell Data Center architectures` | Nothing: cuDNN goes on with another engine that works on this GPU |
| `nvidia-smi` shows 0% use | Nothing: with short clips the GPU mostly waits for the disk |

### Differences from 8 GPUs

DeCo-Attention with MXFP8 Q and K and SGLang's bf16 experts run on data-center GPUs only: here attention runs on cuDNN's
MXFP8 kernels, the experts on Quack's. The same seed gives a slightly different clip than on 8 GPUs.

DeCo-Attention has kernels for this GPU with Q and K as NVFP4. They are experimental: they compile, but have not been
tested on the GPU yet. To try them, set `arch_config.mxfp8_attention` in `configs/magi2_1gpu.json` to `deco_nvfp4` (V as
FP8) or `deco_nvfp4_nvfp4` (V as NVFP4 too) instead of `cudnn`.

## Speed

Three optimizations are on by default in [`configs/magi2.json`](configs/magi2.json):

| Optimization | Setting | Changes the output |
| --- | --- | --- |
| **DeCo-Attention, MXFP8.** Q and K as MXFP8, V as FP8, with the first-order error of the quantized scores added back. In every layer but the first and the last | `arch_config.mxfp8_attention`: `deco`, or `cudnn` for cuDNN's MXFP8 kernels | slightly |
| **Fused experts.** SGLang's kernels for the routing and the grouped GEMMs of the routed experts | `arch_config.expert_kernels`: `sglang`, or `quack` | rounding only |
| **Step skipping.** 6 of the 16 denoising steps (7, 8, 9, 11, 12 and 14) do not run the transformer; their velocity is predicted from the last two that did | `evaluation_config.step_cache`: the steps and their factors, or `null`; `--all-steps` on the command line | slightly |

Seconds for a 10 s clip at 720p and 25 fps on 8x B200, from the request to the mp4 in a warm process:

| | cuDNN MXFP8 and Quack | DeCo and SGLang kernels, `--all-steps` | With step skipping (default) |
| --- | --- | --- | --- |
| `assets/sample_000` (image to video) | 141 | 106 | 90 |
| `assets/sample_001` (image to video) | 132 | 110 | 74 |

Small details of a clip differ between these modes at the same seed. With step skipping, fine contours can turn softer for a few frames in fast
motion; use `--all-steps` where that matters.

The step skipping is fitted to the default schedule: 16 steps with the shifts 7 and 3. Set `step_cache` to `null` if you change them. The first
clip after a start is slower, because the kernels are compiled.

Prompts are used exactly as given, and inference sends nothing to an outside service. The model works best with long,
detailed captions, like the prompts in [`assets/`](assets). To rewrite a short prompt into one with an LLM of your choice
(any OpenAI-compatible endpoint, which then receives the prompt and the image), run the enhancer yourself and pass its
result as the prompt:

```python
from inference.prompt_enhancement import OpenAICompatibleClient, PromptEnhancer

client = OpenAICompatibleClient(api_key="...", base_url="https://...")
print(PromptEnhancer(client, model="...").enhance("a cat on a beach"))  # image="first_frame.png" for image-to-video
```

## License

The MAGI-2 weights, this inference code and its documentation are released under the
[MAGI Model Community License Agreement v1.0](LICENSE). Read it in full before you use them; in short:

- **Non-commercial use is free:** personal learning and creative work, non-profit teaching, academic research and
  non-profit open-source projects may download, run, modify and share MAGI-2 and what it generates.
- **Commercial use needs a separate written license,** whatever the scale. That includes any use by a for-profit
  organization, internal evaluation included, and offering MAGI-2 to others as a hosted service. Write to
  [opensource@sand.ai](mailto:opensource@sand.ai).
- **No training of other models:** MAGI-2 and its outputs may not be used to train, fine-tune or distill other models
  without our written permission. Fine-tunes, LoRAs, quantizations and other derivatives of MAGI-2 itself are allowed
  for non-commercial purposes.
- **Redistribution** must keep [LICENSE](LICENSE) and [NOTICE](NOTICE), mark modified files, and name a derivative
  model as based on MAGI. Recipients must be bound by the same restrictions.
- **Acceptable use:** every use is subject to the Acceptable Use Policy in Annex 1 of the license.

Files adapted from other open-source projects keep their original licenses, listed in
[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md); [NOTICE](NOTICE) carries the attribution notices. The text
encoder, Wan2.2 VAE and εar-VAE weights are under their authors' licenses.

## Acknowledgements

MAGI-2 builds on [Wan2.2](https://github.com/Wan-Video/Wan2.2), [Qwen3.5](https://github.com/QwenLM),
[Turbo-VAED](https://github.com/hustvl/Turbo-VAED), [εar-VAE](https://github.com/Eps-Acoustic-Revolution-Lab/EAR_VAE),
[stable-audio-tools](https://github.com/Stability-AI/stable-audio-tools),
[diffusers](https://github.com/huggingface/diffusers) and [FlashAttention](https://github.com/Dao-AILab/flash-attention).
