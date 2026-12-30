![magi-logo](https://raw.githubusercontent.com/SandAI-org/MAGI-1/main/figures/logo_black.png)

---

# MAGI-2

MAGI-2 is an audio-video generation model: from a text prompt, optionally with a first-frame image or reference
images / videos / audio, it generates a 540p or 720p video at 25 or 12.5 fps together with its sound.
Higgsfield AI’s fork of [SandAI’s MAGI-2 inference code](https://github.com/SandAI-org/MAGI-2) adds quantized attention,
fused kernels for mixture-of-experts layers, step skipping, and streaming of INT4 experts; see [Speed](#speed).

## Requirements

This branch runs MAGI-2 on 1, 2, 4 or 8 H100 80 GB, with INT4 experts. For B200 or one RTX PRO 6000, use the `main` branch.

| | Needed | Tested with |
| --- | --- | --- |
| GPU | 1, 2, 4 or 8 H100 80 GB with nothing else running on them | 8x H100 80 GB HBM3, driver 580 |
| Host memory | 380 GB free, whatever the number of GPUs; checked at the start. The experts take up to 254 GB of it, and 37 GB more hold the other weights when one H100 makes a clip of more than about 13 s | 1574 GB |
| Disk space | About 380 GB for the checkpoints. The disk is read at the start only | |
| Software | Linux x86-64, Python 3.12, Git LFS, and `nvcc` of a CUDA 13 toolkit on the `PATH`, or Docker with NVIDIA GPU support | Ubuntu 24.04, CUDA toolkit 13.4 |

## Install

```bash
git clone --branch hopper https://github.com/higgsfield-ai/MAGI-2.git
cd MAGI-2
git lfs install --local
git lfs pull
```

In a virtual environment, which is how this branch is tested:

```bash
sudo apt-get install python3.12-dev python3.12-venv   # Triton compiles against Python.h
python3.12 -m venv ~/.venv && source ~/.venv/bin/activate
pip install pip==26.2.2
pip install --no-deps -r requirements.lock
pip install --no-deps --no-index wheels/causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl \
    wheels/sageattention-2.2.0+sm90-cp312-cp312-linux_x86_64.whl
pip install --no-deps --no-build-isolation \
    "quack-kernels @ git+https://github.com/Dao-AILab/quack.git@41b9b43444dc568991a4ca0542eb769d12ac100b"
pip check && nvcc --version
```

Or with the [Dockerfile](Dockerfile), not yet tested for this branch:

```bash
docker build -t magi-2:local .
docker run --gpus all --ipc host --user "$(id -u):$(id -g)" -it \
    -v "$PWD:/workspace" -v "${MAGI2_CKPT_ROOT:-$PWD/ckpt}:/workspace/ckpt:ro" magi-2:local
```

`wheels/sageattention-2.2.0+sm90` is [SageAttention](https://github.com/thu-ml/SageAttention) at commit `eed55af`, built
for H100 with PyTorch 2.16. The only change is `-std=c++20` instead of `c++17` in `setup.py`, which this PyTorch needs. To
build it again: `TORCH_CUDA_ARCH_LIST=9.0 pip wheel . --no-deps --no-build-isolation`.

## Checkpoints

The [Higgsfield CLI](https://github.com/higgsfield-ai/higgs-weights-cli) (v0.4.0 or later) downloads MAGI-2 with INT4
experts and everything else it needs. Create a [Higgsfield API key](https://open.higgsfield.ai/api-keys) and paste the full
`id:secret` when signing in, or set `HIGGSFIELD_API_KEY`. Repeat the download command to resume.

```bash
sh -c "$(curl -fsSL https://raw.githubusercontent.com/higgsfield-ai/higgs-weights-cli/main/tools/install.sh)"
export PATH="$HOME/.local/bin:$PATH"
higgs auth login
higgs download magi-2-local --local-dir .
```

| Folder | Weights |
| --- | --- |
| `ckpt/base/` | MAGI-2 with INT4 experts, and `audio_latent_stats.safetensors` |
| `ckpt/text_encoder/` | The Qwen3.5-27B text encoder in bf16. H100 cannot run `text_encoder_mxfp8/` |
| `ckpt/vae/`, `ckpt/ear_vae/` | The Wan2.2 VAE and εar-VAE |

If the weights are elsewhere, `export MAGI2_CKPT_ROOT=/path/to/ckpt`.

## Inference

The number of GPUs is the number of processes: 1, 2, 4 or 8.

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
torchrun --nproc_per_node=8 --module inference.pipeline.entry \
    --image assets/sample_000.jpeg --prompt-file assets/sample_000.txt --output output/
```

**Text to video with references.** Replace `person.png` and `room.mp4` with your own files. The prompt refers to the groups
in order as `ref_1` and `ref_2`.

```bash
torchrun --nproc_per_node=8 --module inference.pipeline.entry \
    --prompt "ref_1 walks into the room of ref_2" \
    --reference-groups '[{"image_path": "person.png"}, {"video_path": "room.mp4", "audio_path": "room.mp4"}]'
```

**A batch**, with one model load. `SAMPLES` is a JSON list of requests like [`assets/demo_samples.json`](assets/demo_samples.json):

```bash
SAMPLES=my_samples.json OUTPUT_DIR=output/mine bash scripts/run_demo.sh    # on all GPUs of the machine
SAMPLES=my_samples.json OUTPUT_DIR=output/mine bash scripts/run_1gpu.sh    # on one, skipping clips that exist
```

Common options: `--resolution 720p|540p` (default 720p), `--fps 25|12.5` (default 25), `--seconds` (default 10),
`--aspect-ratio 16:9|9:16|4:3|3:4|1:1|21:9`, `--seed`, `--samples` and `--video-decoder wan|turbo` (default `wan`, the
Wan2.2 VAE's decoder; `turbo` decodes with Turbo-VAED instead).

## Speed

Denoising time at 720p and 25 fps with the default settings, on H100 80 GB HBM3. The transformer runs in 10 of the 16 steps.
Loading the models and decoding come on top.

| GPUs | 10 s clip | Per computed step | 30 s clip | Per computed step |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 2 min 33 s | 15 s | about 20 min* | 2 min |
| 4 | 4 min 55 s | 29 s | about 39 min* | 3.9 min |
| 2 | 9 min 43 s | 58 s | about 1 h 17 min* | 7.7 min |
| 1 | 19 min 21 s | 1 min 56 s | about 2 h 35 min* | 15.5 min |

\* Estimated: on 8 GPUs from the first steps, on 1, 2 and 4 from the first six of the 40 layers, which is also where the
memory was measured.

The same seed gives a slightly different clip on another number of GPUs: the last digits of the projections depend on how
many rows a GPU computes, and the routing of the experts amplifies them.

### Where the weights are

Every GPU computes its share of the tokens and of the 16 expert heads.

- **Experts** of the 36 MoE layers: 254 GB, split over the GPUs. One layer stays on the GPU of a single H100, five on each of
  several, or fewer if the longest clip of the run leaves no room. The others are streamed from host memory while the layers
  before them are computed.
- **All other weights:** 37 GB on every GPU. They stay there, unless the longest clip of the run leaves no room for them:
  then they are streamed too, and `40 layers' other weights are streamed too` is printed at the start. With the default
  resolution and frame rate, that is one H100 from about 13 s on.

After each clip, a line tells how long the GPU waited for experts:

```
[offload] waited for experts 0.00, 0.00, ... s per step; read 254 GB from disk at 1.71 GB/s; peak GPU memory 77.1 GB
```

In `evaluation_config.offload` of [`configs/magi2.json`](configs/magi2.json):

| Setting | Default | Meaning |
| --- | --- | --- |
| `gpu_layers` | 3 on one GPU, 7 on several | Layers' experts on the GPU, those of `gpu_ring` included. More make short clips faster, if they fit |
| `gpu_ring` | 2 | How many of those pass the streamed layers through |

### Kernels

| Part | Setting | On H100 |
| --- | --- | --- |
| Attention, but in the first and the last layer | `arch_config.mxfp8_attention` | `sage` (default): SageAttention2, Q and K as INT8, P and V as FP8, without the attention sinks. `bf16`: FlashAttention-4, not quantized, 25 to 35% slower |
| Routed experts | `arch_config.expert_kernels` | `sglang`: SGLang's grouped GEMMs in FP8, on the INT4 weights unpacked on the GPU |
| Step skipping | `evaluation_config.step_cache` | 6 of the 16 denoising steps (7, 8, 9, 11, 12 and 14) do not run the transformer; their velocity is predicted from the last two that did. `null` or `--all-steps` turns it off |

DeCo-Attention and cuDNN's MXFP8 kernels need tensor cores that only Blackwell has.

### If something goes wrong

| What you see | What to do |
| --- | --- |
| `offload needs 380 GB of free host memory, ...` | Free host memory: the experts are not read from disk during the run |
| `... tokens on ... GPUs need about ... GB on each ...` | Check with `nvidia-smi` that nothing else uses the GPUs. If nothing does, the clip is too long: shorten it, use 540p or 12.5 fps, or more GPUs. 30 s at 720p and 25 fps fit on any number of GPUs, one included |
| `expert_weights int4 needs an INT4 checkpoint ...` or `... tensors missing from ...` | `base/` holds the bf16 weights or an incomplete download: check it with `sha256sum -c SHA256SUMS` in `base/` |
| pip does not accept a wheel | It is still a Git LFS pointer of 134 bytes: run `git lfs pull` |
| `Python.h: No such file or directory` | Install `python3.12-dev` |

### Prompts and steps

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
