# MAGI-2 inference image — dependencies only, mount code at runtime.
#
# The base image provides Ubuntu 24.04, Python 3.12 and the CUDA 13.0 toolkit (TileLang compiles its kernels with nvcc).
# Its own PyTorch 2.9 is not used: PyTorch 2.16 and everything else comes from requirements.lock, in /opt/venv.
FROM nvcr.io/nvidia/pytorch:25.10-py3@sha256:42263b2424fc237b34c4fc4a91c30d603c57eed36e37d31ff6d9a4f1f801edee

# The first block undoes settings of the base image that belong to its PyTorch 2.9: a pip constraint file, its libraries
# on the loader path, TF32 forced on, and CUDA 13.0 tools for Triton, which ships its own.
# NVLink SHARP (NVLS) reserves extra GPU memory for every NCCL communicator; the memory figures in the README are
# measured with it off.
ENV PIP_CONSTRAINT= \
    LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=upb \
    TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 \
    TRITON_PTXAS_PATH=/opt/venv/lib/python3.12/site-packages/triton/backends/nvidia/bin/ptxas \
    TRITON_CUOBJDUMP_PATH=/opt/venv/lib/python3.12/site-packages/triton/backends/nvidia/bin/cuobjdump \
    TRITON_NVDISASM_PATH=/opt/venv/lib/python3.12/site-packages/triton/backends/nvidia/bin/nvdisasm \
    TRITON_CUDACRT_PATH=/opt/venv/lib/python3.12/site-packages/triton/backends/nvidia/include \
    TRITON_CUDART_PATH=/opt/venv/lib/python3.12/site-packages/triton/backends/nvidia/include \
    TRITON_CUPTI_PATH=/opt/venv/lib/python3.12/site-packages/triton/backends/nvidia/include \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTORCH_ALLOC_CONF=expandable_segments:True \
    NCCL_ALGO=^NVLS \
    NCCL_NVLS_ENABLE=0 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

RUN apt-get -qq update && \
    DEBIAN_FRONTEND=noninteractive apt-get -qq install -y --no-install-recommends \
    ca-certificates git ffmpeg python3.12-venv && \
    rm -rf /var/lib/apt/lists/*

# PyTorch and cuDNN's Python frontend load the cuDNN of the lock file; drop the base image's 9.14 so nothing picks it up.
RUN rm -f "/usr/lib/$(uname -m)-linux-gnu"/libcudnn* && ldconfig

COPY requirements.lock /tmp/requirements.lock
COPY wheels/ /tmp/wheels/
RUN /usr/bin/python3.12 -m venv /opt/venv && \
    pip install pip==26.2.2 && \
    pip install --no-deps -r /tmp/requirements.lock && \
    pip install --no-deps --no-index /tmp/wheels/causal_conv1d-1.7.0-cp312-cp312-linux_x86_64.whl \
    /tmp/wheels/sageattention-2.2.0+sm90-cp312-cp312-linux_x86_64.whl && \
    pip install --no-deps --no-build-isolation \
    "quack-kernels @ git+https://github.com/Dao-AILab/quack.git@41b9b43444dc568991a4ca0542eb769d12ac100b" && \
    rm -rf /tmp/requirements.lock /tmp/wheels && \
    pip check && \
    python -c 'import torch, cudnn; v = (torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), cudnn.backend_version()); print(v); assert v == ("2.16.0+cu132", "13.2", 92801, 92801), v'

# Not root. Kernel caches go to $HOME, which any uid can write, so that `docker run --user "$(id -u):$(id -g)"` works and
# the files written to a mounted directory belong to you.
RUN groupadd --gid 10001 appuser && \
    useradd --uid 10001 --gid 10001 --no-create-home --home-dir /home/appuser --shell /usr/sbin/nologin appuser && \
    install -d -m 1777 -o appuser -g appuser /home/appuser
ENV HOME=/home/appuser

WORKDIR /workspace

# Code is NOT baked into the image — mount it at runtime:
#   docker run --gpus all --ipc host --user "$(id -u):$(id -g)" -v /path/to/MAGI-2:/workspace ...
# See README.md for details.

ARG BUILD_INFO=unknown
RUN printf '%s\n' "${BUILD_INFO}" > /etc/magi2-build-info

USER appuser:appuser

CMD ["bash"]
