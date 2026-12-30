# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""Running the transformer on GPUs that do not hold it: the INT4 experts, 90% of the weights, wait in page-locked host
memory and are copied to the GPU as the layers run. The other weights stay on the GPU, unless the sequence is too long for
that: then they are streamed as well (:class:`LayerStreamer`).

Every rank streams its own share, the experts of its MoE heads (:class:`inference.model.magi2.MultiHeadMoE`), so a layer
takes 7.05 GB over the number of GPUs, on each of them. The layers run in the same order at every step, so what is needed
next is always known, and each layer has a home:

* the GPU: copied once;
* the host: copied to the GPU at every step.

A few live on the GPU, fewer if the longest sequence leaves no room for them. The host holds all the others, so the disk is
read once, at the start. The layers of a home are spread evenly, so that the copies have the compute time of the layers in
between to hide in.

One thread reads the layers into the host slots, one copies them into the GPU's ring of slots ahead of the model, wrapping
around into the next step (and request). A layer's bytes are read as they are; the kernels take them in that form
(:class:`inference.model.experts_int4.Int4Weight`)."""

from __future__ import annotations

import itertools
import json
import math
import mmap
import os
import queue
import struct
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Iterator, Optional, Sequence

import torch

from inference.common.magi2_config import OffloadConfig
from inference.infra import parallel
from inference.model.experts_int4 import Int4Weight
from inference.utils import print_rank_0

# GPU memory a forward takes next to the weights and the slots: fixed, and per row of a rank. Measured on H100 with 1, 2 and
# 4 GPUs, up to 680k rows per GPU (30 s at 720p and 25 fps).
_PEAK_BYTES, _PEAK_BYTES_PER_ROW = 5.0e9, 0.077e6
# What the Wan2.2 VAE takes to decode with the transformer in place: split over the ranks, and on rank 0 per token of the
# whole clip, for the frames it collects. An upper bound of the measurements at 540p and 720p, up to 30 s.
_DECODE_BYTES, _DECODE_BYTES_PER_TOKEN = 14.5e9, 0.027e6
_MARGIN_BYTES = 2e9
# Layers that stay on the GPU by default, on one GPU and on several, if there is room. More would only save copies that
# are hidden under the compute of a long clip anyway, and leave less room for NCCL and the kernels.
_RESIDENT_LAYERS = (1, 5)
_BLOCK = 4096  # alignment of direct I/O
_ALIGN = 256  # of a weight in the slot of its layer
_CHUNK = 16 << 20
_DTYPES = {"U8": torch.uint8, "BF16": torch.bfloat16}
# Free host memory the experts of every layer (254 GB, over all ranks) and the rest of the processes need.
_MIN_HOST_BYTES = 380e9


def _available_host_bytes() -> int:
    """MemAvailable of /proc/meminfo: what can be allocated without swapping."""
    with open("/proc/meminfo") as meminfo:
        for line in meminfo:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("no MemAvailable in /proc/meminfo")


def _check_host_memory() -> None:
    """On every rank, before any of them takes its share."""
    available = _available_host_bytes()
    parallel.barrier()
    assert available >= _MIN_HOST_BYTES, (
        f"offload needs {_MIN_HOST_BYTES / 1e9:.0f} GB of free host memory, {available / 1e9:.0f} GB are available"
    )


@dataclass
class _Extent:
    """This rank's part of a layer's expert tensors: one run of the shard per tensor, widened to whole blocks and packed
    one after the other."""

    path: str
    size: int
    runs: list[tuple[int, int, int]]  # (offset in the shard, offset in the slot, bytes)
    tensors: dict[str, tuple[int, torch.dtype, list[int]]]  # name -> (offset in the slot, dtype, shape)


def _extent(path: str, names: list[str], heads: slice) -> _Extent:
    """``heads``: the rows of the tensors to keep."""
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    runs, tensors, size = [], {}, 0
    for name in names:
        first, last = (8 + length + at for at in header[name]["data_offsets"])
        num_heads, *shape = header[name]["shape"]
        stride = (last - first) // num_heads
        first, last = first + heads.start * stride, first + heads.stop * stride
        start = first // _BLOCK * _BLOCK
        count = -(-(last - start) // _BLOCK) * _BLOCK
        runs.append((start, size, count))
        tensors[name] = (size + first - start, _DTYPES[header[name]["dtype"]], [heads.stop - heads.start, *shape])
        size += count
    return _Extent(path, size, runs, tensors)


class _HostSlot:
    """Page-locked host memory for one layer."""

    def __init__(self, size: int) -> None:
        self.map = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        self.map.madvise(mmap.MADV_HUGEPAGE)
        self.bytes = torch.frombuffer(self.map, dtype=torch.uint8)
        torch.cuda.check_error(torch.cuda.cudart().cudaHostRegister(self.bytes.data_ptr(), size, 0))
        self.copied: Optional[torch.cuda.Event] = None  # the last copy out of it

    def close(self) -> None:
        torch.cuda.cudart().cudaHostUnregister(self.bytes.data_ptr())


@dataclass
class _GpuSlot:
    bytes: torch.Tensor
    ready: Optional[torch.cuda.Event] = None  # the copy into it
    released: Optional[torch.cuda.Event] = None  # the last kernel that read it


@dataclass
class _Layer:
    extent: _Extent
    home: str = "host"
    host: queue.Queue = field(default_factory=lambda: queue.Queue())  # its host slot, once per read
    gpu: Future = field(default_factory=Future)  # its GPU slot, for good


def _spread(items: list[int], count: int) -> set[int]:
    """``count`` of ``items``, evenly spaced."""
    return {item for i, item in enumerate(items) if (i + 1) * count // len(items) > i * count // len(items)}


class ExpertStreamer:
    """The experts of the MoE layers, in their order. Each step calls :meth:`experts` once per layer."""

    def __init__(
        self,
        files: list[tuple[str, dict[str, str]]],
        heads: slice,
        config: OffloadConfig,
        device: torch.device,
        tokens: int = 0,
        make_room: Callable[[], None] = lambda: None,
    ) -> None:
        """files: every MoE layer's shard and its expert tensors, {"w13_q": name, ...}. heads: this rank's.
        tokens: the longest sequence to leave room for when ``config.gpu_layers`` is None. Every other weight must be on
        the GPU already; make_room() is called, on every rank, if there is no room for the sequence next to them."""
        _check_host_memory()
        self.device, self.config = device, config
        self.layers = [_Layer(_extent(path, list(names.values()), heads)) for path, names in files]
        self.names = [names for _, names in files]
        self.size = max(layer.extent.size for layer in self.layers)
        self._place(config.gpu_layers or self._fit(tokens, make_room) or self._fit(tokens))

        ring = [i for i, layer in enumerate(self.layers) if layer.home != "gpu"]
        homes = [layer.home for layer in self.layers]
        slots = homes.count("gpu") + (config.gpu_ring if ring else 0)
        memory = [_GpuSlot(torch.empty(self.size, dtype=torch.uint8, device=device)) for _ in range(slots)]
        self._own = {i: memory.pop() for i, home in enumerate(homes) if home == "gpu"}
        self._free_gpu: queue.Queue = queue.Queue()
        for slot in memory:
            self._free_gpu.put(slot)
        self._ready: queue.Queue = queue.Queue()  # (layer, slot) of the copies into the ring, in their order
        self._free_host: queue.Queue = queue.Queue()
        self._host_slots: list[_HostSlot] = []
        self._next = 0
        self._waits: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self.read_bytes, self.read_seconds = 0, 0.0

        self._error: Optional[BaseException] = None
        self._closed = threading.Event()
        self._io = ThreadPoolExecutor(config.io_threads, thread_name_prefix="offload-io")
        work = (self._pin, self._read_layers, lambda: self._copy_layers(ring))
        self._threads = [threading.Thread(target=self._guard, args=(w,), daemon=True) for w in work]
        for thread in self._threads:
            thread.start()
        print_rank_0(
            f"[offload] {len(homes)} expert layers, {self.size / 1e9:.2f} GB each on each of {parallel.world_size()} "
            f"GPUs: {homes.count('gpu')} stay on the GPU, {homes.count('host')} are streamed from the host; {slots} GPU "
            f"slots, {self._num_host} host slots"
        )

    def _fit(self, tokens: int, make_room: Optional[Callable[[], None]] = None) -> int:
        """The GPU slots to take: the ring and the resident layers, or as many as there is room for next to this rank's
        share of ``tokens`` rows on the fullest GPU. 0 after calling ``make_room`` because not even the ring fits."""
        torch.cuda.empty_cache()
        free = parallel.min_over_ranks(torch.cuda.mem_get_info(self.device)[0])
        rows = -(-tokens // parallel.world_size())
        needed = _MARGIN_BYTES + max(
            _PEAK_BYTES + _PEAK_BYTES_PER_ROW * rows,
            _DECODE_BYTES / parallel.world_size() + _DECODE_BYTES_PER_TOKEN * tokens,
        )
        slots = int((free - needed) // self.size)
        if slots < self.config.gpu_ring and make_room is not None:
            make_room()
            return 0
        if slots < self.config.gpu_ring:
            raise ValueError(
                f"{tokens} tokens on {parallel.world_size()} GPUs need about {needed / 1e9:.0f} GB on each next to "
                f"{self.config.gpu_ring} slots of {self.size / 1e9:.1f} GB, {free / 1e9:.0f} GB are free: ask for a "
                f"shorter or smaller clip, or use more GPUs"
            )
        resident = _RESIDENT_LAYERS[parallel.world_size() > 1]
        return min(slots, self.config.gpu_ring + resident, len(self.layers))

    def _place(self, gpu_layers: int) -> None:
        """Give every layer its home, within ``gpu_layers`` slots, the ring included."""
        ring, everything = self.config.gpu_ring, list(range(len(self.layers)))
        on_gpu = len(everything) if gpu_layers >= len(everything) else gpu_layers - ring
        if on_gpu < 0:
            raise ValueError(f"offload.gpu_layers ({gpu_layers}) must hold the ring of {ring}")
        for i in _spread(everything, on_gpu):
            self.layers[i].home = "gpu"
        # One slot more for the layers that only pass through on their way to the GPU.
        self._num_host = len(everything) - on_gpu + (on_gpu > 0)

    # The threads

    def _guard(self, work) -> None:
        try:
            torch.cuda.set_device(self.device)
            work()
        except BaseException as error:  # noqa: BLE001 - handed to the model's thread
            if self._error is None and not self._closed.is_set():
                self._error = error

    def _get(self, source: queue.Queue):
        while True:
            try:
                return source.get(timeout=0.5)
            except queue.Empty:
                self._check()

    def _check(self) -> None:
        if self._error is not None:
            raise RuntimeError("streaming the experts failed") from self._error
        if self._closed.is_set():
            raise RuntimeError("the expert streamer is closed")

    def _pin(self) -> None:
        """Page-locking takes about as long as the first reads: hand the slots out one by one."""
        for _ in range(self._num_host):
            if self._closed.is_set():
                return
            slot = _HostSlot(self.size)
            self._host_slots.append(slot)
            self._free_host.put(slot)

    def _read_layers(self) -> None:
        """Every layer once: the ones of the host to their slots, the others through one to the GPU."""
        stream = torch.cuda.Stream(self.device)
        for i, layer in enumerate(self.layers):
            slot = self._get(self._free_host)
            if slot.copied is not None:
                slot.copied.synchronize()
            self._read(layer.extent, slot)
            if layer.home == "host":
                layer.host.put(slot)
                continue
            own = self._own[i]
            self._copy(stream, layer.extent, slot, own)
            self._free_host.put(slot)
            layer.gpu.set_result(own)

    def _read(self, extent: _Extent, slot: _HostSlot) -> None:
        began, view = time.perf_counter(), memoryview(slot.map)
        file = os.open(extent.path, os.O_RDONLY | (os.O_DIRECT if self.config.direct_io else 0))
        end = os.fstat(file).st_size

        def read(chunk: tuple[int, int, int]) -> None:
            source, at, count = chunk
            stop = min(at + count, at + end - source)
            while at < stop:
                self._check()
                got = os.preadv(file, [view[at : at + count]], source)
                if got <= 0:
                    raise OSError(f"short read of {extent.path}")
                source, at, count = source + got, at + got, count - got

        chunks = [
            (source + i, at + i, min(_CHUNK, count - i))
            for source, at, count in extent.runs
            for i in range(0, count, _CHUNK)
        ]
        try:
            list(self._io.map(read, chunks))
        finally:
            os.close(file)
        self.read_bytes += extent.size
        self.read_seconds += time.perf_counter() - began

    def _copy(self, stream: torch.cuda.Stream, extent: _Extent, source: _HostSlot, target: _GpuSlot) -> None:
        with torch.cuda.stream(stream):
            if target.released is not None:
                stream.wait_event(target.released)
            target.bytes[: extent.size].copy_(source.bytes[: extent.size], non_blocking=True)
            target.ready = source.copied = stream.record_event()

    def _copy_layers(self, ring: list[int]) -> None:
        stream = torch.cuda.Stream(self.device)
        for i in itertools.cycle(ring):  # nothing if every layer is on the GPU
            layer = self.layers[i]
            target, source = self._get(self._free_gpu), self._get(layer.host)
            self._copy(stream, layer.extent, source, target)
            layer.host.put(source)
            self._ready.put((i, target))

    # The model's thread

    def experts(self, index: int) -> Iterator[tuple[Int4Weight, Int4Weight]]:
        """The (gate / up, down) weights of each of this rank's heads of MoE layer ``index``; they are valid until the iteration
        ends, on the current stream."""
        if index != self._next:
            raise RuntimeError(f"MoE layer {index} asked for its experts, {self._next} is next")
        self._next = (index + 1) % len(self.layers)
        layer, stream = self.layers[index], torch.cuda.current_stream()
        began, slot = self._mark(stream), None
        if layer.home == "gpu":
            while not layer.gpu.done():
                self._check()
                time.sleep(1e-3)
            slot = layer.gpu.result()
        else:
            _, slot = self._get(self._ready)
        stream.wait_event(slot.ready)
        self._waits.append((began, self._mark(stream)))
        try:
            parts = {}
            for part, name in self.names[index].items():
                at, dtype, shape = layer.extent.tensors[name]
                count = math.prod(shape) * dtype.itemsize
                parts[part] = slot.bytes[at : at + count].view(dtype).view(shape)
            for h in range(shape[0]):
                yield tuple(Int4Weight(*(parts[f"{w}_{p}"][h] for p in "qsz")) for w in ("w13", "w2"))
        finally:
            if layer.home != "gpu":
                slot.released = stream.record_event()
                self._free_gpu.put(slot)

    def _mark(self, stream: torch.cuda.Stream) -> torch.cuda.Event:
        event = torch.cuda.Event(enable_timing=True)
        event.record(stream)
        return event

    def report(self) -> str:
        """How long the GPU has waited for weights at each step since the last report, and what to tune the slots by."""
        torch.cuda.synchronize(self.device)
        waits = [a.elapsed_time(b) / 1e3 for a, b in self._waits]
        self._waits, n = [], len(self.layers)
        steps = [sum(waits[i : i + n]) for i in range(0, len(waits), n)]
        speed = self.read_bytes / max(self.read_seconds, 1e-9) / 1e9
        text = f"waited for experts {', '.join(f'{s:.2f}' for s in steps)} s per step"
        if self.read_bytes:
            text += f"; read {self.read_bytes / 1e9:.0f} GB from disk at {speed:.2f} GB/s"
        text += f"; peak GPU memory {torch.cuda.max_memory_allocated(self.device) / 1e9:.1f} GB"
        self.read_bytes, self.read_seconds = 0, 0.0
        return text

    def close(self) -> None:
        self._closed.set()
        for thread in self._threads:
            thread.join()
        self._io.shutdown()
        torch.cuda.synchronize(self.device)
        for slot in self._host_slots:
            slot.close()


class LayerStreamer:
    """All the other weights of the transformer's layers, 37 GB on every GPU, from this process's host memory: for sequences
    that leave no room for them. The layers take turns in two GPU slots, each copied while the one before it runs."""

    def __init__(self, layers: Sequence[torch.nn.Module], device: torch.device) -> None:
        """layers: on the GPU, in the order they run in. Their parameters move to the slots, their buffers stay."""
        if len(layers) % 2:
            raise ValueError(f"two slots take turns over an even number of layers, not {len(layers)}")
        places, sizes = [], []
        for layer in layers:
            at = 0
            for p in layer.parameters():
                places.append((len(sizes), at, p, p.shape))
                at += -(-p.nbytes // _ALIGN) * _ALIGN
            sizes.append(at)
        self._host = [_HostSlot(-(-size // _BLOCK) * _BLOCK) for size in sizes]
        for i, at, p, _ in places:
            self._host[i].bytes[at : at + p.nbytes].copy_(p.data.contiguous().view(-1).view(torch.uint8))
            p.data = p.data.new_empty(0)
        torch.cuda.empty_cache()
        self._gpu = [_GpuSlot(torch.empty(max(sizes), dtype=torch.uint8, device=device)) for _ in range(2)]
        for i, at, p, shape in places:
            p.data = self._gpu[i % 2].bytes[at : at + math.prod(shape) * p.dtype.itemsize].view(p.dtype).view(shape)
        self._sizes, self._stream, self._next = sizes, torch.cuda.Stream(device), 0
        self._copy(0)
        print_rank_0(f"[offload] {len(layers)} layers' other weights are streamed too, {sum(sizes) / 1e9:.0f} GB per GPU")

    def _copy(self, i: int) -> None:
        slot = self._gpu[i % 2]
        with torch.cuda.stream(self._stream):
            if slot.released is not None:
                self._stream.wait_event(slot.released)
            slot.bytes[: self._sizes[i]].copy_(self._host[i].bytes[: self._sizes[i]], non_blocking=True)
            slot.ready = self._stream.record_event()

    def use(self, i: int) -> None:
        """Before layer ``i`` runs on the current stream, and after layer ``i - 1`` did."""
        if i != self._next:
            raise RuntimeError(f"layer {i} asked for its weights, {self._next} is next")
        stream, self._next = torch.cuda.current_stream(), (i + 1) % len(self._sizes)
        stream.wait_event(self._gpu[i % 2].ready)
        self._gpu[1 - i % 2].released = stream.record_event()
        self._copy(self._next)

    def close(self) -> None:
        self._stream.synchronize()
        torch.cuda.synchronize()
        for slot in self._host:
            slot.close()
