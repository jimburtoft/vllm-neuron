# SPDX-License-Identifier: Apache-2.0
"""Stable device addresses for small per-step host-to-device inputs.

Each decode step copies a dozen small integer tensors (token ids, positions, slot
mapping, block tables, sequence lengths) from the host to the device. A fresh
device allocation per copy gives each execution a new set of input addresses.
The Neuron runtime keys its static IO DMA rings on those addresses. When the
graphs in rotation produce more address sets than the ring cache holds, the
rings are rebuilt on every execution (~2 rings and ~37 DMA allocations per
graph, several ms of host time per step on the SDK 2.34 runtime path).

``StableH2D.to(tensor, device)`` writes the tensor into one of ``depth``
persistent device buffers reserved for its (call site, shape, dtype), so each
graph sees a small fixed set of input address sets. ``depth`` must exceed the
number of executions that can still read a buffer (in-flight async steps); the
default 8 covers the batch queue of 2 with room for draft and verify rounds.

Enable with ``VLLM_NEURON_STABLE_H2D=1`` (``VLLM_NEURON_STABLE_H2D_DEPTH``,
default 8; ``VLLM_NEURON_STABLE_H2D_MAX_NUMEL``, default 1024;
``VLLM_NEURON_STABLE_H2D_MAX_SITES``, default 128). Off by default.

Only decode-sized tensors qualify (prefill chunks vary in length on every
request, so a ring per shape would grow without bound). The number of
(site, shape) rings is capped; the least recently used ring is dropped first.
"""

from __future__ import annotations

import os
import sys
import threading
from collections import OrderedDict

import torch

_INT_DTYPES = {
    torch.float32,  # sampling params [top_k, top_p, temperature]
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
    torch.bool,
}


class _Arena:
    """One contiguous device allocation that the stable buffers are carved from.

    Carving keeps the long-lived small buffers out of the general allocator, so
    they cannot fragment the free space that large transient tensors (prefill
    activations of hundreds of MB) need. ``VLLM_NEURON_STABLE_ARENA_MB`` sets the
    size (default 32). When the arena is full, ``alloc`` returns None and the
    caller falls back to a plain allocation. Experimental, off unless
    ``VLLM_NEURON_STABLE_ARENA=1``: on trn2 / SDK 2.34 the first request hung
    (sample_tokens RPC timeout) with arena-carved buffers.
    """

    _ALIGN = 512

    def __init__(self, device, nbytes: int):
        self.base = torch.empty(nbytes, dtype=torch.uint8).to(device)
        self.size = nbytes
        self.off = 0
        self.lock = threading.Lock()

    def alloc(self, shape, dtype) -> torch.Tensor | None:
        n = 1
        for d in shape:
            n *= d
        nbytes = max(1, n) * torch.empty((), dtype=dtype).element_size()
        with self.lock:
            off = (self.off + self._ALIGN - 1) // self._ALIGN * self._ALIGN
            if off + nbytes > self.size:
                return None
            self.off = off + nbytes
        return self.base[off : off + nbytes].view(dtype)[:n].view(shape)


_ARENAS: dict[str, _Arena] = {}
_ARENA_LOCK = threading.Lock()


def arena_alloc(shape, dtype, device) -> torch.Tensor:
    """A persistent buffer from the per-device arena, or a plain allocation if full."""
    if os.environ.get("VLLM_NEURON_STABLE_ARENA", "0") != "1":
        return torch.empty(tuple(shape), dtype=dtype).to(device)
    key = str(device)
    with _ARENA_LOCK:
        a = _ARENAS.get(key)
        if a is None:
            mb = int(os.environ.get("VLLM_NEURON_STABLE_ARENA_MB", "32"))
            a = _ARENAS[key] = _Arena(device, mb << 20)
    t = a.alloc(tuple(shape), dtype)
    if t is None:
        t = torch.empty(tuple(shape), dtype=dtype).to(device)
    return t


class StableH2D:
    """Ring of persistent device buffers per (call site, shape, dtype, device)."""

    def __init__(self, depth: int = 8, max_numel: int = 1024, max_sites: int = 256):
        self.depth = max(2, depth)
        self.max_numel = max_numel
        self.max_sites = max(1, max_sites)
        self._rings: "OrderedDict[tuple, list]" = OrderedDict()
        self._lock = threading.Lock()

    def eligible(self, t: torch.Tensor) -> bool:
        return (
            t.device.type == "cpu"
            and t.dtype in _INT_DTYPES
            and t.numel() <= self.max_numel
        )

    def to(self, t: torch.Tensor, device: torch.device | str, site: str | None = None) -> torch.Tensor:
        """Return ``t`` on ``device`` in a persistent buffer (or a plain copy if ineligible)."""
        device = torch.device(device)
        if device.type == "cpu" or not self.eligible(t):
            return t.to(device)
        if site is None:
            f = sys._getframe(1)
            site = f"{f.f_code.co_filename}:{f.f_lineno}"
        key = (site, tuple(t.shape), t.dtype, str(device))
        with self._lock:
            ring = self._rings.get(key)
            if ring is None:
                if len(self._rings) >= self.max_sites:
                    self._rings.popitem(last=False)
                ring = self._rings[key] = [[], 0]
            else:
                self._rings.move_to_end(key)
            bufs, i = ring
            if len(bufs) < self.depth:
                buf = arena_alloc(t.shape, t.dtype, device)
                bufs.append(buf)
            else:
                buf = bufs[i]
            ring[1] = (i + 1) % self.depth
        buf.copy_(t if t.is_contiguous() else t.contiguous())
        return buf

    @property
    def num_sites(self) -> int:
        return len(self._rings)


_INSTANCE: StableH2D | None = None
# VLLM_NEURON_STABLE_H2D_FILE=<path>: benchmarking toggle; the buffers are used
# only while <path> exists (checked every 256 calls). Unset: always on.
_TOGGLE = os.environ.get("VLLM_NEURON_STABLE_H2D_FILE")
_toggle_state = [True, 0]


def _toggle_on() -> bool:
    if not _TOGGLE:
        return True
    _toggle_state[1] += 1
    if _toggle_state[1] & 255 == 1:
        _toggle_state[0] = os.path.exists(_TOGGLE)
    return _toggle_state[0]


def get_stable_h2d() -> StableH2D | None:
    """The process-wide instance, or None when VLLM_NEURON_STABLE_H2D is off."""
    global _INSTANCE
    if os.environ.get("VLLM_NEURON_STABLE_H2D", "0") != "1" or not _toggle_on():
        return None
    if _INSTANCE is None:
        if os.environ.get("VLLM_NEURON_STABLE_OUT", "1") == "1":
            from vllm_neuron.utils.stable_out import install

            install()
        _INSTANCE = StableH2D(
            depth=int(os.environ.get("VLLM_NEURON_STABLE_H2D_DEPTH", "8")),
            max_numel=int(os.environ.get("VLLM_NEURON_STABLE_H2D_MAX_NUMEL", "1024")),
            max_sites=int(os.environ.get("VLLM_NEURON_STABLE_H2D_MAX_SITES", "128")),
        )
    return _INSTANCE


def stable_to(t: torch.Tensor, device) -> torch.Tensor:
    """``t.to(device)`` through the stable buffers when enabled; a plain ``.to`` otherwise."""
    s = get_stable_h2d()
    if s is None or torch.compiler.is_compiling():
        return t.to(device)
    f = sys._getframe(1)
    return s.to(t, device, site=f"{f.f_code.co_filename}:{f.f_lineno}")


def stable_full(shape, value, dtype, device) -> torch.Tensor:
    """``torch.full(shape, value, dtype=dtype, device=device)`` in a stable buffer when enabled."""
    s = get_stable_h2d()
    if s is None or torch.compiler.is_compiling() or torch.device(device).type == "cpu":
        return torch.full(shape, value, dtype=dtype, device=device)
    f = sys._getframe(1)
    return s.to(torch.full(shape, value, dtype=dtype), device, site=f"{f.f_code.co_filename}:{f.f_lineno}")


def stable_tensor(data, dtype, device) -> torch.Tensor:
    """``torch.tensor(data, dtype=dtype, device=device)`` in a stable buffer when enabled."""
    s = get_stable_h2d()
    if s is None or torch.compiler.is_compiling() or torch.device(device).type == "cpu":
        return torch.tensor(data, dtype=dtype, device=device)
    f = sys._getframe(1)
    return s.to(torch.tensor(data, dtype=dtype), device, site=f"{f.f_code.co_filename}:{f.f_lineno}")
