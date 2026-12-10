# SPDX-License-Identifier: Apache-2.0
"""Stable output buffers for libtorch-neuronx-lite graph executions (VLLM_NEURON_STABLE_H2D).

``libtorch_neuronx_lite.compile.native_backend._lite_execute`` allocates every
non-aliased graph output with ``torch.empty`` on each call, so each execution
of a graph sees new output addresses. Small outputs (sampled tokens, accepted
counts, draft ids) are the majority. This module swaps the allocation for a
ring of ``VLLM_NEURON_STABLE_OUT_DEPTH`` (default 8) persistent buffers per
(graph, output index), for outputs up to ``VLLM_NEURON_STABLE_OUT_MAX_NUMEL``
(default 256) elements, at most ``VLLM_NEURON_STABLE_OUT_MAX_SITES`` (64) rings (LRU). A buffer is reused only after ``depth`` further executions of the
same graph; the runner keeps at most a few steps of outputs alive (async
futures), so the depth must exceed that.

Installed by ``install()``, which the runner calls when VLLM_NEURON_STABLE_H2D=1
and VLLM_NEURON_STABLE_OUT=1. The patch replaces only the output allocation
inside ``_lite_execute`` by wrapping ``torch.empty`` for the duration of the call.
"""

from __future__ import annotations

import os
import threading

import torch

_installed = False
_state = threading.local()


def install() -> bool:
    global _installed
    if _installed:
        return True
    try:
        import libtorch_neuronx_lite.compile.native_backend as nb
    except Exception:
        return False
    depth = int(os.environ.get("VLLM_NEURON_STABLE_OUT_DEPTH", "8"))
    max_numel = int(os.environ.get("VLLM_NEURON_STABLE_OUT_MAX_NUMEL", "256"))
    max_sites = int(os.environ.get("VLLM_NEURON_STABLE_OUT_MAX_SITES", "64"))
    from collections import OrderedDict

    rings: "OrderedDict[tuple, list]" = OrderedDict()
    lock = threading.Lock()
    orig_execute = nb._lite_execute
    real_empty = torch.empty

    def ring_empty(*shape, dtype=None, device=None, **kw):
        key_base = getattr(_state, "key", None)
        if key_base is None or device is None or kw:
            return real_empty(*shape, dtype=dtype, device=device, **kw)
        shp = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else tuple(shape)
        n = 1
        for d in shp:
            n *= d
        idx = _state.idx
        _state.idx += 1
        if n > max_numel or torch.device(device).type == "cpu":
            return real_empty(shp, dtype=dtype, device=device)
        key = (key_base, idx, shp, dtype)
        with lock:
            ring = rings.get(key)
            if ring is None:
                if len(rings) >= max_sites:
                    rings.popitem(last=False)
                ring = rings[key] = [[], 0]
            else:
                rings.move_to_end(key)
            bufs, i = ring
            if len(bufs) < depth:
                from vllm_neuron.utils.stable_h2d import arena_alloc

                b = arena_alloc(shp, dtype, device)
                bufs.append(b)
            else:
                b = bufs[i]
            ring[1] = (i + 1) % depth
        return b

    def execute(artifact, inputs):
        from vllm_neuron.utils.stable_h2d import get_stable_h2d

        if get_stable_h2d() is None or torch.compiler.is_compiling():
            _state.key = None
            return orig_execute(artifact, inputs)
        _state.key = getattr(artifact, "cache_key", None)
        _state.idx = 0
        try:
            return orig_execute(artifact, inputs)
        finally:
            _state.key = None

    class _TorchProxy:
        """``torch`` for native_backend: ``empty`` goes through the ring when a
        stable execution is active on this thread; everything else is torch."""

        def __getattr__(self, name):
            return getattr(torch, name)

        @staticmethod
        def empty(*a, **k):
            return ring_empty(*a, **k)

    nb.torch = _TorchProxy()
    nb._lite_execute = execute
    _installed = True
    return True
