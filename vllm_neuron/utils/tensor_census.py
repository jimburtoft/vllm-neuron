# SPDX-License-Identifier: Apache-2.0
"""Debug-only tracker of live NEFF output tensors (VLLM_NEURON_TENSOR_CENSUS=<dir>).

Wraps ``libtorch_neuronx_lite.compile.native_backend._lite_execute`` and keeps a
weakref to every non-aliased output tensor it returns, tagged with the NEFF
cache key and the output index. Every ``VLLM_NEURON_TENSOR_CENSUS_PERIOD_S``
seconds (default 20) the worker appends one JSON line per rank with the live
outputs grouped by (neff, output index, shape, dtype): count and bytes. A group
that keeps growing under load is a tensor that something on the host retains.
Cost: one weakref per output per execution, plus one pass over the live set per
period (no gc walk). Off by default.
"""

from __future__ import annotations

import json
import os
import time
import weakref
from collections import defaultdict

_DIR = os.environ.get("VLLM_NEURON_TENSOR_CENSUS")
_PERIOD = float(os.environ.get("VLLM_NEURON_TENSOR_CENSUS_PERIOD_S", "20"))
_live: dict[int, tuple] = {}
_last = 0.0
_steps = 0
_installed = False


def enabled() -> bool:
    return bool(_DIR)


def _drop(key: int) -> None:
    _live.pop(key, None)


def install() -> None:
    """Patch ``_lite_execute`` once per process (no-op when disabled)."""
    global _installed
    if not _DIR or _installed:
        return
    from libtorch_neuronx_lite.compile import native_backend as nb

    orig = nb._lite_execute

    def _tracked(artifact, inputs):
        outs = orig(artifact, inputs)
        key = str(getattr(artifact, "cache_key", "?"))[:16]
        for i, t in enumerate(outs):
            try:
                if t.device.type in ("cpu", "meta"):
                    continue
                nbytes = t.untyped_storage().nbytes()
                k = id(t)
                _live[k] = (weakref.ref(t, lambda _r, k=k: _drop(k)), key, i, tuple(t.shape), str(t.dtype), nbytes)
            except Exception:
                pass
        return outs

    nb._lite_execute = _tracked
    _installed = True


def maybe_census(rank: int, tag: str = "", force: bool = False) -> None:
    global _last, _steps
    if not _DIR:
        return
    install()
    _steps += 1
    now = time.time()
    if not force and now - _last < _PERIOD:
        return
    _last = now
    groups: dict = defaultdict(lambda: [0, 0])
    for ref, key, i, shape, dtype, nbytes in list(_live.values()):
        if ref() is None:
            continue
        g = groups[(key, i, shape, dtype)]
        g[0] += 1
        g[1] += nbytes
    rows = sorted(groups.items(), key=lambda kv: -kv[1][1])
    rec = {"t": now, "tag": tag, "step": _steps, "live": len(_live),
           "total_bytes": sum(v[1] for _, v in rows),
           "top": [{"neff": k[0], "out": k[1], "shape": list(k[2]), "dtype": k[3], "n": v[0], "bytes": v[1]}
                   for k, v in rows[:20]]}
    os.makedirs(_DIR, exist_ok=True)
    with open(os.path.join(_DIR, f"census_rank{rank}.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
