# SPDX-License-Identifier: Apache-2.0
"""Opt-in host-side step tracer (``VLLM_NEURON_STEP_TRACE=<path prefix>``, unset = off).

Writes one JSON line per event to ``<prefix>.<role>.<pid>.jsonl`` with wall-clock
nanoseconds (``time.time_ns``) so lines from the engine-core process and the worker
processes can be merged on one time axis. Used to attribute host time around
prefill steps; it never changes behaviour.
"""

import json
import os
import threading
import time

_PREFIX = os.environ.get("VLLM_NEURON_STEP_TRACE") or None
_lock = threading.Lock()
_files: dict = {}


def enabled() -> bool:
    return _PREFIX is not None


def now() -> int:
    return time.time_ns()


def emit(role: str, event: str, **fields) -> None:
    if _PREFIX is None:
        return
    fields["ev"] = event
    fields["tid"] = threading.current_thread().name
    fields.setdefault("t", time.time_ns())
    line = json.dumps(fields, separators=(",", ":"), default=str)
    with _lock:
        f = _files.get(role)
        if f is None:
            f = open(f"{_PREFIX}.{role}.{os.getpid()}.jsonl", "a", buffering=1 << 16)
            _files[role] = f
        f.write(line + "\n")
        if event in ("flush",):
            f.flush()


def flush() -> None:
    with _lock:
        for f in _files.values():
            f.flush()
