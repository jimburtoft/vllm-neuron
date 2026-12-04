# SPDX-License-Identifier: Apache-2.0
"""Probe the torchcodec audio backend one time, not on every request.

vLLM 0.32 ``load_audio`` (``vllm.multimodal.media.audio``) defaults to the "auto" backend:
torchcodec first, then soundfile, then PyAV. When torchcodec is installed but cannot load
its FFmpeg core (no system FFmpeg, as in the Neuron images), ``AudioDecoder`` fails inside
``CDLL`` on every call, ``load_audio_torchcodec`` raises ``ImportError``, and ``load_audio``
logs a warning and falls back. The failed library load is repeated for every request. On
trn2 with Whisper large-v3 at BS=1 it costs about 6.5 ms of API-server time per
``/v1/audio/transcriptions`` request.

This patch wraps ``load_audio_torchcodec``. After the first ``ImportError`` it raises the
same ``ImportError`` at once, so ``load_audio`` goes straight to soundfile. A working
torchcodec is never affected: only an ``ImportError`` (the unavailable case) is remembered.
``load_audio`` calls the backend by its module-global name, so replacing the module
attribute is enough. The fallback warning is kept for the first request only.

The patch applies to every audio model that the API server decodes audio for, for example
Whisper and Qwen3-ASR. It changes only the backend probe, not the decoded samples:
soundfile decodes the audio in both cases.

The remembered failure is permanent for the process, and that is correct. The ``ImportError``
comes from the dynamic load of a system FFmpeg shared library (``libavutil`` and the other
FFmpeg libraries) that is not on the host. Nothing in the server process installs that
library, so a second load in the same process fails in the same way. A load can succeed only
after an operator installs FFmpeg on the host, and the server must restart to use it. The
``ImportError`` is not transient: a network or a disk problem does not cause it.

vLLM without ``load_audio_torchcodec`` (0.29 and earlier) has nothing to patch.
"""

import logging

from vllm.logger import init_logger

from vllm_neuron import envs as neuron_envs

logger = init_logger(__name__)

_MARK = "_neuron_torchcodec_probe_once"
_WARNING_TEXT = "torchcodec unavailable"

_applied = False


class _RepeatFilter(logging.Filter):
    """Drop the per-request torchcodec fallback warning after the first one."""

    def __init__(self) -> None:
        super().__init__()
        self.seen = False

    def filter(self, record: logging.LogRecord) -> bool:
        if _WARNING_TEXT not in str(record.msg):
            return True
        if self.seen:
            return False
        self.seen = True
        return True


def apply_torchcodec_probe_patch() -> None:
    """Remember an unavailable torchcodec backend after its first failure.

    Does nothing on a vLLM without the torchcodec audio backend, or on a second call.

    Example:
        >>> apply_torchcodec_probe_patch()
    """
    global _applied
    if _applied:
        return
    if not neuron_envs.VLLM_NEURON_TORCHCODEC_PROBE_ONCE:
        logger.info(
            "Neuron: torchcodec probe-once patch disabled by VLLM_NEURON_TORCHCODEC_PROBE_ONCE."
        )
        _applied = True
        return
    try:
        from vllm.multimodal.media import audio as audio_media
    except Exception as exc:
        logger.debug("torchcodec probe patch skipped: %s", exc)
        return

    original = getattr(audio_media, "load_audio_torchcodec", None)
    if original is None or getattr(original, _MARK, False):
        _applied = True
        return

    state: dict[str, ImportError] = {}

    def load_audio_torchcodec(*args, **kwargs):
        cached = state.get("unavailable")
        if cached is not None:
            raise ImportError(str(cached)) from cached
        try:
            return original(*args, **kwargs)
        except ImportError as exc:
            state["unavailable"] = exc
            logger.info(
                "Neuron: the torchcodec audio backend is unavailable (%s). Later requests "
                "skip it and decode with soundfile / PyAV.",
                exc,
            )
            raise

    setattr(load_audio_torchcodec, _MARK, True)
    load_audio_torchcodec.__wrapped__ = original  # type: ignore[attr-defined]
    audio_media.load_audio_torchcodec = load_audio_torchcodec
    module_logger = getattr(audio_media, "logger", None)
    if isinstance(module_logger, logging.Logger):
        module_logger.addFilter(_RepeatFilter())
    _applied = True
    logger.debug("Applied the torchcodec probe-once patch")
