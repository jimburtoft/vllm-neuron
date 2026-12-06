# SPDX-License-Identifier: Apache-2.0
"""Skip vLLM's torchcodec audio backend when torchcodec cannot load.

vLLM 0.32's ``load_audio`` (``backend="auto"``) tries torchcodec first, then
soundfile, then PyAV. ``vllm.multimodal.media.audio`` imports
``torchcodec.decoders.AudioDecoder`` at import time, and that import succeeds when
the torchcodec wheel is installed, even without a system FFmpeg. The FFmpeg-backed
core is loaded only when an ``AudioDecoder`` is built, so on a host without FFmpeg
(the Neuron DLAMI vLLM environments) *every* request tries to load libtorchcodec
for each supported FFmpeg version, fails, logs a warning and falls back to
soundfile. On trn2.3xlarge that costs about 7 ms of API-server CPU per request vs
0.16 ms for soundfile (a 2 s WAV clip), which caps a short-clip ASR server at
~385 req/s instead of ~510.

The patch probes the torchcodec core once per process. If it does not load, it
sets the module's ``AudioDecoder`` to ``None``, so ``load_audio_torchcodec`` raises
the backend-unavailable ``ImportError`` at once and ``auto`` goes straight to
soundfile. It logs the reason once, and keeps only the first of the per-request
"torchcodec unavailable" fallback warnings (a log line per request costs
API-server time too). An explicit ``audio_backend`` and hosts where
torchcodec works are unchanged. ``VLLM_NEURON_AUDIO_TORCHCODEC_PROBE=0`` turns the
patch off.
"""

import logging
import os

from vllm.logger import init_logger

logger = init_logger(__name__)

_applied = False

_FALLBACK_PREFIX = "torchcodec unavailable"


class _FirstFallbackOnly(logging.Filter):
    """Pass the first per-request torchcodec fallback warning, drop the rest."""

    def __init__(self) -> None:
        super().__init__()
        self._seen = False

    def filter(self, record: logging.LogRecord) -> bool:
        if not str(record.msg).startswith(_FALLBACK_PREFIX):
            return True
        if self._seen:
            return False
        self._seen = True
        return True


def _torchcodec_core_loads() -> tuple[bool, str]:
    """Whether torchcodec's FFmpeg-backed core library loads in this process.

    torchcodec tries the core once when ``torchcodec._core.ops`` is imported and
    records the result in ``_FFMPEG_AVAILABLE``; ``load_core_libraries`` raises
    the reason when it does not load.
    """
    try:
        from torchcodec._core import ops
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
    available = getattr(ops, "_FFMPEG_AVAILABLE", None)
    if available is None or available:
        return True, ""
    try:
        ops.load_core_libraries()
        return True, ""
    except Exception as exc:
        first = (str(exc).splitlines() or [""])[0]
        return False, f"{type(exc).__name__}: {first[:200]}"


def apply_audio_backend_patch() -> None:
    """Disable vLLM's torchcodec audio path when its core cannot load (idempotent)."""
    global _applied
    if _applied:
        return
    _applied = True
    if os.environ.get("VLLM_NEURON_AUDIO_TORCHCODEC_PROBE", "").strip() == "0":
        return
    try:
        from vllm.multimodal.media import audio as audio_mod
    except Exception:
        return
    if getattr(audio_mod, "AudioDecoder", None) is None:
        return
    ok, reason = _torchcodec_core_loads()
    if ok:
        return
    audio_mod.AudioDecoder = None
    audio_logger = getattr(audio_mod, "logger", None)
    if isinstance(audio_logger, logging.Logger):
        audio_logger.addFilter(_FirstFallbackOnly())
    if getattr(audio_mod, "_torchcodec_import_exc", None) is None:
        audio_mod._torchcodec_import_exc = ImportError(reason)
    logger.info(
        "torchcodec is installed but its FFmpeg core does not load (%s); audio "
        "decoding uses soundfile/PyAV without a per-request torchcodec attempt.",
        reason,
    )
