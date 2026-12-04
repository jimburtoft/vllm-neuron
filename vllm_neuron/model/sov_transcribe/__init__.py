# SPDX-License-Identifier: Apache-2.0
# Lazy exports: the vLLM general-plugin hook imports .configuration at plugin
# load time, so this package must not import the factory (and the vLLM
# multimodal modules) on import.
import importlib as _importlib

_EXPORTS = {
    "SovereignAITranscribeConfig": ".configuration",
    "SovereignAITranscribeForConditionalGeneration": ".factory",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(_importlib.import_module(_EXPORTS[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
