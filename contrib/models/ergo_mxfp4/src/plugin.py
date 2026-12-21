# SPDX-License-Identifier: Apache-2.0
"""Register Ergo (MXFP4 release) with vLLM Neuron.

Installed as a ``vllm.general_plugins`` entry point (``pyproject.toml`` in the folder above), so vLLM calls
:func:`register` in every process it starts: the API server, the engine core and each Neuron worker. It:

1. Registers a minimal HF ``ErgoConfig`` / tokenizer mapping for ``model_type: ergo`` (transformers < 5.25 does not
   know it; see :mod:`.hf_config`).
2. Registers the architecture with vLLM's ``ModelRegistry``:

   * ``ErgoMxfp4ForCausalLM`` always. Select it with
     ``--hf-overrides '{"architectures": ["ErgoMxfp4ForCausalLM"]}'``. This name cannot collide with another Ergo
     contrib installed in the same environment.
   * ``ErgoForCausalLM`` (the name in the checkpoint's ``config.json``) unless ``ERGO_MXFP4_REGISTER_DEFAULT=0``.
     If two Ergo contribs are installed, the one whose plugin loads last owns this name; set the variable to 0 and
     use the override above.

4. Registers the DSpark draft (``Amazon-FMR/Ergo-dspark``) for ``--speculative-config '{"method": "dflash", ...}'``
   (:mod:`.dspark`).
3. Rounds the trimmed sliding-window decode block table to ``lnc * P_MAX`` (:mod:`.swa_lnc_rounding`,
   vllm-neuron issue #307); without it every decode graph fails to compile at LNC 2.

Kept import-light: vLLM imports this module in every process at startup.
"""

import os

ARCH = "ErgoMxfp4ForCausalLM"
DEFAULT_ARCH = "ErgoForCausalLM"
_TARGET = "ergo_mxfp4_neuron.model:ErgoForCausalLM"


def register() -> None:
    from .hf_config import apply_ergo_config_patch

    apply_ergo_config_patch()

    from vllm import ModelRegistry

    names = [ARCH]
    if os.environ.get("ERGO_MXFP4_REGISTER_DEFAULT", "1") == "1":
        names.append(DEFAULT_ARCH)
    for name in names:
        ModelRegistry.register_model(name, _TARGET)

    from .swa_lnc_rounding import apply as _swa_lnc_rounding

    _swa_lnc_rounding()
    _register_dspark_draft()


def _register_dspark_draft() -> None:
    """DSpark draft (``Amazon-FMR/Ergo-dspark``) served as ``method: dflash``: vLLM names it
    ``DFlashDSparkDraftModel``; register that name with vLLM and with vllm-neuron's model list."""
    from vllm import ModelRegistry

    ModelRegistry.register_model("DFlashDSparkDraftModel", "ergo_mxfp4_neuron.dspark:ErgoDSparkDraft")
    try:
        from vllm_neuron.model import registry
    except Exception:  # noqa: BLE001
        return
    if getattr(registry.get_models, "_ergo_dspark", False):
        return
    original = registry.get_models

    def get_models():
        from .dspark import ARCHITECTURE, ErgoDSparkDraft

        return [m for m in original() if m[0] != ARCHITECTURE] + [(ARCHITECTURE, ErgoDSparkDraft)]

    get_models._ergo_dspark = True  # type: ignore[attr-defined]
    registry.get_models = get_models
    # the DFlash proposer imported get_models by name: point it at the wrapper too
    try:
        from vllm_neuron.vllm.spec_decode import dflash as _dflash

        _dflash.get_models = get_models
    except Exception:  # noqa: BLE001 - no spec-decode module (older plugin)
        pass
