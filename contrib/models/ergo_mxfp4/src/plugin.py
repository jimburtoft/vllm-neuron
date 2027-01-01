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
    from .prefill_chunk_align import apply as _prefill_chunk_align

    _prefill_chunk_align()
    _register_dspark_draft()
    _maybe_log_drafts()


def _maybe_log_drafts() -> None:
    """``ERGO_DSPARK_LOG=<n>``: log the first n draft proposals (target tokens in, drafts out) on TP rank 0. Wraps the
    DFlash proposer outside the compiled graph, so it changes no NEFF."""
    import os

    n = int(os.environ.get("ERGO_DSPARK_LOG", "0") or 0)
    if n <= 0:
        return
    try:
        from vllm_neuron.vllm.spec_decode import dflash as _dflash
    except Exception:  # noqa: BLE001
        return
    P = _dflash.DFlashProposer
    if getattr(P.propose, "_ergo_log", False):
        return
    orig = P.propose
    state = {"n": 0}

    def propose(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        if not kwargs.get("is_warmup", False) and state["n"] < n:
            try:
                from vllm.distributed import get_tensor_model_parallel_rank

                if get_tensor_model_parallel_rank() == 0:
                    state["n"] += 1
                    raw = kwargs.get("raw_sampled_token_ids")
                    pos = kwargs.get("target_positions")
                    li = kwargs.get("last_token_indices")
                    print(f"[ergo-dspark] step {state['n']}: sampled {raw.cpu().tolist() if raw is not None else None} "
                          f"bonus_pos {pos.cpu()[li.cpu()].tolist() if pos is not None and li is not None else None} "
                          f"drafts {out[1].cpu().tolist()}", flush=True)
            except Exception as e:  # noqa: BLE001
                print("[ergo-dspark] log failed", e, flush=True)
        return out

    propose._ergo_log = True  # type: ignore[attr-defined]
    P.propose = propose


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
