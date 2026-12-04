# SPDX-License-Identifier: Apache-2.0
"""Give the bf16 nkilib MoE prefill kernel (moe_cte shard_on_block) a GELU path.

``compute_intermediate_states`` in ``nkilib.core.moe.moe_cte.moe_cte_utils``
applies the gate activation for SiLU, Swish and SquaredReLU only. With GELU or
GELU_Tanh_Approx it never writes the intermediate tile, so the kernel reads
uninitialized SBUF and returns NaN (measured with the public nkilib shipped
with neuronx-cc 2.28). Gemma4 experts use gelu_pytorch_tanh.

:func:`ensure_moe_cte_gelu` builds a copy of that module with the missing
branch, written to a real file because NKI traces from source, and points
``bwmm_shard_on_block`` at the patched function. An nkilib that already
handles GELU is left as is.
"""

import hashlib
import importlib.util
import inspect
import logging
import os
import sys
import tempfile

logger = logging.getLogger(__name__)

_ANCHOR = (
    "            if expert_affinity_T_broadcasted != None and "
    "expert_affinity_multiply_on_I:"
)
_BRANCH = """            elif activation_function in (ActFnType.GELU_Tanh_Approx, ActFnType.GELU):
                # vllm-neuron patch: GELU gate activation (see nkilib_gelu_patch.py).
                nisa.activation(
                    op=(
                        nl.gelu_apprx_tanh
                        if activation_function == ActFnType.GELU_Tanh_Approx
                        else nl.gelu
                    ),
                    data=gate_and_up_proj_states[0][b_psum_idx][i_tile_idx][0:num_tile, 0:free_size],
                    scale=1.0,
                    dst=tmp_lst[i_tile_idx][0:num_tile, start_idx:end_idx],
                )
                nisa.tensor_tensor(
                    dst=intermediate_states_lst[i_tile_idx][0:num_tile, start_idx:end_idx],
                    data1=tmp_lst[i_tile_idx][0:num_tile, start_idx:end_idx],
                    data2=gate_and_up_proj_states[1][b_psum_idx][i_tile_idx][0:num_tile, 0:free_size],
                    op=nl.multiply,
                )

"""
_MODULE = "nkilib.core.moe.moe_cte._vllm_neuron_moe_cte_utils_gelu"
_patched = False


def _handles_gelu(source: str) -> bool:
    return "GELU_Tanh_Approx" in source or "nl.gelu_apprx_tanh" in source


def patch_source(source: str) -> str | None:
    """Return ``source`` with the GELU branch, or None if the layout is unknown."""
    if source.count(_ANCHOR) != 1:
        return None
    return source.replace(_ANCHOR, _BRANCH + _ANCHOR)


def ensure_moe_cte_gelu() -> bool:
    """Make moe_cte shard_on_block apply GELU; return False if it cannot."""
    global _patched
    if _patched:
        return True
    import nkilib.core.moe.moe_cte.bwmm_shard_on_block as shard_on_block
    import nkilib.core.moe.moe_cte.moe_cte_utils as utils

    if _handles_gelu(inspect.getsource(utils.compute_intermediate_states)):
        _patched = True
        return True
    with open(utils.__file__) as f:
        source = f.read()
    patched = patch_source(source)
    if patched is None:
        logger.warning(
            "nkilib moe_cte_utils has an unknown layout; GELU MoE prefill "
            "through moe_cte is not patched and may return NaN."
        )
        return False

    digest = hashlib.sha256(patched.encode()).hexdigest()[:16]
    directory = os.path.join(tempfile.gettempdir(), "vllm_neuron_nkilib_patch")
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"moe_cte_utils_gelu_{digest}.py")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            f.write(patched)
        os.replace(tmp, path)

    spec = importlib.util.spec_from_file_location(_MODULE, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE] = module
    spec.loader.exec_module(module)
    shard_on_block.compute_intermediate_states = module.compute_intermediate_states
    _patched = True
    logger.info("Patched nkilib moe_cte shard_on_block with a GELU gate activation.")
    return True
