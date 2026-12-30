# SPDX-License-Identifier: Apache-2.0
"""Round the trimmed sliding-window decode block table to ``lnc * P_MAX`` tokens (vllm-neuron issue #307).

At LNC 2 the decode attention kernel shards ``s_prior`` across the two programs when it does not batch-shard (with
one KV / eight Q heads per rank, Ergo shards ``s_prior`` at every small batch), and each shard must be a multiple of
``P_MAX`` (``NCC_INKI016 ... Number of blocks per batch must be a multiple of (sprior_n_prgs * p_max)``). The V1
runner rounds the window to ``P_MAX`` only, so Ergo's 512-token window (block 32 -> 17 blocks) becomes 640 tokens =
5 tiles and every decode graph fails to compile. Rounding to ``lnc * P_MAX`` gives 768.

The patch changes the result only when the stock value is not already a multiple of ``lnc * P_MAX // block_size``
(those configurations cannot compile today), and keeps the stock clip to the full-context width. It wraps
``NeuronModelRunner._compute_swa_num_blocks`` (V1, Ergo's default runner) once per process; set
``ERGO_MXFP4_SWA_LNC_ROUNDING=0`` to leave the runner alone (e.g. once the fix is in vllm-neuron).
"""

import logging
import os

logger = logging.getLogger(__name__)


def apply() -> None:
    if os.environ.get("ERGO_MXFP4_SWA_LNC_ROUNDING", "1") != "1":
        return
    try:
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner
    except Exception:  # noqa: BLE001 - no runner (frontend-only import, unit test without the plugin)
        return
    orig = getattr(NeuronModelRunner, "_compute_swa_num_blocks", None)
    if orig is None or getattr(orig, "_ergo_lnc_rounding", False):
        return

    def _compute_swa_num_blocks(self, sliding_window: int, block_size: int, bs: int) -> int:
        n = orig(self, sliding_window, block_size, bs)
        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        lnc = get_logical_nc_config()
        step = max(1, (lnc * 128) // block_size)
        # Packed FP8 K (fp8_packed_kv): the decode kernel pairs tokens, so the per-program block length after its
        # resize must stay >= 2 -> round to 2 * lnc * P_MAX tokens (768 -> 1024 for Ergo's 512 window), as the V2
        # runner does (packed_fp8_viable_for_bucket). Otherwise every sliding layer falls back to the un-swizzled copy.
        packed = bool(getattr(getattr(self, "neuron_config", None), "fp8_packed_kv", False))
        if packed or os.environ.get("ERGO_SWA_PACKED_ROUND", "0") == "1":
            step = max(1, (2 * lnc * 128) // block_size)
        if n % step == 0:
            return n
        dcp_block_size = block_size * max(getattr(self, "_dcp_size", 1), 1)
        full_ctx_blocks = (self.max_model_len + dcp_block_size - 1) // dcp_block_size
        rounded = min((n + step - 1) // step * step, full_ctx_blocks)
        return rounded

    _compute_swa_num_blocks._ergo_lnc_rounding = True  # type: ignore[attr-defined]
    NeuronModelRunner._compute_swa_num_blocks = _compute_swa_num_blocks
    logger.info("ergo_mxfp4: sliding-window decode block table rounded to lnc * P_MAX (vllm-neuron #307)")
