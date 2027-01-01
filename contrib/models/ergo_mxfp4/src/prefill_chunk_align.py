# SPDX-License-Identifier: Apache-2.0
"""End every non-final prefill chunk on a KV block boundary (segmented prefill + speculative decoding).

With a parallel drafter (DFlash / DSpark, ``num_speculative_tokens`` K) vLLM's scheduler reserves K draft slots of
the step's token budget, so a long prompt's prefill chunk is ``max_num_batched_tokens - K`` tokens (2041 of 2048) and
the next chunk starts off a block. Segmented prefill attention needs a block-aligned prior length
(``attention_segmented_cte``); the runner warns "Segmented prefill starts at token 2041 ... can be wrong" and the
output past the first chunk is garbage. This wraps ``NeuronScheduler._reserve_prefill_lookahead`` (called for running
and waiting requests after the budget is applied) to round a non-final chunk's end down to the block size. Only when
segmented prefill is on (``_align_cut_prefill_chunks``). ``ERGO_PREFILL_CHUNK_ALIGN=0`` disables it.
"""

import logging
import os

logger = logging.getLogger(__name__)


def apply() -> None:
    if os.environ.get("ERGO_PREFILL_CHUNK_ALIGN", "1") != "1":
        return
    try:
        from vllm_neuron.vllm.core.scheduler import NeuronScheduler
    except Exception:  # noqa: BLE001 - frontend-only import / unit test without the plugin
        return
    orig = NeuronScheduler._reserve_prefill_lookahead
    if getattr(orig, "_ergo_align", False):
        return

    def _reserve_prefill_lookahead(self, request, num_computed_tokens, num_new_tokens):
        n = orig(self, request, num_computed_tokens, num_new_tokens)
        if not getattr(self, "_align_cut_prefill_chunks", False) or n <= 0:
            return n
        end = num_computed_tokens + n
        if end >= request.num_tokens:  # final chunk (or a decode step): keep
            return n
        aligned = end - end % self.block_size
        if aligned > num_computed_tokens:
            return aligned - num_computed_tokens
        return n

    _reserve_prefill_lookahead._ergo_align = True  # type: ignore[attr-defined]
    NeuronScheduler._reserve_prefill_lookahead = _reserve_prefill_lookahead
    logger.info("ergo_mxfp4: non-final prefill chunks end on a KV block boundary")
