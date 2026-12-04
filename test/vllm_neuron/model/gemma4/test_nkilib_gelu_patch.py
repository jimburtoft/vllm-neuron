# SPDX-License-Identifier: Apache-2.0
"""The GELU patch for the nkilib moe_cte prefill kernel applies cleanly."""

import ast
import inspect

import pytest

from vllm_neuron.model.gemma4 import nkilib_gelu_patch as patch

pytestmark = [pytest.mark.fast]


def test_patch_applies_to_installed_nkilib_or_is_not_needed():
    import nkilib.core.moe.moe_cte.moe_cte_utils as utils

    if patch._handles_gelu(inspect.getsource(utils.compute_intermediate_states)):
        pytest.skip("installed nkilib already applies GELU in moe_cte")
    with open(utils.__file__) as f:
        source = f.read()
    patched = patch.patch_source(source)
    assert patched is not None, "moe_cte_utils layout changed; update the patch"
    ast.parse(patched)
    assert patched.count("GELU_Tanh_Approx") == source.count("GELU_Tanh_Approx") + 2


def test_patch_source_rejects_unknown_layout():
    assert patch.patch_source("def compute_intermediate_states():\n    pass\n") is None


def test_ensure_points_shard_on_block_at_a_gelu_aware_function():
    import nkilib.core.moe.moe_cte.bwmm_shard_on_block as shard_on_block

    assert patch.ensure_moe_cte_gelu()
    fn = shard_on_block.compute_intermediate_states
    assert patch._handles_gelu(inspect.getsource(fn))
    assert patch.ensure_moe_cte_gelu()  # idempotent
