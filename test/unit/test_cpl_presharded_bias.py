# SPDX-License-Identifier: Apache-2.0
"""ColumnParallelLinear keeps a pre-sharded bias of a rank > 0 (no second slice)."""

import pytest
import torch

from vllm_neuron.nn.cpl import ColumnParallelLinear

pytestmark = [pytest.mark.fast]


@pytest.mark.parametrize("rank", [0, 1, 3])
def test_presharded_bias_is_not_sliced_again(rank):
    layer = ColumnParallelLinear(8, 16, bias=True, tp_size=1)
    # Make the layer look like rank `rank` of a 4-way TP group.
    layer.tp_size, layer.tp_rank, layer.out_features_per_rank = 4, rank, 4
    layer.weight = torch.nn.Parameter(torch.empty(4, 8))
    layer.bias = torch.nn.Parameter(torch.empty(4))
    shard_w = torch.full((4, 8), float(rank))
    shard_b = torch.arange(4, dtype=torch.float32) + 10 * rank
    layer.load_state_dict({"weight": shard_w, "bias": shard_b})
    assert torch.equal(layer.bias.data, shard_b)
    assert torch.equal(layer.weight.data, shard_w)


def test_full_bias_is_sharded():
    layer = ColumnParallelLinear(8, 16, bias=True, tp_size=1)
    layer.tp_size, layer.tp_rank, layer.out_features_per_rank = 4, 2, 4
    layer.weight = torch.nn.Parameter(torch.empty(4, 8))
    layer.bias = torch.nn.Parameter(torch.empty(4))
    full_b = torch.arange(16, dtype=torch.float32)
    layer.load_state_dict({"weight": torch.zeros(16, 8), "bias": full_b})
    assert torch.equal(layer.bias.data, full_b[8:12])
