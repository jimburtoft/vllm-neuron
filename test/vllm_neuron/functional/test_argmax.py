# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for distributed argmax kernel.

Tests the argmax kernel correctness against torch.argmax baseline.
Uses MPExecutor instead of raw gloo for xdist compatibility.
"""

from functools import partial

import pytest
import torch

import torch.distributed as dist
from vllm_neuron import envs
import vllm_neuron.functional.argmax as argmax_mod
from vllm_neuron.functional.argmax import argmax, _can_use_nki_max
from vllm_neuron.utils.executor import MPExecutor
from vllm_neuron.envs import get_compile_backend_name

# TODO: Remove the slow marks once MPExecutor overheads on CPU are reduced (CHRS-673)


def _argmax_model_load(device):
    """Top-level picklable model load for ArgmaxModel."""
    model = ArgmaxModel()
    return torch.compile(model.to(device), backend=get_compile_backend_name())


class ArgmaxModel(torch.nn.Module):
    """Model that runs argmax with dist.group.WORLD as process_group.

    All parameters passed via forward() so a single compiled model can
    handle varying parameter combinations without re-instantiation.
    """

    def forward(
        self, logits: torch.Tensor, dim: int, gather_dim: int, keepdim: bool
    ) -> torch.Tensor:
        return argmax(
            logits,
            dim=dim,
            gather_dim=gather_dim,
            keepdim=keepdim,
            process_group=dist.group.WORLD,
        )


@pytest.fixture(scope="module", params=[1])
def world_size(request):
    """Parametrized, not a hardcoded kwarg, so it lands in the callspec.

    conftest's collection hook sorts MPExecutor tests by
    ``callspec.params["world_size"]`` and falls back to ``inf`` without it. That
    left the direct test running mid-module, and its pool shutdown closed the
    pipes this module-scoped executor still held.
    """
    return request.param


@pytest.fixture(scope="module")
def mp_executor(world_size):
    """Module-scoped MPExecutor shared across all argmax tests.

    Reuses a single child process to avoid nrt_tensor_allocate OOM
    from accumulated Neuron runtime state across per-test executors.

    Note: fullgraph is not used here because different tests pass different
    int args (dim, gather_dim, keepdim) which trigger dynamo recompilation.
    """
    device = "cpu" if envs.VLLM_NEURON_CPU_MODE else "neuron:0"

    executor = MPExecutor(
        world_size=world_size,
        model_load=partial(_argmax_model_load, device=device),
        device=device,
    )
    yield executor


@pytest.mark.slow
@pytest.mark.parametrize("batch_size", [1])
@pytest.mark.parametrize("vocab_size", [128])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_argmax_single_device(
    mp_executor, batch_size, vocab_size, keepdim, dtype: torch.dtype
):
    """Test argmax with single device (no distribution)."""
    logits = torch.randn(batch_size, vocab_size, dtype=dtype)
    mp_executor.dispatch(logits, -1, -1, keepdim)
    outputs = mp_executor.collect()

    result = outputs[0]
    expected = torch.argmax(logits, dim=-1, keepdim=keepdim)

    assert result.shape == expected.shape
    assert torch.equal(result, expected)


def test_argmax_requires_process_group():
    """Test that argmax raises error when process_group is None."""
    logits = torch.randn(1, 100)
    with pytest.raises(ValueError, match="process_group must be provided"):
        argmax(logits, dim=-1, gather_dim=-1, process_group=None)


@pytest.mark.parametrize("keepdim", [False, True])
def test_argmax_single_device_uses_local_max(monkeypatch, keepdim):
    """Test that eligible TP1 inputs use the local max path."""
    logits = torch.tensor([[1.0, 3.0, 2.0]])
    local_value = torch.tensor([[3.0]])
    local_index = torch.tensor([[1]])

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 1)
    monkeypatch.setattr(argmax_mod, "_can_use_nki_max", lambda tensor, dim: True)
    monkeypatch.setattr(
        argmax_mod,
        "_compute_local_max",
        lambda tensor, dim: (local_value, local_index),
    )

    result = argmax(
        logits,
        dim=-1,
        gather_dim=-1,
        keepdim=keepdim,
        process_group=object(),
    )

    expected = local_index if keepdim else local_index.squeeze(-1)
    assert torch.equal(result, expected)


@pytest.mark.parametrize("keepdim", [False, True])
def test_argmax_single_device_reads_index_through_gather(monkeypatch, keepdim):
    """Verify that the TP1 path reads the kernel index through a gather.

    The gather is a no-op on the size-1 reduced dim. Without it, neuronx-cc
    fails on the decode graph at batch size 2 or more with NCC_IDDT901.
    """
    logits = torch.zeros(4, 256)
    local_value = torch.zeros(4, 1)
    local_index = torch.tensor([[7], [0], [255], [3]])
    gathers = []
    real_gather = torch.gather

    def gather_spy(input, dim, index, *args, **kwargs):
        gathers.append((tuple(input.shape), dim, tuple(index.shape)))
        return real_gather(input, dim, index, *args, **kwargs)

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 1)
    monkeypatch.setattr(argmax_mod, "_can_use_nki_max", lambda tensor, dim: True)
    monkeypatch.setattr(
        argmax_mod, "_compute_local_max", lambda tensor, dim: (local_value, local_index)
    )
    monkeypatch.setattr(argmax_mod.torch, "gather", gather_spy)

    result = argmax(
        logits, dim=-1, gather_dim=-1, keepdim=keepdim, process_group=object()
    )

    assert gathers == [((4, 1), 1, (4, 1))]
    expected = local_index if keepdim else local_index.squeeze(-1)
    assert torch.equal(result, expected)


@pytest.mark.parametrize("keepdim", [False, True])
def test_argmax_single_device_uses_torch_fallback(monkeypatch, keepdim):
    """Test that ineligible TP1 inputs preserve the torch argmax path."""
    logits = torch.tensor([[3.0, 3.0, 2.0]])

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 1)
    monkeypatch.setattr(argmax_mod, "_can_use_nki_max", lambda tensor, dim: False)

    result = argmax(
        logits,
        dim=-1,
        gather_dim=-1,
        keepdim=keepdim,
        process_group=object(),
    )

    expected = torch.argmax(logits, dim=-1, keepdim=keepdim)
    assert torch.equal(result, expected)


@pytest.mark.parametrize("keepdim", [False, True])
def test_argmax_single_device_gates_on_original_dtype(monkeypatch, keepdim):
    """The eligibility gate must see the original tensor, before any upcast."""
    logits = torch.tensor([[1.0, 3.0, 2.0]], dtype=torch.bfloat16)
    seen_dtypes = []

    def gate_spy(tensor, dim):
        seen_dtypes.append(tensor.dtype)
        return False

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 1)
    monkeypatch.setattr(argmax_mod, "_can_use_nki_max", gate_spy)

    result = argmax(
        logits,
        dim=-1,
        gather_dim=-1,
        keepdim=keepdim,
        process_group=object(),
    )

    assert seen_dtypes == [torch.bfloat16]
    expected = torch.argmax(logits, dim=-1, keepdim=keepdim)
    assert torch.equal(result, expected)


def test_argmax_single_device_bf16_non_last_dim_fallback(monkeypatch):
    """BF16 with a non-last reduction dim takes the torch fallback."""
    logits = torch.randn(2, 3, 4, dtype=torch.bfloat16)
    logits[0, 2] = 100.0
    logits[1, 1] = 100.0

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 1)

    result = argmax(
        logits,
        dim=1,
        gather_dim=2,
        keepdim=False,
        process_group=object(),
    )

    expected = torch.argmax(logits, dim=1, keepdim=False)
    assert torch.equal(result, expected)


def test_argmax_single_device_nki_path_upcasts_to_fp32(monkeypatch):
    """Eligible TP1 inputs are upcast to fp32 before the NKI local max."""
    logits = torch.tensor([[1.0, 3.0, 2.0]], dtype=torch.bfloat16)
    seen_dtypes = []

    def local_max_spy(tensor, dim):
        seen_dtypes.append(tensor.dtype)
        return torch.tensor([[3.0]]), torch.tensor([[1]])

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 1)
    monkeypatch.setattr(argmax_mod, "_can_use_nki_max", lambda tensor, dim: True)
    monkeypatch.setattr(argmax_mod, "_compute_local_max", local_max_spy)

    argmax(
        logits,
        dim=-1,
        gather_dim=-1,
        keepdim=True,
        process_group=object(),
    )

    assert seen_dtypes == [torch.float32]


@pytest.mark.slow
@pytest.mark.parametrize("shape", [(1, 128), (4, 128), (1, 1, 512)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_argmax_various_shapes(mp_executor, shape, dtype: torch.dtype):
    """Test argmax with various tensor shapes."""
    logits = torch.randn(*shape, dtype=dtype)
    mp_executor.dispatch(logits, -1, -1, False)
    outputs = mp_executor.collect()

    result = outputs[0]
    expected = torch.argmax(logits, dim=-1, keepdim=False)

    assert torch.equal(result, expected)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_argmax_different_dim_and_gather_dim(mp_executor, dtype: torch.dtype):
    """Test argmax when reduction dim differs from sharding dim."""
    batch_size = 2
    seq_len = 3
    vocab_per_rank = 4

    logits = torch.randn(batch_size, seq_len, vocab_per_rank, dtype=dtype)
    logits[0, 2] = 100.0
    logits[1, 1] = 100.0

    mp_executor.dispatch(logits, 1, 2, False)
    outputs = mp_executor.collect()

    result = outputs[0]
    assert result.shape == (batch_size, vocab_per_rank)
    assert torch.all(result[0] == 2)  # batch 0: all vocab positions have max at seq 2
    assert torch.all(result[1] == 1)  # batch 1: all vocab positions have max at seq 1


# --------------------------------------------------------------------------- #
# Pure gating tests for _can_use_nki_max (no device needed)
# --------------------------------------------------------------------------- #


def test_can_use_nki_max_requires_runnable_kernel(monkeypatch):
    """Use torch.max when the kernel runtime is unavailable.

    can_run_kernel is the first gate. argmax.py imports it at module level, so
    patch it there.
    """
    t = torch.empty((128, 1000), dtype=torch.bfloat16, device="meta")
    monkeypatch.setattr(argmax_mod, "can_run_kernel", lambda *_a, **_k: False)
    assert _can_use_nki_max(t, -1) is False
    monkeypatch.setattr(argmax_mod, "can_run_kernel", lambda *_a, **_k: True)
    assert _can_use_nki_max(t, -1) is True


def test_can_use_nki_max_partition_and_shape_limits(monkeypatch):
    """Gate on the last dim, the rank, the reduction size, and the partition size.

    The kernel shards the partition dim (BxS) across `grid` programs. Each
    program gets a maximum of max_pdim (128) rows. With grid 2 the partition
    limit is 256.
    """
    monkeypatch.setattr(argmax_mod, "can_run_kernel", lambda *_a, **_k: True)
    monkeypatch.setattr(argmax_mod, "get_logical_nc_config", lambda: 2)
    monkeypatch.setattr(argmax_mod.envs, "VLLM_NEURON_CPU_MODE", False)

    def t(*shape):
        return torch.empty(shape, dtype=torch.bfloat16, device="meta")

    # Partition at the limit (256 = 128 * grid) is eligible; above it is not.
    assert _can_use_nki_max(t(256, 1000), -1) is True  # bs32-like: 32 * 8 rows
    assert _can_use_nki_max(t(512, 1000), -1) is False  # bs64: exceeds max_pdim
    # A 3D tensor with a leading 1 uses the same partition check after squeeze.
    assert _can_use_nki_max(t(1, 256, 1000), -1) is True
    assert _can_use_nki_max(t(1, 512, 1000), -1) is False
    # A reduction dim below 128 is rejected.
    assert _can_use_nki_max(t(128, 64), -1) is False
    # A non-last reduction dim is rejected.
    assert _can_use_nki_max(t(256, 1000), 0) is False
    # A 3D tensor with a leading dim other than 1 is rejected.
    assert _can_use_nki_max(t(2, 256, 1000), -1) is False


def test_can_use_nki_max_stage_free_size_limit(monkeypatch):
    """Use torch.max when one kernel stage exceeds the nc_find_index8 free size.

    cascaded_max folds the reduction dim into partition stages. A larger
    partition dim gives fewer stages, so each stage gets more elements.
    Qwen3-ASR at TP2 has a vocab shard of 75968. At 48 rows a stage holds
    15194 elements, which is in the limit. At 64 rows a stage holds 18992
    elements, which is more than 16384, so the kernel fails at trace time.
    """
    monkeypatch.setattr(argmax_mod, "can_run_kernel", lambda *_a, **_k: True)
    monkeypatch.setattr(argmax_mod, "get_logical_nc_config", lambda: 2)
    monkeypatch.setattr(argmax_mod.envs, "VLLM_NEURON_CPU_MODE", False)

    def t(*shape):
        return torch.empty(shape, dtype=torch.bfloat16, device="meta")

    assert argmax_mod._nki_max_stage_free_size(48, 75968, 2) == 15194
    assert argmax_mod._nki_max_stage_free_size(64, 75968, 2) == 18992
    assert _can_use_nki_max(t(48, 75968), -1) is True
    assert _can_use_nki_max(t(64, 75968), -1) is False
    # The same partition size with a smaller vocab shard (TP4) is eligible.
    assert _can_use_nki_max(t(64, 37984), -1) is True


@pytest.mark.parametrize("rows", [1, 2, 16, 64])
def test_lowest_index_of_matches_torch_argmax_on_ties(rows):
    """Exact ties resolve to the lowest index, as torch.argmax does, for any row count."""
    torch.manual_seed(0)
    x = torch.randn(rows, 37984).to(torch.bfloat16).to(torch.float32)
    m, i = x.max(-1, keepdim=True)
    x[:, -1] = m[:, 0]
    x[torch.arange(rows), (i[:, 0] + 7) % x.shape[1]] = m[:, 0]
    got = argmax_mod._lowest_index_of(x, m, -1)
    assert torch.equal(got, torch.argmax(x, -1, keepdim=True))


@pytest.mark.parametrize("is_3d", [False, True])
def test_compute_local_max_breaks_kernel_ties_to_lowest_index(monkeypatch, is_3d):
    """The kernel's pick among equal maxima depends on its stage layout (row count).

    A 1-row decode step and a (1 + K)-row speculative verify step must agree, so the
    kernel's index is replaced by the lowest index of the maximum.
    """
    rows, vocab = 16, 256
    x = torch.zeros(rows, vocab)
    x[:, 10] = 5.0
    x[:, 200] = 5.0  # exact tie with column 10

    def fake_kernel_factory(_jit):
        class _K:
            def __getitem__(self, _grid):
                # Kernel returns the later tied index, as cascaded_max can.
                return lambda t: (
                    torch.full((t.shape[0], 1), 5.0),
                    torch.full((t.shape[0], 1), 200, dtype=torch.int32),
                )

        return _K()

    monkeypatch.setattr(argmax_mod, "_can_use_nki_max", lambda tensor, dim: True)
    monkeypatch.setattr(argmax_mod, "wrap_nki", fake_kernel_factory)
    monkeypatch.setattr(argmax_mod, "get_logical_nc_config", lambda: 2)
    inp = x.unsqueeze(0) if is_3d else x
    _value, index = argmax_mod._compute_local_max(inp, -1)
    assert index.dtype == torch.int64
    assert bool((index == 10).all())
    assert index.shape == ((1, rows, 1) if is_3d else (rows, 1))
