# SPDX-License-Identifier: Apache-2.0
"""CPU tests for vllm_neuron.utils.stable_h2d (device copies are exercised on hardware)."""

import torch

from vllm_neuron.utils import stable_h2d as sh


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_NEURON_STABLE_H2D", raising=False)
    monkeypatch.setattr(sh, "_INSTANCE", None)
    assert sh.get_stable_h2d() is None
    t = torch.arange(4, dtype=torch.int32)
    assert sh.stable_to(t, "cpu").data_ptr() == t.data_ptr()


def test_on_with_env(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_STABLE_H2D", "1")
    monkeypatch.setenv("VLLM_NEURON_STABLE_H2D_DEPTH", "5")
    monkeypatch.setattr(sh, "_INSTANCE", None)
    s = sh.get_stable_h2d()
    assert s is not None and s.depth == 5


def test_eligibility():
    s = sh.StableH2D(depth=4, max_numel=8)
    assert s.eligible(torch.zeros(8, dtype=torch.int64))
    assert not s.eligible(torch.zeros(9, dtype=torch.int64))   # too large
    assert not s.eligible(torch.zeros(4, dtype=torch.bfloat16))  # not a metadata dtype


def test_cpu_target_is_plain_copy():
    s = sh.StableH2D(depth=4)
    t = torch.arange(4, dtype=torch.int32)
    out = s.to(t, "cpu")
    assert torch.equal(out, t) and s.num_sites == 0


def test_ring_rotates_and_keeps_values(monkeypatch):
    """Run the real ring code with the device check bypassed (buffers stay on CPU)."""
    s = sh.StableH2D(depth=3)
    real_to = torch.Tensor.to
    # Buffers are created with .to(device); keep them on CPU for the test.
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: real_to(self, "cpu"))
    real_device = torch.device

    class D:
        type = "neuron"

        def __str__(self):
            return "neuron:0"

    monkeypatch.setattr(sh.torch, "device", lambda x: D() if x == "neuron:0" else real_device(x))
    ptrs = []
    for i in range(7):
        b = s.to(torch.full((5,), i, dtype=torch.int32), "neuron:0", site="site")
        ptrs.append(b.data_ptr())
        assert int(b[0]) == i
    assert s.num_sites == 1
    assert len(set(ptrs)) == 3            # only `depth` distinct buffers
    assert ptrs[0] == ptrs[3] == ptrs[6]  # round robin


def test_ring_count_is_capped(monkeypatch):
    """Varying shapes (prefill chunks) must not grow the ring set without bound."""
    s = sh.StableH2D(depth=2, max_numel=64, max_sites=4)
    real_to = torch.Tensor.to
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *a, **k: real_to(self, "cpu"))
    real_device = torch.device

    class D:
        type = "neuron"

        def __str__(self):
            return "neuron:0"

    monkeypatch.setattr(sh.torch, "device", lambda x: D() if x == "neuron:0" else real_device(x))
    for n in range(1, 20):
        s.to(torch.zeros(n, dtype=torch.int32), "neuron:0", site="prefill")
    assert s.num_sites == 4
    # oversize tensors bypass the rings entirely
    s.to(torch.zeros(65, dtype=torch.int32), "neuron:0", site="big")
    assert s.num_sites == 4
