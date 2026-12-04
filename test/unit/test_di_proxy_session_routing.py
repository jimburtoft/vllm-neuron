# SPDX-License-Identifier: Apache-2.0
"""Test the session-affinity prefill routing of the DI proxy."""

from types import SimpleNamespace

import pytest

from examples.vllm_neuron.vllm.disaggregated_inference import toy_proxy_server as proxy


def _app(num_prefill: int):
    clients = [{"id": i} for i in range(num_prefill)]
    state = SimpleNamespace(
        prefill_clients=clients,
        decode_clients=[{"id": 0}],
        prefill_iterator=iter(range(10_000)),
        decode_iterator=iter(range(10_000)),
    )
    return SimpleNamespace(state=state)


class _Headers(dict):
    """Case-insensitive header lookup, as Starlette gives."""

    def get(self, key, default=None):
        return super().get(key.lower(), default)


def _req(headers: dict):
    return SimpleNamespace(headers=_Headers({k.lower(): v for k, v in headers.items()}))


@pytest.fixture
def session_hash(monkeypatch):
    monkeypatch.setattr(
        proxy,
        "global_args",
        SimpleNamespace(prefill_routing="session_hash", session_header="X-Correlation-ID"),
        raising=False,
    )


def test_session_hash_index_is_stable():
    """The index depends only on the key, so every worker process agrees."""
    assert proxy.session_hash_index("abc", 4) == 1
    assert proxy.session_hash_index("abc", 4) == proxy.session_hash_index("abc", 4)
    assert all(0 <= proxy.session_hash_index(f"s{i}", 7) < 7 for i in range(100))


def test_same_session_same_prefill_engine(session_hash):
    app = _app(16)
    picks = {
        proxy.get_prefill_client(app, _req({"X-Correlation-ID": "conv-42"}))["id"]
        for _ in range(20)
    }
    assert picks == {proxy.session_hash_index("conv-42", 16)}


def test_sessions_spread_over_engines(session_hash):
    app = _app(8)
    picks = [
        proxy.get_prefill_client(app, _req({"X-Correlation-ID": f"conv-{i}"}))["id"]
        for i in range(400)
    ]
    counts = [picks.count(i) for i in range(8)]
    assert min(counts) > 25, counts


def test_no_header_falls_back_to_round_robin(session_hash):
    app = _app(4)
    picks = [proxy.get_prefill_client(app, _req({}))["id"] for _ in range(3)]
    assert picks == [0, 1, 2]


def test_round_robin_ignores_the_header(monkeypatch):
    monkeypatch.setattr(
        proxy,
        "global_args",
        SimpleNamespace(prefill_routing="round_robin", session_header="X-Correlation-ID"),
        raising=False,
    )
    app = _app(4)
    picks = [
        proxy.get_prefill_client(app, _req({"X-Correlation-ID": "same"}))["id"]
        for _ in range(3)
    ]
    assert picks == [0, 1, 2]
