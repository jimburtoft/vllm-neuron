# SPDX-License-Identifier: Apache-2.0
"""Pytest configuration for the Ergo (MXFP4) contrib tests: put this directory on sys.path and shut the plugin's
worker pool down at the end of the session."""

import os
import sys
from pathlib import Path

import pytest

_TEST_DIR = str(Path(__file__).resolve().parent)
if _TEST_DIR not in sys.path:
    sys.path.insert(0, _TEST_DIR)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: CPU end-to-end tests that start vLLM (minutes)")
    config.addinivalue_line("markers", "integration: needs a trn2.48xlarge and the full checkpoint")


@pytest.fixture(scope="session")
def tiny_checkpoint(tmp_path_factory):
    """A tiny random Ergo checkpoint in the MXFP4 release layout (2 layers, 8 experts)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from make_tiny_checkpoint import build

    out = tmp_path_factory.mktemp("ergo_tiny")
    build(str(out))
    return str(out)


@pytest.fixture(scope="session", autouse=True)
def _worker_pool_cleanup():
    pid = os.getpid()
    yield
    if os.getpid() == pid:
        try:
            from vllm_neuron.utils.executor import _worker_pool

            _worker_pool.shutdown_all()
        except Exception:  # noqa: BLE001
            pass
