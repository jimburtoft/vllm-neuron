# SPDX-License-Identifier: Apache-2.0
"""All torch.compile() calls must use fullgraph=True.

Scans the entire repo for torch.compile invocations and ensures none are missing
fullgraph=True. Graph breaks cause silent correctness issues on Neuron hardware.
"""

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCAN_DIRS = [REPO_ROOT / "vllm_neuron", REPO_ROOT / "test"]

# FIXME: Remove these allowlist entries as files are fixed to use fullgraph=True.
# test/vllm_neuron/compile/test_compile.py is intentionally excluded — it tests
# the compile infrastructure itself and may legitimately omit fullgraph.
ALLOWLIST = {
    "test/vllm_neuron/collectives/test_all_gather_all_inclusive.py",
    "test/vllm_neuron/collectives/test_all_gather_one_rank_per_chip.py",
    "test/vllm_neuron/collectives/test_all_gather_row_col_groups.py",
    "test/vllm_neuron/collectives/test_all_gather_within_chip.py",
    "test/vllm_neuron/collectives/test_all_reduce_all_inclusive.py",
    "test/vllm_neuron/collectives/test_all_reduce_one_rank_per_chip.py",
    "test/vllm_neuron/collectives/test_all_reduce_row_col_groups.py",
    "test/vllm_neuron/collectives/test_all_reduce_within_chip.py",
    "test/vllm_neuron/collectives/test_all_to_all_all_inclusive.py",
    "test/vllm_neuron/collectives/test_all_to_all_one_rank_per_chip.py",
    "test/vllm_neuron/collectives/test_all_to_all_row_col_groups.py",
    "test/vllm_neuron/collectives/test_all_to_all_within_chip.py",
    "test/vllm_neuron/collectives/test_reduce_scatter_all_inclusive.py",
    "test/vllm_neuron/collectives/test_reduce_scatter_one_rank_per_chip.py",
    "test/vllm_neuron/collectives/test_reduce_scatter_within_chip.py",
    "test/vllm_neuron/compile/test_capture.py",
    "test/vllm_neuron/compile/test_capture_compile.py",
    "test/vllm_neuron/compile/test_compile.py",
    "test/vllm_neuron/compile/test_cpu_capture_compile.py",
    "test/vllm_neuron/compile/test_runtime.py",
    "test/vllm_neuron/compile/test_shared_compilation_cache.py",
    "test/vllm_neuron/dist_functional/test_capture_compile_distributed.py",
    "test/vllm_neuron/dist_functional/test_capture_distributed.py",
    "test/vllm_neuron/functional/conftest.py",
    "test/vllm_neuron/functional/test_argmax.py",
    "test/vllm_neuron/functional/test_cumsum.py",
    "test/vllm_neuron/functional/test_mlp.py",
    "test/vllm_neuron/functional/test_sampling.py",
    "test/vllm_neuron/fx_passes/test_device_rewriter_integration.py",
    "test/vllm_neuron/nki/test_nki_kernel_fx_cache.py",
    "test/vllm_neuron/vllm/spec_decode/test_eagle3_extract_accepted_tokens.py",
    "test/vllm_neuron/vllm/spec_decode/test_eagle3_ondevice_slot_mapping.py",
    "vllm_neuron/vllm/spec_decode/dflash.py",
    "vllm_neuron/vllm/spec_decode/eagle.py",
    "vllm_neuron/vllm/spec_decode/gemma4.py",
    "vllm_neuron/vllm/worker/neuron_model_runner.py",
    "vllm_neuron/vllm/worker/neuron_model_runner_v2.py",
    "vllm_neuron/vllm/worker/v2/spec_decode/speculator.py",
}


def _find_torch_compile_calls():
    """Find all torch.compile() calls missing fullgraph=True."""
    violations = []

    for scan_dir in SCAN_DIRS:
        if not scan_dir.exists():
            continue
        for py_file in scan_dir.rglob("*.py"):
            if "__pycache__" in str(py_file):
                continue

            rel_path = str(py_file.relative_to(REPO_ROOT))
            if rel_path in ALLOWLIST:
                continue

            try:
                source = py_file.read_text()
                tree = ast.parse(source)
            except (SyntaxError, UnicodeDecodeError):
                continue

            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue

                func = node.func
                is_torch_compile = (
                    isinstance(func, ast.Attribute)
                    and func.attr == "compile"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "torch"
                )

                if not is_torch_compile:
                    continue

                has_fullgraph = any(
                    kw.arg == "fullgraph"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    for kw in node.keywords
                )

                if not has_fullgraph:
                    violations.append(f"{rel_path}:{node.lineno}")

    return violations


def test_all_torch_compile_use_fullgraph():
    """Every torch.compile() call in the repo must specify fullgraph=True."""
    violations = _find_torch_compile_calls()
    if violations:
        msg = (
            f"Found {len(violations)} torch.compile() call(s) missing fullgraph=True:\n"
            + "\n".join(f"  {v}" for v in sorted(violations))
        )
        pytest.fail(msg)
