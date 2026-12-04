# SPDX-License-Identifier: Apache-2.0
"""Tests for DFlash proposer compilation and loading."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.model.qwen3.config import DFlashConfig
from vllm_neuron.vllm.spec_decode.dflash import (
    DFlashProposer,
    validate_dflash_config,
)


class TestDFlashCompileAndLoadDraftModel:
    """Verify DFlash model loading and configuration."""

    def _make_proposer(
        self,
        on_device_sampling: bool = True,
        method: str = "dflash",
        num_speculative_tokens: int = 9,
        nested_block_size: int | None = None,
        include_block_size: bool = True,
        max_num_seqs: int = 1,
    ) -> DFlashProposer:
        vllm_config = MagicMock()
        vllm_config.speculative_config.method = method
        vllm_config.speculative_config.draft_model_config.architecture = (
            "DFlashDraftModel"
        )
        draft_hf_config = SimpleNamespace(
            hidden_size=4096,
            num_hidden_layers=5,
        )
        if nested_block_size is not None:
            draft_hf_config.dflash_config = {"block_size": nested_block_size}
        elif include_block_size:
            draft_hf_config.block_size = 10
        vllm_config.speculative_config.draft_model_config.hf_config = draft_hf_config
        vllm_config.speculative_config.model = "/fake/path"
        vllm_config.speculative_config.num_speculative_tokens = num_speculative_tokens
        vllm_config.scheduler_config.max_num_seqs = max_num_seqs
        vllm_config.model_config.enforce_eager = True
        vllm_config.model_config.hf_text_config.num_hidden_layers = 32
        vllm_config.load_config.download_dir = None

        return DFlashProposer(
            vllm_config,
            torch.device("cpu"),
            on_device_sampling,
        )

    def _run_compile(self, proposer: DFlashProposer) -> NeuronConfig:
        """Return the NeuronConfig passed to the DFlash model constructor."""
        mock_model_cls = MagicMock()
        mock_model_instance = MagicMock()
        mock_model_cls.from_configs.return_value = mock_model_instance
        mock_model_instance.to.return_value = mock_model_instance

        with (
            patch(
                "vllm_neuron.vllm.spec_decode.dflash.get_models",
                return_value=[("DFlashDraftModel", mock_model_cls)],
            ),
            patch("vllm_neuron.vllm.spec_decode.dflash.envs") as mock_envs,
            patch(
                "vllm_neuron.vllm.spec_decode.dflash.libtorch_envs"
            ) as mock_libtorch_envs,
            patch("torch.compile", return_value=mock_model_instance),
        ):
            mock_envs.VLLM_NEURON_CPU_COMPILE = False
            mock_envs.VLLM_NEURON_CPU_MODE = True
            mock_envs.VLLM_NEURON_DEBUG_MODE = False
            mock_envs.get_compile_backend_name.return_value = "inductor"
            mock_libtorch_envs.NEURON_LIBTORCH_DISABLE_GRAPH_CAPTURE_BACKEND = True
            proposer.compile_and_load_draft_model(
                start_layer_idx=32,
                target_hidden_size=4096,
            )

        return mock_model_cls.from_configs.call_args.kwargs["neuron_config"]

    def test_neuron_config_has_no_tp_group(self):
        proposer = self._make_proposer(on_device_sampling=False)
        neuron_config = self._run_compile(proposer)

        assert isinstance(neuron_config, NeuronConfig)
        assert "tp_group" not in {
            field.name for field in neuron_config.__dataclass_fields__.values()
        }

    def test_greedy_sampling_when_ods_enabled(self):
        proposer = self._make_proposer(on_device_sampling=True)
        neuron_config = self._run_compile(proposer)

        assert neuron_config.on_device_sampling_config is not None
        assert neuron_config.on_device_sampling_config.all_greedy is True

    def test_no_sampling_config_when_ods_disabled(self):
        proposer = self._make_proposer(on_device_sampling=False)
        neuron_config = self._run_compile(proposer)

        assert neuron_config.on_device_sampling_config is None

    def test_registry_architecture_resolved(self):
        proposer = self._make_proposer(on_device_sampling=False)
        mock_model_cls = MagicMock()
        mock_model_cls.from_configs.return_value = MagicMock(
            to=MagicMock(return_value=MagicMock())
        )

        with (
            patch(
                "vllm_neuron.vllm.spec_decode.dflash.get_models",
                return_value=[("DFlashDraftModel", mock_model_cls)],
            ),
            patch("vllm_neuron.vllm.spec_decode.dflash.envs") as mock_envs,
            patch(
                "vllm_neuron.vllm.spec_decode.dflash.libtorch_envs"
            ) as mock_libtorch_envs,
            patch("torch.compile", return_value=MagicMock()),
        ):
            mock_envs.VLLM_NEURON_CPU_COMPILE = False
            mock_envs.VLLM_NEURON_CPU_MODE = True
            mock_envs.VLLM_NEURON_DEBUG_MODE = False
            mock_envs.get_compile_backend_name.return_value = "inductor"
            mock_libtorch_envs.NEURON_LIBTORCH_DISABLE_GRAPH_CAPTURE_BACKEND = True
            proposer.compile_and_load_draft_model(
                start_layer_idx=32,
                target_hidden_size=4096,
            )

        mock_model_cls.from_configs.assert_called_once()

    def test_unknown_architecture_raises(self):
        proposer = self._make_proposer(on_device_sampling=False)
        proposer.draft_model_config.architecture = "UnknownModel"

        with (
            patch(
                "vllm_neuron.vllm.spec_decode.dflash.get_models",
                return_value=[("DFlashDraftModel", MagicMock())],
            ),
            pytest.raises(ValueError, match="not found in vLLM Neuron model registry"),
        ):
            proposer.compile_and_load_draft_model(
                start_layer_idx=32,
                target_hidden_size=4096,
            )

    def test_missing_target_hidden_size_raises(self):
        proposer = self._make_proposer(on_device_sampling=False)

        with pytest.raises(ValueError, match="requires target_hidden_size"):
            proposer.load_model()

    def test_rejects_other_speculative_method(self):
        with pytest.raises(ValueError, match="requires method='dflash'"):
            self._make_proposer(
                on_device_sampling=False,
                method="eagle3",
            )

    @pytest.mark.parametrize("num_speculative_tokens", [0, 10, 12])
    def test_rejects_speculative_token_count_outside_checkpoint_width(
        self,
        num_speculative_tokens: int,
    ) -> None:
        with pytest.raises(
            ValueError,
            match=(
                r"between 1 and.*block_size - 1 = 9.*got "
                f"{num_speculative_tokens}"
            ),
        ):
            self._make_proposer(num_speculative_tokens=num_speculative_tokens)

    @pytest.mark.parametrize("num_speculative_tokens", [1, 5, 9])
    def test_accepts_verify_width_up_to_checkpoint_width(
        self, num_speculative_tokens: int
    ) -> None:
        """K <= block_size - 1 is served; the draft block stays at block_size."""
        proposer = self._make_proposer(num_speculative_tokens=num_speculative_tokens)

        assert proposer.num_speculative_tokens == num_speculative_tokens
        assert proposer.block_size == 10

    def test_partial_verify_keeps_checkpoint_block_on_the_model(self) -> None:
        """The proposer gives K to the model; the model config keeps block 10."""
        proposer = self._make_proposer(
            on_device_sampling=False, num_speculative_tokens=4
        )
        self._run_compile(proposer)

        assert proposer.model.num_speculative_tokens == 4

    @pytest.mark.parametrize("num_speculative_tokens", [5, 12])
    def test_strict_check_rejects_count_mismatched_with_checkpoint(
        self,
        num_speculative_tokens: int,
    ) -> None:
        """Without allow_partial_verify, K must equal block_size - 1."""
        draft_hf_config = SimpleNamespace(block_size=10)
        with pytest.raises(
            ValueError,
            match=(
                r"must equal.*block_size - 1 = 9.*got "
                f"{num_speculative_tokens}"
            ),
        ):
            validate_dflash_config(num_speculative_tokens, 1, draft_hf_config)

    def test_strict_check_accepts_checkpoint_width(self) -> None:
        validate_dflash_config(9, 1, SimpleNamespace(block_size=10))

    def test_accepts_block_size_from_nested_dflash_config(self) -> None:
        proposer = self._make_proposer(
            num_speculative_tokens=15,
            nested_block_size=16,
        )

        assert proposer.num_speculative_tokens == 15

    def test_rejects_checkpoint_without_block_size(self) -> None:
        with pytest.raises(ValueError, match="must define block_size"):
            self._make_proposer(include_block_size=False)

    @pytest.mark.parametrize("max_num_seqs", [32, 64])
    def test_more_than_256_verify_tokens_is_allowed(self, max_num_seqs):
        """A block-16 draft at max_num_seqs 32 or 64 verifies 512 or 1024 rows.

        The distributed argmax uses torch.max above the kernel's 256-row limit
        (argmax._can_use_nki_max), so the proposer must not reject the batch.
        """
        proposer = self._make_proposer(
            num_speculative_tokens=15,
            nested_block_size=16,
            max_num_seqs=max_num_seqs,
        )
        assert proposer.num_speculative_tokens == 15


class TestDFlashConfig:
    """Verify DFlash-specific checkpoint configuration parsing."""

    @pytest.mark.parametrize(
        "config_dict",
        [
            pytest.param({"block_size": 16}, id="top-level"),
            pytest.param({"dflash_config": {"block_size": 16}}, id="nested"),
            pytest.param(
                {
                    "block_size": 16,
                    "dflash_config": {"block_size": 16},
                },
                id="both",
            ),
        ],
    )
    def test_block_size_placement(self, config_dict: dict) -> None:
        config = DFlashConfig.from_configs(config_dict)

        assert config.block_size == 16

    def test_block_size_is_required(self) -> None:
        with pytest.raises(ValueError, match="must define block_size"):
            DFlashConfig.from_configs({})
