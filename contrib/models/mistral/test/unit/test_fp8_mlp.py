# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the opt-in decode optimizations (``src/fp8_mlp.py``).

No checkpoint and no Neuron device:

    pip install -e contrib/models/mistral
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/mistral/test/unit/test_fp8_mlp.py -v
"""

import pytest
import torch

pytest.importorskip("vllm")

from mistral_neuron import fp8_mlp  # noqa: E402
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX  # noqa: E402


class _Slice:
    """Minimal safetensors slice for a loader transform."""

    def __init__(self, tensor):
        self.tensor = tensor

    def get_shape(self):
        return list(self.tensor.shape)

    def __getitem__(self, key):
        return self.tensor[key]


def test_flags_default_off(monkeypatch):
    for name in ("MISTRAL_FUSE_DECODE_NORMS", "MISTRAL_FP8_MLP", "MISTRAL_FP8_MLP_CTE"):
        monkeypatch.delenv(name, raising=False)
    assert not fp8_mlp.fuse_decode_norms()
    assert not fp8_mlp.fp8_mlp()
    assert fp8_mlp.fp8_mlp_cte()
    monkeypatch.setenv("MISTRAL_FP8_MLP", "1")
    monkeypatch.setenv("MISTRAL_FUSE_DECODE_NORMS", "1")
    monkeypatch.setenv("MISTRAL_FP8_MLP_CTE", "0")
    assert (
        fp8_mlp.fp8_mlp() and fp8_mlp.fuse_decode_norms() and not fp8_mlp.fp8_mlp_cte()
    )


def test_decode_column_tiling_off_only_above_7168():
    # Mistral-7B intermediate 14,336: TP=1 -> 14,336 per rank, TP=2 -> 7,168, TP=4 -> 3,584.
    assert fp8_mlp.decode_column_tiling(14336) is False
    assert fp8_mlp.decode_column_tiling(7168) is None
    assert fp8_mlp.decode_column_tiling(3584) is None


def test_fp8_decode_column_tiling_stays_on_at_8192():
    # Mistral-Small-24B intermediate 32,768 at TP=4 -> 8,192 per rank.
    assert fp8_mlp.decode_column_tiling(8192) is False
    assert fp8_mlp.decode_column_tiling(8192, fp8=True) is None
    assert fp8_mlp.decode_column_tiling(16384, fp8=True) is False
    assert fp8_mlp.decode_column_tiling(3584, fp8=True) is None


def test_quantize_per_output_channel():
    torch.manual_seed(0)
    w = torch.randn(64, 32) * torch.logspace(
        -3, 1, 32
    )  # columns of very different range
    q, scale = fp8_mlp.quantize_per_output_channel(w)
    assert q.dtype == torch.float8_e4m3fn and tuple(q.shape) == (64, 32)
    assert scale.dtype == torch.float32 and tuple(scale.shape) == (128, 32)
    assert torch.equal(scale[0], scale[127])
    assert q.to(torch.float32).abs().max() <= FP8_CLAMP_MAX
    # Each column reaches the FP8 maximum, so each uses the full range.
    col_max = q.to(torch.float32).abs().amax(dim=0)
    assert torch.allclose(col_max, torch.full_like(col_max, FP8_CLAMP_MAX), rtol=0.07)
    rel = (fp8_mlp.dequantize(q, scale, torch.float32) - w).norm() / w.norm()
    assert rel < 0.05


def test_zero_column_quantizes_to_zero():
    w = torch.randn(16, 4)
    w[:, 2] = 0
    q, scale = fp8_mlp.quantize_per_output_channel(w)
    assert torch.all(q[:, 2].to(torch.float32) == 0)
    assert torch.isfinite(scale).all()


@pytest.mark.parametrize("part", ["weight", "scale"])
def test_loader_matches_quantize(part):
    from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

    torch.manual_seed(1)
    ckpt = torch.randn(48, 20)  # HF layout [out, in]

    def transform(slices, rank):  # stands in for the sharding loader: [in, out]
        return slices[0][:].T.contiguous()

    loader = fp8_mlp.fp8_loader(SafetensorsWeightLoader(transform=transform), part)
    got = loader.transform([_Slice(ckpt)], 0)
    q, scale = fp8_mlp.quantize_per_output_channel(ckpt.T.contiguous())
    want = q if part == "weight" else scale
    assert got.dtype == want.dtype
    if part == "weight":
        got, want = got.view(torch.uint8), want.view(torch.uint8)
    assert torch.equal(got, want)


@pytest.mark.parametrize(
    "is_prefill,with_norm", [(False, True), (True, True), (False, False)]
)
def test_fp8_row_mlp_cpu_matches_bf16(monkeypatch, is_prefill, with_norm):
    """CPU path (dequantized weights) stays within FP8 rounding of the BF16 MLP."""
    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "1")
    torch.manual_seed(2)
    hidden_size, inter, tokens, eps = 256, 384, 8, 1e-5
    gate = torch.randn(hidden_size, inter) / hidden_size**0.5
    up = torch.randn(hidden_size, inter) / hidden_size**0.5
    down = torch.randn(inter, hidden_size) / inter**0.5
    x = torch.randn(tokens, hidden_size)
    ln_w = torch.rand(hidden_size) + 0.5 if with_norm else None

    xr = x
    if ln_w is not None:
        xr = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * ln_w
    ref = (torch.nn.functional.silu(xr @ gate) * (xr @ up)) @ down

    qs = [fp8_mlp.quantize_per_output_channel(w) for w in (gate, up, down)]
    out = fp8_mlp.fp8_row_mlp(
        x,
        tuple(q for q, _ in qs),
        tuple(s for _, s in qs),
        is_prefill=is_prefill,
        ln_w=ln_w,
        eps=eps,
        output_dtype=torch.float32,
    ).float()
    cos = torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0)
    assert out.shape == ref.shape
    assert cos > 0.998


def test_footprint_patch(monkeypatch):
    """Adds the ROW gate/up scales to nkilib's CTE tile model; no-op otherwise."""
    from types import SimpleNamespace

    import nki.language as nl
    from nkilib.core.mlp.mlp_cte.basic import mlp_cte_basic_tile_info as tile_info

    if hasattr(tile_info, "calc_row_weight_scales_footprint"):
        pytest.skip("installed nkilib already counts the ROW weight scales")

    def stub(*args, **kwargs):
        return 1000

    monkeypatch.setattr(tile_info, "calc_peak_footprint", stub)
    fp8_mlp.patch_nkilib_cte_row_scale_footprint()
    patched = tile_info.calc_peak_footprint
    assert patched.__wrapped__ is stub

    def params(row, skip_gate=False):
        return SimpleNamespace(
            quant_params=SimpleNamespace(is_logical_quant_row=lambda: row),
            skip_gate_proj=skip_gate,
            intermediate_size=3584,
        )

    scales = tile_info.footprint_B((nl.tile_size.pmax, 3584), nl.float32)
    assert patched(params(True), None) == 1000 + 2 * scales
    assert patched(params(True, skip_gate=True), None) == 1000 + scales
    assert patched(params(False), None) == 1000
    fp8_mlp.patch_nkilib_cte_row_scale_footprint()  # idempotent
    assert tile_info.calc_peak_footprint is patched


_ROW_T8 = dict(
    enabled=True,
    is_decode=True,
    T=8,
    H=5120,
    I=8192,
    lnc=2,
    column_tiling=True,
    has_norm=True,
    x_dtype=torch.bfloat16,
    weight_dtype=torch.float8_e4m3fn,
    output_dtype=torch.bfloat16,
)


def test_row_t8_switch_default_off(monkeypatch):
    monkeypatch.delenv("MISTRAL_FP8_MLP_T8_VENDORED", raising=False)
    assert not fp8_mlp.fp8_mlp_t8_vendored()
    monkeypatch.setenv("MISTRAL_FP8_MLP_T8_VENDORED", "1")
    assert fp8_mlp.fp8_mlp_t8_vendored()


@pytest.mark.parametrize("T", [1, 2, 4, 8])
def test_row_t8_guard_accepts_only_the_validated_config(T):
    assert fp8_mlp.use_vendored_row_t8(**{**_ROW_T8, "T": T})


@pytest.mark.parametrize(
    "change",
    [
        {"enabled": False},
        {"is_decode": False},
        {"T": 3},
        {"T": 16},
        {"T": 128},
        {"H": 4096},
        {"I": 3584},
        {"I": 16384},
        {"lnc": 1},
        {"column_tiling": False},
        {"has_norm": False},
        {"x_dtype": torch.float16},
        {"weight_dtype": torch.bfloat16},
        {"output_dtype": torch.float32},
    ],
)
def test_row_t8_guard_rejects_everything_else(change):
    assert not fp8_mlp.use_vendored_row_t8(**{**_ROW_T8, **change})


_CTE_ROW_P = dict(
    enabled=True,
    use_cte=True,
    T=384,
    H=5120,
    I=8192,
    lnc=2,
    has_norm=True,
    x_dtype=torch.bfloat16,
    weight_dtype=torch.float8_e4m3fn,
    output_dtype=torch.bfloat16,
)


def test_cte_row_p_switch_default_off(monkeypatch):
    monkeypatch.delenv("MISTRAL_FP8_MLP_CTE_VENDORED", raising=False)
    assert not fp8_mlp.fp8_mlp_cte_vendored()
    monkeypatch.setenv("MISTRAL_FP8_MLP_CTE_VENDORED", "1")
    assert fp8_mlp.fp8_mlp_cte_vendored()


@pytest.mark.parametrize("T", fp8_mlp.ROW_P_TOKENS)
def test_cte_row_p_guard_accepts_only_the_validated_config(T):
    assert fp8_mlp.use_vendored_cte_row_p(**{**_CTE_ROW_P, "T": T})


@pytest.mark.parametrize(
    "change",
    [
        {"enabled": False},
        {"use_cte": False},
        {"T": 8},
        {"T": 385},
        {"T": 4096},
        {"H": 4096},
        {"I": 3584},
        {"I": 16384},
        {"lnc": 1},
        {"has_norm": False},
        {"x_dtype": torch.float16},
        {"x_dtype": torch.float8_e4m3fn},
        {"weight_dtype": torch.bfloat16},
        {"output_dtype": torch.float32},
    ],
)
def test_cte_row_p_guard_rejects_everything_else(change):
    assert not fp8_mlp.use_vendored_cte_row_p(**{**_CTE_ROW_P, **change})


def test_port1_switches_default_off(monkeypatch):
    for name in ("MISTRAL_PREFILL_RMSNORM_RESIDUAL", "MISTRAL_DECODE_FUSED_ADD"):
        monkeypatch.delenv(name, raising=False)
    assert not fp8_mlp.prefill_rmsnorm_residual()
    assert not fp8_mlp.decode_fused_add()
    monkeypatch.setenv("MISTRAL_PREFILL_RMSNORM_RESIDUAL", "1")
    monkeypatch.setenv("MISTRAL_DECODE_FUSED_ADD", "1")
    assert fp8_mlp.prefill_rmsnorm_residual() and fp8_mlp.decode_fused_add()


def _fp8_mlp_case(hidden_size=256, inter=384, tokens=8):
    torch.manual_seed(3)
    ws = (
        torch.randn(hidden_size, inter) / hidden_size**0.5,
        torch.randn(hidden_size, inter) / hidden_size**0.5,
        torch.randn(inter, hidden_size) / inter**0.5,
    )
    qs = [fp8_mlp.quantize_per_output_channel(w) for w in ws]
    x = torch.randn(tokens, hidden_size, dtype=torch.bfloat16)
    r = torch.randn(tokens, hidden_size, dtype=torch.bfloat16)
    ln_w = (torch.rand(hidden_size) + 0.5).to(torch.bfloat16)
    return tuple(q for q, _ in qs), tuple(s for _, s in qs), x, r, ln_w


def test_fp8_row_mlp_fused_add_matches_torch_add(monkeypatch):
    """MISTRAL_DECODE_FUSED_ADD: (out, sum) equals the MLP of the torch sum, and sum is x + r."""
    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "1")
    w, s, x, r, ln_w = _fp8_mlp_case()
    kw = dict(is_prefill=False, ln_w=ln_w, eps=1e-5, output_dtype=torch.bfloat16)
    ref = fp8_mlp.fp8_row_mlp(x + r, w, s, **kw)
    out, summed = fp8_mlp.fp8_row_mlp(x, w, s, fused_add_tensor=r, **kw)
    assert torch.equal(summed, x + r)
    assert torch.equal(out, ref)


def test_fp8_row_mlp_fused_add_rejects_prefill_and_bad_shape(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "1")
    w, s, x, r, ln_w = _fp8_mlp_case()
    kw = dict(ln_w=ln_w, eps=1e-5, output_dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        fp8_mlp.fp8_row_mlp(x, w, s, is_prefill=True, fused_add_tensor=r, **kw)
    with pytest.raises(ValueError):
        fp8_mlp.fp8_row_mlp(x, w, s, is_prefill=False, fused_add_tensor=r[:4], **kw)


def test_prefill_rmsnorm_residual_fallback_matches_torch_norm(monkeypatch):
    """MISTRAL_PREFILL_RMSNORM_RESIDUAL: NF.rmsnorm_residual_prefill (CPU fallback) gives the
    same normed output as MistralRMSNorm on the torch sum, and the same bf16 sum."""
    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "1")
    import vllm_neuron.functional as NF
    from mistral_neuron.model import MistralRMSNorm

    torch.manual_seed(4)
    H, eps = 5120, 1e-5
    norm = MistralRMSNorm(H, eps, torch.bfloat16)
    with torch.no_grad():
        norm.weight.copy_((torch.rand(H) + 0.5).to(torch.bfloat16))
    h = torch.randn(96, H, dtype=torch.bfloat16) * 4
    r = torch.randn(96, H, dtype=torch.bfloat16) * 4
    out, summed = NF.rmsnorm_residual_prefill(
        h, gamma=norm.weight, residual=r, eps=norm.variance_epsilon
    )
    assert torch.equal(summed, r + h)
    torch.testing.assert_close(out, norm(r + h), rtol=0, atol=0)
    out0, none = NF.rmsnorm_residual_prefill(
        h, gamma=norm.weight, residual=None, eps=norm.variance_epsilon
    )
    assert none is None
    torch.testing.assert_close(out0, norm(h), rtol=0, atol=0)
