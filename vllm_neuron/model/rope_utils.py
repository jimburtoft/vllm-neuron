# SPDX-License-Identifier: Apache-2.0
"""RoPE frequency helpers shared by models and draft models.

``rope_inv_freq`` returns the inverse frequencies and the cos/sin scale
(``attention_factor``) of a RoPE configuration, with the same values as the
Hugging Face ``ROPE_INIT_FUNCTIONS`` for the supported types:

* ``default`` (or no ``rope_scaling``)
* ``linear``
* ``llama3``
* ``yarn`` (with ``truncate``, ``mscale`` / ``mscale_all_dim`` and
  ``attention_factor``)

Other types raise, so a model never falls back to plain RoPE without notice.
"""

from __future__ import annotations

import math

import torch

SUPPORTED_ROPE_TYPES = ("default", "linear", "llama3", "yarn")


def rope_type_of(rope_scaling: dict | None) -> str:
    """Return the RoPE type of a ``rope_scaling`` dict (``default`` for None).

    Example:
        >>> rope_type_of({"rope_type": "yarn", "factor": 4.0})
        'yarn'
        >>> rope_type_of(None)
        'default'
    """
    if not rope_scaling:
        return "default"
    return rope_scaling.get("rope_type", rope_scaling.get("type", "default")) or "default"


def _default_inv_freq(head_dim: int, rope_theta: float, device=None) -> torch.Tensor:
    return 1.0 / (
        rope_theta
        ** (torch.arange(0, head_dim, 2, dtype=torch.float, device=device) / head_dim)
    )


def _llama3(inv_freq: torch.Tensor, p: dict) -> torch.Tensor:
    factor = p.get("factor", 1.0)
    low = p.get("low_freq_factor", 1.0)
    high = p.get("high_freq_factor", 4.0)
    orig = p.get("original_max_position_embeddings", 8192)
    low_wavelen = orig / low
    high_wavelen = orig / high
    wavelen = 2 * math.pi / inv_freq
    scaled = torch.where(wavelen > low_wavelen, inv_freq / factor, inv_freq)
    smooth = (orig / wavelen - low) / (high - low)
    smoothed = (1 - smooth) * scaled / factor + smooth * scaled
    medium = ~(wavelen < high_wavelen) & ~(wavelen > low_wavelen)
    return torch.where(medium, smoothed, scaled)


def _yarn(
    head_dim: int, rope_theta: float, p: dict, max_position_embeddings, device=None
) -> tuple[torch.Tensor, float]:
    factor = p.get("factor")
    orig = p.get("original_max_position_embeddings")
    if orig is None:
        orig = max_position_embeddings
    if factor is None:
        factor = max_position_embeddings / orig
    attention_factor = p.get("attention_factor")
    mscale = p.get("mscale")
    mscale_all_dim = p.get("mscale_all_dim")

    def get_mscale(scale, m=1.0):
        return 1.0 if scale <= 1 else 0.1 * m * math.log(scale) + 1.0

    if attention_factor is None:
        if mscale and mscale_all_dim:
            attention_factor = float(
                get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dim)
            )
        else:
            attention_factor = get_mscale(factor)
    beta_fast = p.get("beta_fast") or 32
    beta_slow = p.get("beta_slow") or 1
    truncate = p.get("truncate", True)

    def correction_dim(num_rot):
        return (head_dim * math.log(orig / (num_rot * 2 * math.pi))) / (
            2 * math.log(rope_theta)
        )

    low = correction_dim(beta_fast)
    high = correction_dim(beta_slow)
    if truncate:
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, head_dim - 1)
    if low == high:
        high += 0.001
    ramp = torch.clamp(
        (torch.arange(head_dim // 2, dtype=torch.float32, device=device) - low)
        / (high - low),
        0,
        1,
    )
    pos_freqs = rope_theta ** (
        torch.arange(0, head_dim, 2, dtype=torch.float, device=device) / head_dim
    )
    extrapolation = 1.0 / pos_freqs
    interpolation = 1.0 / (factor * pos_freqs)
    extra_factor = 1 - ramp
    inv_freq = interpolation * (1 - extra_factor) + extrapolation * extra_factor
    return inv_freq, float(attention_factor)


def rope_inv_freq(
    head_dim: int,
    rope_theta: float,
    rope_scaling: dict | None = None,
    max_position_embeddings: int | None = None,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, float]:
    """Return ``(inv_freq [head_dim // 2], attention_factor)``.

    ``attention_factor`` multiplies cos and sin (1.0 except for YaRN).

    Raises:
        NotImplementedError: For a RoPE type not in ``SUPPORTED_ROPE_TYPES``.

    Example:
        >>> f, a = rope_inv_freq(8, 10000.0)
        >>> f.shape, a
        (torch.Size([4]), 1.0)
    """
    rope_type = rope_type_of(rope_scaling)
    if rope_type == "default":
        return _default_inv_freq(head_dim, rope_theta, device), 1.0
    if rope_type == "linear":
        inv = _default_inv_freq(head_dim, rope_theta, device) / rope_scaling["factor"]
        return inv, 1.0
    if rope_type == "llama3":
        return _llama3(_default_inv_freq(head_dim, rope_theta, device), rope_scaling), 1.0
    if rope_type == "yarn":
        return _yarn(head_dim, rope_theta, rope_scaling, max_position_embeddings, device)
    raise NotImplementedError(
        f"rope_type {rope_type!r} is not supported; supported: {SUPPORTED_ROPE_TYPES}"
    )


class ScaledRotaryEmbedding(torch.nn.Module):
    """Rotate-half RoPE with any supported ``rope_scaling``.

    ``forward(position_ids, device, dtype)`` returns ``(cos, sin)`` of shape
    ``[T, head_dim]`` (``cat(freqs, freqs)``), scaled by ``attention_factor``,
    the layout of ``Qwen3RotaryEmbedding``.
    """

    def __init__(
        self,
        head_dim: int,
        rope_theta: float,
        rope_scaling: dict | None = None,
        max_position_embeddings: int | None = None,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.max_position_embeddings = max_position_embeddings
        # Validate (and fail early on an unsupported type).
        _, self.attention_factor = rope_inv_freq(
            head_dim, rope_theta, rope_scaling, max_position_embeddings
        )

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        return rope_inv_freq(
            self.head_dim,
            self.rope_theta,
            self.rope_scaling,
            self.max_position_embeddings,
            device=device,
        )[0]

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self._compute_inv_freq(device)
        freqs = (inv_freq[:, None].float() @ position_ids[None, :].float()).transpose(0, 1)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos(), emb.sin()
        if self.attention_factor != 1.0:
            cos = cos * self.attention_factor
            sin = sin * self.attention_factor
        return cos.to(dtype=dtype), sin.to(dtype=dtype)
