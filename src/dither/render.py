"""Differentiable palette rendering.

Given a per-cell state (logits over the palette channels), render a soft RGB
image via `palette.T @ softmax(state)`. This lets the losses see colours rather
than raw logits, and is fully differentiable.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .gamut import linear_to_srgb, srgb_to_linear
from .palette import palette_rgb


def render_probs(probs: torch.Tensor, palette: torch.Tensor | None = None) -> torch.Tensor:
    """Render palette probabilities into sRGB without applying softmax.

    Palette colours are mixed in linear light because that is how a panel
    actually combines sub-pixel/neighbouring colours. Mixing the sRGB values
    directly would also distort the straight-through gradient by the sRGB
    transfer curve, biasing the optimiser towards darkening bright pixels.
    """
    if palette is None:
        palette = palette_rgb(probs.device)
    linear = torch.einsum("...nhw,nc->...chw", probs, srgb_to_linear(palette))
    return linear_to_srgb(linear)


def straight_through_probs(state: torch.Tensor, temperature: float) -> torch.Tensor:
    """Return hard one-hot palette choices with softmax gradients."""
    soft = F.softmax(state / temperature, dim=1)
    hard = F.one_hot(soft.argmax(dim=1), num_classes=soft.shape[1])
    hard = hard.permute(0, 3, 1, 2).to(soft.dtype)
    return hard + soft - soft.detach()


def render(state: torch.Tensor, palette: torch.Tensor | None = None) -> torch.Tensor:
    """Render soft state into RGB.

    Args:
        state: (B, N, H, W) logits over N palette channels.
        palette: (N, 3) RGB palette in [0, 1]. Defaults to the canonical palette.

    Returns:
        (..., 3, H, W) soft RGB image in [0, 1].
    """
    if palette is None:
        palette = palette_rgb(state.device)
    probs = F.softmax(state, dim=-3)
    return render_probs(probs, palette)


def hard_argmax(state: torch.Tensor) -> torch.Tensor:
    """Return the palette index map (B, 1, H, W) of ints in [0, N)."""
    return state.argmax(dim=1, keepdim=True)


def render_hard(state: torch.Tensor, palette: torch.Tensor | None = None) -> torch.Tensor:
    """Render a hard (palette-exact) RGB image from the argmax index map."""
    if palette is None:
        palette = palette_rgb(state.device)
    idx = hard_argmax(state)  # (B, 1, H, W)
    rgb = palette[idx.squeeze(1)]  # (B, H, W, 3)
    return rgb.permute(0, 3, 1, 2)  # (B, 3, H, W)
