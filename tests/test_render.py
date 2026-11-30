"""Tests for rendering and palette-exactness."""

import torch

from dither.palette import PALETTE_RGB_255
from dither.render import hard_argmax, render, render_hard, render_probs, straight_through_probs


def test_render_shape():
    state = torch.randn(2, 6, 16, 16)
    out = render(state)
    assert out.shape == (2, 3, 16, 16)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_render_is_differentiable():
    state = torch.randn(1, 6, 8, 8, requires_grad=True)
    out = render(state)
    out.sum().backward()
    assert state.grad is not None


def test_straight_through_render_is_hard_and_differentiable():
    state = torch.randn(1, 6, 8, 8, requires_grad=True)
    probs = straight_through_probs(state, temperature=0.5)
    out = render_probs(probs)

    expected = torch.zeros_like(probs).scatter_(1, state.argmax(dim=1, keepdim=True), 1.0)
    torch.testing.assert_close(probs, expected, atol=1e-7, rtol=0.0)
    torch.testing.assert_close(probs.sum(dim=1), torch.ones(1, 8, 8))
    out.square().sum().backward()
    assert state.grad is not None
    assert torch.count_nonzero(state.grad) > 0


def test_hard_argmax_shape():
    state = torch.randn(1, 6, 8, 8)
    idx = hard_argmax(state)
    assert idx.shape == (1, 1, 8, 8)
    assert idx.min() >= 0 and idx.max() <= 5


def test_palette_exactness():
    """The hard-rendered output must use exactly the 6 palette RGB values."""
    state = torch.randn(1, 6, 32, 32)
    rgb = render_hard(state)
    rgb = (rgb * 255.0).round().int()
    palette = torch.tensor(PALETTE_RGB_255)
    # Every pixel must be one of the palette colours.
    for c in range(3):
        assert set(rgb[0, c].flatten().tolist()) <= set(palette[:, c].tolist())
