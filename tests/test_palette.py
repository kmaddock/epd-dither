"""Tests for the palette module."""

import numpy as np
import torch
from scipy.spatial import ConvexHull

from dither.gamut import gamut_map_to_panel
from dither.palette import (
    NUM_COLOURS,
    PALETTE_RGB_255,
    delta_e_matrix,
    lab_to_rgb,
    linear_to_srgb,
    palette_lab_np,
    palette_reference_rgb,
    palette_rgb,
    panel_gamut_halfspaces,
    rgb_to_lab,
    srgb_to_linear,
)


def test_panel_gamut_halfspaces_bound_every_ink():
    normals, offsets = panel_gamut_halfspaces()
    inks = srgb_to_linear(np.array(PALETTE_RGB_255, dtype=np.float32) / 255.0)

    assert normals.shape[1] == 3
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)
    assert (inks @ normals.T + offsets).max() <= 1e-6


def test_panel_gamut_halfspaces_enclose_a_real_volume():
    normals, offsets = panel_gamut_halfspaces()
    inks = srgb_to_linear(np.array(PALETTE_RGB_255, dtype=np.float32) / 255.0)

    centroid = inks.mean(axis=0)

    assert (centroid @ normals.T + offsets).max() < -1e-3


def test_panel_gamut_excludes_saturated_srgb():
    normals, offsets = panel_gamut_halfspaces()

    for primary in np.eye(3):
        colour = srgb_to_linear(primary)
        assert (colour @ normals.T + offsets).max() > 0.0


def test_gamut_mapping_keeps_blue_green_highlights_reproducible():
    # A cyan ramp spans the dark and bright faces shared by green and blue.
    scale = torch.linspace(0.05, 1.0, 64)
    srgb = torch.tensor([0.3, 0.9, 1.0])[:, None] * scale
    mapped = gamut_map_to_panel(srgb[:, None, :])[:, 0, :].T.numpy()

    inks = srgb_to_linear(np.array(PALETTE_RGB_255, dtype=np.float64) / 255.0)
    hull = ConvexHull(inks).equations
    distances = srgb_to_linear(mapped) @ hull[:, :3].T + hull[:, 3]
    assert distances.max() <= 1e-6


def test_palette_has_six_colours():
    assert NUM_COLOURS == 6
    assert len(PALETTE_RGB_255) == 6


def test_palette_rgb_tensor_shape():
    t = palette_rgb()
    assert t.shape == (6, 3)
    assert t.min() >= 0.0 and t.max() <= 1.0


def test_palette_reference_mix_uses_linear_light():
    palette = np.array(PALETTE_RGB_255, dtype=np.float32) / 255.0
    black_white_linear = (
        np.asarray(srgb_to_linear(palette[0]))
        + np.asarray(srgb_to_linear(palette[1]))
    ) / 2.0
    expected = linear_to_srgb(black_white_linear)

    references = palette_reference_rgb().numpy()
    np.testing.assert_allclose(references[1], expected, atol=1e-6)


def test_rgb_lab_roundtrip():
    rgb = np.array([0.5, 0.3, 0.8], dtype=np.float32)
    lab = rgb_to_lab(rgb)
    back = lab_to_rgb(lab)
    np.testing.assert_allclose(back, rgb, atol=1e-3)


def test_delta_e_matrix_symmetric():
    d = delta_e_matrix()
    assert d.shape == (6, 6)
    np.testing.assert_allclose(d, d.T, atol=1e-4)
    np.testing.assert_allclose(np.diag(d), 0.0, atol=1e-4)


def test_palette_lab_shape():
    lab = palette_lab_np()
    assert lab.shape == (6, 3)
