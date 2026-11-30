"""Spectral quality of the blue-noise mask, scored with Wronski's losses.

The mask is built by void-and-cluster, not by the gradient descent in Bart
Wronski's "Optimizing blue noise dithering" post, but his three loss components
are a ready-made yardstick for any mask: no low frequencies, a uniform
histogram, and a spectrum without spikes. These tests pin the mask's readings
against white noise and a Bayer matrix, which bracket the range.

The mask is built here rather than read from the disk cache: the cache is
gitignored, so a fresh checkout has none. A 256x256 build takes a few seconds
and is blue enough for the ratios below to be unambiguous.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dither.baselines import _void_and_cluster  # noqa: E402

# The tool is a script, not a package module, so load it by path.
_spec = importlib.util.spec_from_file_location(
    "analyze_blue_noise", ROOT / "tools" / "analyze_blue_noise.py"
)
analysis = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(analysis)

SIZE = 256


@pytest.fixture(scope="module")
def mask() -> np.ndarray:
    """A freshly built mask, on [-1, 1] as the losses assume."""
    ranks = _void_and_cluster(SIZE, SIZE, 1.5, None, channels=1)[0]
    return analysis.to_signed((ranks.astype(np.float32) + 0.5) / (SIZE * SIZE))


@pytest.fixture(scope="module")
def white() -> np.ndarray:
    return analysis.white_noise((SIZE, SIZE))


def test_mask_is_a_uniform_permutation(mask):
    """A rank mask is uniform by construction, so the histogram term is ~0."""
    assert analysis.histogram_loss(mask) < 1e-3


def test_mask_has_far_less_low_frequency_energy_than_white_noise(mask, white):
    """The defining property: the low-frequency weight must be near zero.

    Measured at ~1/65 of white noise's; the bound is loose so a small change in
    the mask build does not trip it.
    """
    assert analysis.blue_noise_loss(mask) < 0.1 * analysis.blue_noise_loss(white)


def test_mask_low_frequency_fraction_is_small(mask):
    """Almost all the power sits above 0.1 of Nyquist."""
    summary = analysis.raps_summary(mask)
    assert summary["low_fraction"] < 0.05
    assert summary["high_fraction"] > 0.9


def test_mask_spectrum_peaks_at_high_frequency(mask):
    """Blue noise concentrates its energy near Nyquist, not at DC."""
    assert analysis.raps_summary(mask)["peak_freq"] > 0.6


def test_mask_has_no_axis_aligned_structure(mask, white):
    """No 2x2 block or grid pattern: the frequency axes carry no excess power.

    This is the regression guard for the "dither looks like 2x2 blocks" scare,
    which was a display artifact -- the mask itself must stay isotropic.
    """
    assert analysis.axis_excess(mask) < 1.0
    assert analysis.axis_excess(mask) < analysis.axis_excess(white)


def test_mask_density_is_locally_even(mask, white):
    """At every threshold the ink must be spread evenly, not clumped.

    The histogram term only covers the whole frame; this is the local property
    that actually stops visible clumping, and it is what void-and-cluster
    optimises. Measured at ~3x more even than white noise.
    """
    assert analysis.local_density_cv(mask) < 0.5 * analysis.local_density_cv(white)


def test_bayer_is_far_spikier_than_the_mask(mask):
    """The uniformity term must separate a structured pattern from blue noise.

    The separation is only ~5x: the mask's own spectrum carries periodogram
    noise, so its Laplacian is not small in absolute terms. The bound is set
    below that so it still fails if the mask ever grows real spikes.
    """
    bayer = analysis.bayer_reference((SIZE, SIZE))
    assert analysis.spectrum_uniformity_loss(bayer) > 3 * analysis.spectrum_uniformity_loss(
        mask
    )
