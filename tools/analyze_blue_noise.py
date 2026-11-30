#!/usr/bin/env python3
"""Score the blue-noise mask with Bart Wronski's spectral loss components.

Wronski's "Optimizing blue noise dithering" post (2020-04-26) designs a dither
matrix by gradient descent on three differentiable terms, and those same terms
are a ready-made yardstick for a mask that was built some other way:

* ``blue_noise_loss`` -- squared spectrum under a low-frequency weight that is
  zero at DC and rises to the cutoff. It is the "no low frequencies" property
  written as a single number, and it is the term that actually makes a pattern
  blue.
* ``histogram_loss`` -- squared distance between the sorted values and a uniform
  ramp. A rank permutation satisfies this by construction, so it is a check that
  the mask really is a permutation and not, say, a clipped Gaussian.
* ``spectrum_uniformity_loss`` -- a Laplacian plus first differences of the
  *spectrum*, which penalises spikes (a Bayer matrix is the pathological case:
  a handful of enormous bins and nothing else).

The absolute values mean little on their own -- Wronski tuned his weights for
his own optimizer -- so every number is reported next to white noise and a
tiled Bayer matrix, which bracket the range from "no spectral shaping at all"
to "maximally spiky". The mask should sit far below both on the blue-noise term
and near zero on the histogram term.

A radially averaged power spectrum is reported alongside, because it is the
conventional way to read a blue-noise mask and it separates the two things the
scalar losses blend together: how much low-frequency energy survives, and where
the energy peaks.

Two metrics Wronski does not have are added because they catch what his three
terms miss:

* ``axis_excess`` -- power on the frequency axes over the off-axis power, which
  sees the 2x2 block and grid structure a radially averaged spectrum averages
  away.
* ``local_cv`` -- the spread of local ink density across thresholds. The
  histogram term only says the values are uniform over the whole frame; this
  says the density is uniform *locally* at every level, which is what actually
  stops a dither from clumping.

Usage:
    ./.venv/bin/python tools/analyze_blue_noise.py
    ./.venv/bin/python tools/analyze_blue_noise.py --size 256 --plot runs/bluenoise.png
    ./.venv/bin/python tools/analyze_blue_noise.py --colour
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dither.baselines import (  # noqa: E402
    BLUE_NOISE_SHAPE,
    BLUE_NOISE_SIGMA,
    bayer_matrix,
    blue_noise_mask,
    colour_blue_noise_masks,
)

# Wronski's cutoff, in the [-1, 1]^2 coordinate system his weight grid uses
# (the corner is sqrt(2), so 0.7 is a little past the half-diagonal).
CUTOFF_FREQ = 0.7


# ---------------------------------------------------------------------------
# Wronski's loss components (numpy ports of the notebook's jax functions)
# ---------------------------------------------------------------------------
def spectrum(m: np.ndarray) -> np.ndarray:
    """Magnitude spectrum with the constant term moved to the centre."""
    return np.abs(np.fft.fftshift(np.fft.fft2(m)))


def _wronski_radius(shape: tuple[int, int]) -> np.ndarray:
    """Frequency radius in Wronski's units: 0 at DC, 2 at the corner.

    His notebook builds this from ``linspace(1, -1, SIZE)`` squared, which is
    the *squared* frequency radius, not the distance -- the corner is 2, not
    sqrt(2). Normalising each axis by its own Nyquist keeps the same 0..2 range
    on a rectangular grid.
    """
    height, width = shape
    fy = np.fft.fftshift(np.fft.fftfreq(height)) / 0.5
    fx = np.fft.fftshift(np.fft.fftfreq(width)) / 0.5
    return fy[:, None] ** 2 + fx[None, :] ** 2


def blue_noise_loss(m: np.ndarray, cutoff: float = CUTOFF_FREQ) -> float:
    """Squared spectrum under a low-frequency weight; lower is bluer.

    The weight is zero at DC and grows linearly to `cutoff`, so the term charges
    only the low frequencies a dither must not have. It is squared, so a single
    bad low-frequency bin costs far more than a broad mild excess.
    """
    weights = np.maximum(cutoff - _wronski_radius(m.shape), 0.0) / cutoff
    return float(np.sum(weights**2 * spectrum(m) ** 2) / m.size)


def histogram_loss(m: np.ndarray) -> float:
    """Squared distance from the sorted values to a uniform ramp; lower is flatter.

    A rank permutation is uniform by construction, so this should be ~0 for the
    mask and large for anything with a shaped value distribution.
    """
    reference = np.linspace(-1.0, 1.0, m.size)
    return float(np.sum((np.sort(m.ravel()) - reference) ** 2))


def spectrum_uniformity_loss(m: np.ndarray) -> float:
    """Laplacian plus first differences of the spectrum; lower is smoother.

    Charges spikes in the spectrum, which is what a structured pattern like
    Bayer produces and what a good blue-noise mask avoids.
    """
    s = spectrum(m)
    laplacian = (
        -4.0 * s
        + np.roll(s, 1, axis=1)
        + np.roll(s, -1, axis=1)
        + np.roll(s, 1, axis=0)
        + np.roll(s, -1, axis=0)
    ) / 5.0
    g_x = (s - np.roll(s, 1, axis=0)) / 2.0
    g_y = (s - np.roll(s, 1, axis=1)) / 2.0
    return float(
        (np.sum(laplacian**2) + np.sum(g_x**2) + np.sum(g_y**2)) / m.size
    )


# ---------------------------------------------------------------------------
# Radially averaged power spectrum
# ---------------------------------------------------------------------------
def radial_power_spectrum(
    field: np.ndarray, nbins: int = 64
) -> tuple[np.ndarray, np.ndarray]:
    """Radially averaged power spectrum of a zero-mean field.

    Returns (power, frequency): the mean power per radial bin and the bin
    centres as a fraction of Nyquist.
    """
    field = field.astype(np.float64)
    field = field - field.mean()
    power = np.abs(np.fft.fft2(field)) ** 2
    height, width = field.shape
    fy = np.fft.fftfreq(height)[:, None]
    fx = np.fft.fftfreq(width)[None, :]
    radius = np.sqrt(fy**2 + fx**2)

    edges = np.linspace(0.0, radius.max(), nbins + 1)
    index = np.digitize(radius.ravel(), edges) - 1
    flat_power = power.ravel()
    valid = (index >= 0) & (index < nbins)

    sums = np.bincount(index[valid], weights=flat_power[valid], minlength=nbins)
    counts = np.bincount(index[valid], minlength=nbins)
    mean = sums / np.maximum(counts, 1)

    centres = 0.5 * (edges[:-1] + edges[1:]) / 0.5  # as a fraction of Nyquist
    return mean, centres


def axis_excess(field: np.ndarray) -> float:
    """Power on the horizontal/vertical frequency axes over the off-axis power.

    A mask with axis-aligned structure -- a 2x2 block pattern, a grid, a
    resampling artifact -- puts extra energy on the fx=0 and fy=0 lines, which
    is exactly where a radially averaged spectrum cannot see it. Isotropic blue
    noise reads ~1; a pattern that repeats every two pixels reads far above 1.
    """
    field = field.astype(np.float64)
    field = field - field.mean()
    power = np.abs(np.fft.fft2(field)) ** 2
    height, width = field.shape
    fy = np.fft.fftfreq(height)[:, None]
    fx = np.fft.fftfreq(width)[None, :]
    on_axis = (np.abs(fy) < 1e-9) | (np.abs(fx) < 1e-9)
    on_axis[0, 0] = False  # DC is not structure
    off_axis = ~on_axis
    return float(power[on_axis].mean() / max(power[off_axis].mean(), 1e-12))


def local_density_cv(
    field: np.ndarray,
    levels: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9),
    window: int = 16,
) -> float:
    """Spread of local ink density across thresholds; lower is more even.

    The histogram term only says the mask's values are uniformly distributed
    over the whole frame. What stops a dither from clumping is that the density
    is uniform *locally* at every threshold: thresholding at 25% must leave a
    quarter of the pixels inked in every window, not a quarter overall with
    some windows empty and others solid. This is the number that predicts
    visible clumping, and it is the property void-and-cluster is built to
    optimise -- so it is the one to watch if the mask build ever changes.

    Returns the mean, over thresholds, of the coefficient of variation of the
    windowed density. Zero is a perfectly even field; white noise reads ~3x
    higher.

    Read this next to ``axis_excess``, not alone: a Bayer matrix scores *better*
    than blue noise here (0.007 vs 0.027) because a rigid screen is perfectly
    even -- it just pays for it with the grid structure that axis_excess and
    spectrum_uniformity_loss catch. Even density is necessary, not sufficient.
    """
    from scipy import ndimage

    unit = (field + 1.0) / 2.0  # back to the [0, 1) threshold field
    scores = []
    for level in levels:
        binary = (unit < level).astype(np.float64)
        local = ndimage.uniform_filter(binary, size=window)
        scores.append(local.std() / max(local.mean(), 1e-9))
    return float(np.mean(scores))


def raps_summary(field: np.ndarray) -> dict[str, float]:
    """Scalar readings off the radially averaged spectrum."""
    power, freq = radial_power_spectrum(field)
    total = power.sum()
    if total <= 0:
        return {
            "low_fraction": 0.0,
            "high_fraction": 0.0,
            "peak_freq": 0.0,
            "axis_excess": 0.0,
            "local_cv": 0.0,
        }
    low = power[freq < 0.1].sum() / total
    high = power[freq > 0.5].sum() / total
    peak = float(freq[int(np.argmax(power))])
    return {
        "low_fraction": float(low),
        "high_fraction": float(high),
        "peak_freq": peak,
        "axis_excess": axis_excess(field),
        "local_cv": local_density_cv(field),
    }


# ---------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------
def white_noise(shape: tuple[int, int], seed: int = 0) -> np.ndarray:
    """Uniform white noise on [-1, 1], the same range Wronski initialises from."""
    rng = np.random.default_rng(seed)
    return (rng.random(shape) - 0.5) * 2.0


def bayer_reference(shape: tuple[int, int]) -> np.ndarray:
    """A tiled Bayer matrix on [-1, 1]: the maximally spiky spectrum."""
    height, width = shape
    matrix = bayer_matrix(8)
    tiled = np.tile(matrix, (height // 8 + 1, width // 8 + 1))[:height, :width]
    return tiled * 2.0 - 1.0


def to_signed(mask: np.ndarray) -> np.ndarray:
    """Map a [0, 1) rank mask onto [-1, 1], the range the losses assume."""
    return mask.astype(np.float64) * 2.0 - 1.0


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def score(name: str, field: np.ndarray) -> dict[str, float]:
    return {
        "name": name,
        "blue_noise": blue_noise_loss(field),
        "histogram": histogram_loss(field),
        "uniformity": spectrum_uniformity_loss(field),
        **raps_summary(field),
    }


def print_table(rows: list[dict[str, float]]) -> None:
    header = (
        f"{'pattern':<22}{'blue-noise':>12}{'histogram':>12}{'uniformity':>12}"
        f"{'low-frac':>10}{'high-frac':>11}{'peak':>7}{'axis':>8}{'local-cv':>10}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['name']:<22}{row['blue_noise']:>12.4g}{row['histogram']:>12.4g}"
            f"{row['uniformity']:>12.4g}{row['low_fraction']:>10.4f}"
            f"{row['high_fraction']:>11.4f}{row['peak_freq']:>7.3f}"
            f"{row['axis_excess']:>8.3f}{row['local_cv']:>10.4f}"
        )


def plot(mask: np.ndarray, path: Path) -> None:
    """Save the mask, its spectrum and its RAPS against white noise."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    signed = to_signed(mask)
    white = white_noise(mask.shape)
    mask_power, freq = radial_power_spectrum(signed)
    white_power, _ = radial_power_spectrum(white)

    figure, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(mask, cmap="gray", interpolation="nearest")
    axes[0].set_title("mask")
    axes[1].imshow(np.log1p(spectrum(signed)), cmap="magma")
    axes[1].set_title("log spectrum")
    axes[2].plot(freq, mask_power / mask_power.max(), label="mask")
    axes[2].plot(freq, white_power / white_power.max(), label="white", alpha=0.6)
    axes[2].set_xlabel("frequency (fraction of Nyquist)")
    axes[2].set_ylabel("normalised power")
    axes[2].set_title("radially averaged power spectrum")
    axes[2].legend()
    for axis in axes[:2]:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    print(f"\nwrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--size",
        type=int,
        default=0,
        help="analyse a size x size crop of the cached panel mask",
    )
    parser.add_argument(
        "--colour",
        action="store_true",
        help="also score the three coupled colour masks",
    )
    parser.add_argument("--plot", type=Path, default=None, help="save a figure here")
    args = parser.parse_args()

    # Crop the cached panel mask rather than building a smaller one: a fresh
    # 256x256 void-and-cluster mask is a different object with a different
    # spectrum, so it would not answer "is the mask we ship blue".
    panel = blue_noise_mask(*BLUE_NOISE_SHAPE, BLUE_NOISE_SIGMA)
    if args.size:
        mask = panel[: args.size, : args.size]
    else:
        mask = panel
    print(
        f"mask: {mask.shape[1]}x{mask.shape[0]}  sigma={BLUE_NOISE_SIGMA:g}  "
        f"range=[{mask.min():.4f}, {mask.max():.4f}]  mean={mask.mean():.4f}"
    )

    rows = [
        score("blue-noise mask", to_signed(mask)),
        score("white noise", white_noise(mask.shape)),
        score("bayer 8x8", bayer_reference(mask.shape)),
    ]
    print()
    print_table(rows)

    if args.colour:
        print("\ncolour masks (grown against each other):")
        colour_rows = []
        for channel, channel_mask in enumerate(colour_blue_noise_masks(*BLUE_NOISE_SHAPE)):
            colour_rows.append(score(f"channel {channel}", to_signed(channel_mask)))
        print_table(colour_rows)

    if args.plot:
        plot(mask, args.plot)


if __name__ == "__main__":
    main()
