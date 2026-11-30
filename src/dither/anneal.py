"""GPU simulated-annealing dithering to the six-ink panel palette.

This refines a coverage blue-noise index map into a palette-exact dither whose
apparent colour -- the dither seen through the eye's own spatial low-pass -- is
closer to the source, gamut-mapped by default. `--skip-gamut-map` uses the fitted
source directly. It follows the reconstruction-and-Metropolis loop from the
dithering/annealing discussion thread, adapted so that pixel
proposals that cannot interact are evaluated together on the accelerator.

The optimization state is a `(H, W)` `uint8` palette-index map. Every quantity
that drives a proposal -- the multi-scale reconstruction, the proposal scores,
the random draws, and the acceptance decision -- lives on the accelerator (CUDA
or MPS). The CPU only decodes the source, handles window events, copies
previews, and persists state.

The delta computation is the hot spot, and is written to avoid the gather and
the `(n, 3, window, window)` intermediate that a naive per-pixel window score
needs. Because a phase's pixels are one `window` apart their windows tile the
frame, so the score is a reshape and a reduction, and because their supports are
disjoint the quadratic term collapses to a precomputed per-pixel constant. The
bilateral single-pixel path uses optional fused CUDA or Metal kernels. CPU is
also a supported device; `--device` overrides automatic accelerator selection.

By default the optimizer descends greedily: a proposed ink is taken exactly when
it lowers the objective. Measured on this loss the greedy path reaches a lower
energy than the Metropolis schedule at every seed tried, and it is monotone by
construction. `--metropolis` restores stochastic uphill acceptance, which still
has a role if a future objective has a basin worth escaping.

Proposals are drawn from the ideal ink weighting by default: the same simplex
coverage mix the coverage dither solves, clamped so no ink is impossible and
renormalized. This concentrates annealing effort on the inks that matter at
each pixel instead of sampling uniformly over all six.

`--blue-noise-proposals` draws the proposal variate from the panel's blue-noise
mask instead of white noise, rolled by a fresh random offset every phase. The
mask is a permutation of the uniform ranks, so the ink distribution is
unchanged; what changes is that neighbouring pixels' picks are anti-correlated
rather than independent, which is the same spatial character the coverage
dither's threshold carries. The per-phase roll keeps the mask from baking its
own pattern into the dither as a fixed bias.

A Gaussian reconstruction low-pass spreads a flip's energy across an image edge,
which asks the dither to smooth over detail the eye can still see; that is what
produces dither boundaries along sharp edges. `--bilateral` swaps the Gaussian
for a *guided* (joint) bilateral filter whose range weights come from the fixed
source target. Because the guidance is fixed, the filter stays linear in
the render -- the incremental reconstruction and the exact phase deltas are
untouched -- while the spatial kernel is modulated by the target's own edge
structure, so the dither is not scored against an ink mix smeared across an edge.

Greedy single-pixel descent reaches a discrete local minimum where no one-pixel
change lowers the objective, and then stops: measured on a photograph its
acceptance rate collapses to about 0.3%. That is a combinatorial barrier, not a
thermal one, which is why `--metropolis` (which accepts *uphill single* moves)
never helped. `--move-set` takes the other route and moves several adjacent
pixels as one unit, scored by one exact joint delta so their interaction is
included rather than approximated. A joint move can be downhill where no member
is downhill alone, so grouped descent keeps going after single-pixel descent has
frozen. `quad-transpose` (swap two of four adjacent pixels) is the best measured;
`single` remains the default and is bit-for-bit the original optimizer. Because
the move set changes the phase lattice, and so the schedule, it is part of the
objective for a resume rather than a free choice on reload.

The preview shows the source target alongside the current palette-exact dither,
initial dither, and reconstruction. New frames are
published at most `--fps` times a second (capped at 5), while the optimizer runs
between deadlines.

Usage:
    uv run python -m dither.anneal input.jpg --out runs/anneal/input.png --sweeps 100
    uv run python -m dither.anneal photos/ --out runs/anneal/ --batch --sweeps 100
    uv run python -m dither.anneal --resume runs/anneal/input.png.anneal.pt
"""

from __future__ import annotations

import argparse
import hashlib
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .baselines import (
    _blue_noise_threshold,
    _palette_mix_weights_torch,
    coverage_dither_indices_torch,
)
from .image import fit_to_frame
from .grouped import (
    LAYOUTS,
    MOVE_SETS,
    SINGLE,
    apply_group,
    candidate_layouts,
    joint_group_delta,
    move_rule,
    phase_grid,
    pitch_for,
    propose_group,
)
from .gamut import gamut_map_to_panel
from .palette import (
    NUM_COLOURS,
    PALETTE_RGB_255,
    srgb_to_linear,
)

# Bump when the reconstruction maths changes: a state saved by an older energy
# is not a valid resume for a newer one, and must be rejected rather than
# silently continued with a different objective.
STATE_VERSION = 1
GAMUT_MAP_VERSION = "gamut_map_to_panel:v1"
PALETTE_VERSION = "spectra6-nominal:v1"

DEFAULT_KERNEL_SIZES = (3, 7, 15)
DEFAULT_SCALE_WEIGHTS = (0.25, 0.35, 0.40)
DEFAULT_HVS_MODEL = "alpha-stable"
DEFAULT_ALPHA = 1.05
DEFAULT_DISPERSION = 27.0
DEFAULT_DISPLAY_DPI = 150.0
DEFAULT_VIEWING_DISTANCE_CM = 50.0
ALPHA_KERNEL_SIZE = 31
DEFAULT_LUMA_WEIGHT = 2.0
DEFAULT_CHROMA_WEIGHT = 1.0
DEFAULT_SWEEPS = 100
# Per-sweep perturbation of the reconstruction-scale weights, as a fraction of
# each weight: `jitter=0.5` gives each scale a factor in `[0.5, 1.5]`, then the
# group is renormalized to the original sum so the objective's scale (and so the
# calibrated temperature) is preserved. See `stochastic_weights`.
DEFAULT_WEIGHT_JITTER = 0.5
# Range sigma for the guided bilateral reconstruction, in linear-light RGB
# distance. The gamut-mapped target spans about [0, 1] per channel, so a sigma
# near 0.1 keeps tonal and chromatic edges (a full channel step is 4 sigma, and
# contributes ~0 to the range weight) while leaving smooth gradients weighted
# almost exactly as the Gaussian did.
DEFAULT_RANGE_SIGMA = 0.1
DEFAULT_MIN_TEMPERATURE_RATIO = 0.001
DEFAULT_FPS = 5
MAX_FPS = 60
DEFAULT_AUTOSAVE_SECONDS = 60.0
PRESENTATION_INTERVAL = 1.0 / MAX_FPS
_TEMPERATURE_QUANTILE = 0.75
_TEMPERATURE_ACCEPTANCE = 0.8
# Importance-sampled proposals: each ink's minimum sampling probability, so no
# ink is ever impossible to propose even where its ideal coverage is zero.
DEFAULT_MIN_INK_PROBABILITY = 0.10

PALETTE_NP = np.array(PALETTE_RGB_255, dtype=np.float32) / 255.0
PALETTE_LINEAR = srgb_to_linear(PALETTE_NP).astype(np.float32)


def palette_hash() -> str:
    """Stable hash of the exact RGB values this module renders with."""
    return hashlib.sha256(PALETTE_NP.tobytes()).hexdigest()


def _opponent_matrix() -> torch.Tensor:
    """The fixed linear opponent transform (Y, Cr, Cb) from linear RGB.

    Kept linear so that the effect of one changed ink stays a constant vector
    and its interaction with the reconstruction is exactly computable.
    """
    return torch.tensor(
        [
            [0.2126729, 0.7151522, 0.0721750],
            [0.7873271, -0.7151522, -0.0721750],
            [-0.2126729, -0.7151522, 0.9278250],
        ],
        dtype=torch.float32,
    )


def opponent(rgb: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Apply the opponent transform to a `(3, H, W)` linear-light image."""
    return torch.einsum("ck,kij->cij", matrix.to(rgb), rgb)


def _gaussian_2d(size: int, sigma: float) -> torch.Tensor:
    """A normalised `(size, size)` Gaussian kernel, matching `losses`."""
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    g = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g = g / g.sum()
    return g[:, None] * g[None, :]


def _alpha_stable_2d(
    size: int, alpha: float, dispersion: float, display_dpi: float,
    viewing_distance_cm: float,
) -> torch.Tensor:
    """Sample the radial alpha-sub-Gaussian PSF in visual-angle coordinates.

    González et al., J. Electronic Imaging 17(1), 013004 (2008), Eq. (9):
    h(r) = exp(-gamma' * r**alpha). Their Eq. (3) converts pixels to
    degrees using S = resolution * viewing distance (both in inches).
    Truncation and unit-DC normalization make this a finite convolution kernel.
    """
    scale = display_dpi * viewing_distance_cm / 2.54
    degrees_per_pixel = 180.0 / (torch.pi * scale)
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    radius = torch.sqrt(coords[:, None].square() + coords[None, :].square())
    kernel = torch.exp(-dispersion * (radius * degrees_per_pixel).pow(alpha))
    return kernel / kernel.sum()


class ReconstructionEnergy:
    """The multi-scale reconstruction objective and its exact local deltas.

    The dither is scored by low-pass filtering the exact palette render at a
    few viewing scales and comparing the result to the low-pass filtered target
    in a luminance/chroma opponent space:

        E(z) = sum_s w_s * sum_x [ wY dY_s(x)^2 + wC (dCr_s(x)^2 + dCb_s(x)^2) ]

    A single changed ink moves the reconstruction only inside a
    `(2r+1) x (2r+1)` window, so its energy delta is computable from the current
    blurred residual patches without touching the whole frame. The blurred
    reconstruction is maintained incrementally: because the pixels in one
    lattice phase are exactly `(2r+1)` apart, their kernel supports are
    disjoint, and each accepted phase is a branch-free block update.
    """

    def __init__(
        self,
        target_linear: torch.Tensor,
        kernel_sizes: Sequence[int] = DEFAULT_KERNEL_SIZES,
        scale_weights: Sequence[float] = DEFAULT_SCALE_WEIGHTS,
        luma_weight: float = DEFAULT_LUMA_WEIGHT,
        chroma_weight: float = DEFAULT_CHROMA_WEIGHT,
        chunk: int = 0,
        bilateral: bool = False,
        range_sigma: float = DEFAULT_RANGE_SIGMA,
        hvs_model: str = "gaussian",
        alpha: float = DEFAULT_ALPHA,
        dispersion: float = DEFAULT_DISPERSION,
        display_dpi: float = DEFAULT_DISPLAY_DPI,
        viewing_distance_cm: float = DEFAULT_VIEWING_DISTANCE_CM,
    ) -> None:
        if hvs_model not in ("gaussian", "bilateral", "alpha-stable"):
            raise ValueError(f"unknown HVS model: {hvs_model}")
        if bilateral:
            if hvs_model == "alpha-stable":
                raise ValueError("bilateral and alpha-stable models are mutually exclusive")
            hvs_model = "bilateral"
        if hvs_model == "alpha-stable" and not (
            0 < alpha <= 2 and dispersion > 0 and display_dpi > 0
            and viewing_distance_cm > 0
        ):
            raise ValueError(
                "alpha must be in (0, 2]; dispersion, dpi and distance must be positive"
            )
        if hvs_model == "alpha-stable":
            kernel_sizes = (ALPHA_KERNEL_SIZE,)
            scale_weights = (1.0,)
        if len(kernel_sizes) != len(scale_weights):
            raise ValueError("kernel_sizes and scale_weights must have equal length")
        if any(size < 3 or size % 2 == 0 for size in kernel_sizes):
            raise ValueError("kernel sizes must be odd integers >= 3")
        if range_sigma <= 0.0:
            raise ValueError("range_sigma must be positive")
        self.device = target_linear.device
        self.dtype = torch.float32
        self.target_linear = target_linear.to(self.dtype)
        self.height, self.width = target_linear.shape[-2:]
        self.kernel_sizes = tuple(int(size) for size in kernel_sizes)
        # The **true** objective: the weights `full_energy`, `stats.history`,
        # and `_best_energy` mean. The **active** weights (the plain
        # `scale_weights` / `channel_weights` below) start equal to these and
        # are what the hot loop actually descends; `set_active_weights` moves
        # them per sweep when stochastic weights are on, without touching the
        # true objective. Keeping the two separate is what lets the annealer
        # compare energies across sweeps whose landscape has shifted.
        self.true_scale_weights = tuple(float(weight) for weight in scale_weights)
        self.true_channel_weights = torch.tensor(
            [luma_weight, chroma_weight, chroma_weight],
            device=self.device,
            dtype=self.dtype,
        ).view(1, 3)
        self.scale_weights = self.true_scale_weights
        self.channel_weights = self.true_channel_weights
        self.hvs_model = hvs_model
        self.alpha = float(alpha)
        self.dispersion = float(dispersion)
        self.display_dpi = float(display_dpi)
        self.viewing_distance_cm = float(viewing_distance_cm)
        self.bilateral = hvs_model == "bilateral"
        self.range_sigma = float(range_sigma)
        self.radius = max(self.kernel_sizes) // 2
        self.window = 2 * self.radius + 1
        # Phase coordinate tensors are fixed for the run; cache them so the
        # hot loop does not rebuild `arange` grids every phase. Initialised
        # before the bilateral precompute, which walks the phases.
        self._phase_coords_cache: dict[
            tuple[int, int], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        # Guided tap weights are fixed by the target. One slot holds the phase
        # currently being scored and applied, so the hot loop pays the gather
        # once instead of once per scale; the whole field is never materialised.
        self._guided_cache: torch.Tensor | None = None
        self._guided_cache_key: tuple[int, int] | None = None

        self.matrix = _opponent_matrix().to(self.device)
        self.inverse_matrix = torch.linalg.inv(self.matrix).to(self.dtype)
        self.palette_linear = torch.from_numpy(PALETTE_LINEAR).to(
            device=self.device, dtype=self.dtype
        )
        self.palette_opponent = self.palette_linear @ self.matrix.T  # (N, 3)

        # Each scale's Gaussian is zero-padded up to the shared window so that
        # every scale can be tiled and accumulated with one shape.
        self.kernels: list[torch.Tensor] = []
        for size in self.kernel_sizes:
            kernel = (
                _alpha_stable_2d(
                    size, self.alpha, self.dispersion, self.display_dpi,
                    self.viewing_distance_cm,
                )
                if self.hvs_model == "alpha-stable"
                else _gaussian_2d(size, size / 3.0)
            ).to(self.device, self.dtype)
            pad = (self.window - size) // 2
            self.kernels.append(F.pad(kernel, (pad,) * 4))

        # Guided-bilateral guidance. The range weights are evaluated from this
        # fixed, zero-padded copy of the gamut-mapped target, so the filter is
        # linear in the render: the incremental reconstruction and the exact
        # phase deltas are unchanged, only the tap weights become position
        # dependent. They are never stored whole -- that would be
        # `H * W * window^2 * 3` floats -- but recomputed from this copy on the
        # phase lattice, where a phase's windows tile the frame.
        self.padded_target = (
            F.pad(self.target_linear, (self.radius,) * 4) if self.bilateral else None
        )

        target_opponent = opponent(self.target_linear, self.matrix)
        if self.bilateral:
            # The target is low-passed by the *same* filter as the render, so the
            # residual and the maintained reconstruction stay consistent. Using
            # the Gaussian target under a bilateral render would leave every
            # proposal scored against a mismatched baseline.
            self.blurred_target = self._blur_bilateral_full(target_opponent)
        else:
            self.blurred_target = [
                self._blur(target_opponent, kernel) for kernel in self.kernels
            ]
        # `Q_s(x)` in `tiled_delta`: the weight the objective puts on the
        # in-frame pixels of `x`'s window. Fixed by the kernels and the frame,
        # so it is solved once instead of masked and squared per proposal.
        self.window_energy = self._window_energy()

        self.chunk = chunk if chunk > 0 else max(
            512, 8_000_000 // (self.window * self.window)
        )

    def set_active_weights(
        self,
        scale_weights: Sequence[float],
        channel_weights: torch.Tensor,
    ) -> None:
        """Point the hot loop at a new weight vector; the true one is untouched.

        The hot path (`tiled_delta`, `delta_for_changes`, `apply_phase`) reads
        `self.scale_weights` / `self.channel_weights`, so moving those two is
        all it takes to change the landscape the optimizer descends. The true
        objective (`true_scale_weights` / `true_channel_weights`) is what
        `full_energy`, `stats.history`, and `_best_energy` mean, so it is never
        written here.
        """
        self.scale_weights = tuple(float(w) for w in scale_weights)
        self.channel_weights = channel_weights.view(1, 3)

    # -- reconstruction ----------------------------------------------------
    def _phase_patches(
        self, x: torch.Tensor, a: int, b: int, *, padded: bool = False
    ) -> torch.Tensor:
        """Window patches for one lattice phase, `(n, window, window, 3)`.

        A phase's pixels are exactly `window` apart, so their windows tile the
        frame and the gather is a strided slice plus a reshape -- the same
        tiling `tiled_delta` and `apply_phase` rely on. `padded` says `x`
        already carries the zero border, which is how the hot loop keeps it.
        """
        rows, cols = self.phase_coords(a, b)
        rows_out, cols_out = rows.numel(), cols.numel()
        height, width = rows_out * self.window, cols_out * self.window
        if not padded:
            x = F.pad(x, (self.radius,) * 4)
        return (
            x[:, a : a + height, b : b + width]
            .reshape(3, rows_out, self.window, cols_out, self.window)
            .permute(1, 3, 2, 4, 0)
            .reshape(rows_out * cols_out, self.window, self.window, 3)
        )

    def _patches_at(
        self, x: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor
    ) -> torch.Tensor:
        """Window patches at arbitrary pixels, `(n, window, window, 3)`.

        The general gather behind `_guided_kernel_at`; the phase-lattice fast
        path is `_phase_patches`.
        """
        n = rows.numel()
        offsets = torch.arange(self.window, device=self.device) - self.radius
        patch_rows = (rows + self.radius).view(n, 1, 1) + offsets.view(
            self.window, 1
        )
        patch_cols = (cols + self.radius).view(n, 1, 1) + offsets.view(
            1, self.window
        )
        return x[:, patch_rows, patch_cols].permute(1, 2, 3, 0)

    def _guided_kernel_at(
        self, rows: torch.Tensor, cols: torch.Tensor
    ) -> torch.Tensor:
        """Guided-bilateral tap weights at arbitrary pixels, `(S, n, W, W)`.

        For every pixel and every tap of the shared window, the product of the
        spatial kernel and the range weight

            G_r(x, t) = exp(-||I(x) - I(x + t)||^2 / (2 sigma_r^2))

        evaluated on the fixed gamut-mapped target `I`. The guidance is fixed,
        so this is a constant of the run; it is recomputed rather than stored
        whole, because the full field would be `H * W * window^2 * 3` floats.

        The target is zero-padded by `radius`, so a tap that falls outside the
        frame sees the same zeros the spatial kernel does; its range weight is
        then the in-frame value rather than a black neighbour's.
        """
        patches = self._patches_at(self.padded_target, rows, cols)
        centre = self.target_linear[:, rows, cols].permute(1, 0)[:, None, None, :]
        range_weight = torch.exp(
            -(patches - centre).square().sum(-1) / (2.0 * self.range_sigma**2)
        )
        # `self.kernels[scale]` is already zero-padded up to the shared window,
        # so multiplying by it zeroes the taps outside that scale's own support
        # -- no second pad is needed. The weight is the same for all three
        # opponent channels, so it is returned without a channel axis and
        # broadcast against the `(n, window, window, 3)` patches by the callers.
        guided = [
            range_weight * self.kernels[scale].view(1, self.window, self.window)
            for scale in range(len(self.kernels))
        ]
        return torch.stack(guided, dim=0)

    def _guided_kernel(self, a: int, b: int) -> torch.Tensor:
        """`_guided_kernel_at` for one lattice phase, `(S, n, W, W)`."""
        rows, cols = self.phase_coords(a, b)
        shape = (rows.numel(), cols.numel())
        return self._guided_kernel_at(
            rows[:, None].expand(shape).reshape(-1),
            cols[None, :].expand(shape).reshape(-1),
        )

    def _guided_kernel_cached(self, a: int, b: int) -> torch.Tensor:
        """`_guided_kernel` memoised for the most recent phase only.

        The guidance is fixed, so a phase's tap weights never change. A single
        slot is enough for the hot loop, which scores and then applies the same
        phase back to back, and it keeps the footprint to one phase's taps
        (`H * W * window^2 / phase_count` floats) rather than the whole field,
        which at panel resolution would be several gigabytes.
        """
        if self._guided_cache_key != (a, b):
            self._guided_cache = self._guided_kernel(a, b)
            self._guided_cache_key = (a, b)
        return self._guided_cache

    def guided_kernel_at(
        self, rows: torch.Tensor, cols: torch.Tensor
    ) -> torch.Tensor:
        """Guided tap weights at arbitrary pixels, `(S, n, window, window)`.

        The public entry point for callers outside the per-phase hot loop -- the
        grouped-move scorer in `dither.grouped` gathers a whole phase's members
        in one call, because its members are not one lattice and so cannot use
        the single-slot `_guided_kernel_cached` memo.

        Only meaningful under `bilateral`; the Gaussian path has tap weights
        that depend on the offset alone, so callers use the kernel instead.
        """
        if not self.bilateral:
            raise ValueError("guided tap weights require the bilateral filter")
        return self._guided_kernel_at(rows, cols)

    def phase_offsets(self, pitch: int) -> list[tuple[int, int]]:
        """Every lattice phase offset for a tile spacing of `pitch`.

        `phases` is the `window`-spaced case the single-pixel path uses; this is
        the general form the grouped-move path needs, where a group is wider
        than one pixel and so needs a slightly wider lattice to stay disjoint
        from its neighbours.
        """
        return [(a, b) for a in range(pitch) for b in range(pitch)]

    def grouped_phase_coords(
        self, pitch: int, a: int, b: int, members: tuple[tuple[int, int], ...]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Group origins for one phase on a `pitch`-spaced lattice."""
        return phase_grid(
            self,
            pitch,
            a,
            b,
            max(row for row, _ in members),
            max(col for _, col in members),
        )

    def _blur(self, x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        """Zero-padded spatial blur of a `(3, H, W)` tensor.

        This is the Gaussian path: one fixed kernel, so `conv2d` evaluates the
        whole window sum at once. Under `bilateral` the tap weights vary per
        pixel and the sum is a gather instead -- see `_guided_kernel_at` and
        `_blur_bilateral_full`.
        """
        channels = x.shape[0]
        weight = kernel.view(1, 1, self.window, self.window).expand(
            channels, 1, self.window, self.window
        )
        return F.conv2d(x.unsqueeze(0), weight, groups=channels, padding=self.radius)[0]

    def _blur_bilateral_full(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Guided-bilateral blur of a whole `(3, H, W)` tensor, every scale.

        The range weights vary per pixel, so this cannot be a `conv2d`. It is
        evaluated phase by phase -- the phases partition the frame, so each
        pixel is written exactly once -- which keeps the working set to one
        phase's patches instead of the whole `H * W * window^2 * 3` field. All
        scales are filled in the same pass, so the patch gather is paid once
        rather than once per scale. This is the construction-time path
        (`initial_blurred`); the hot loop uses the tiled form in
        `tiled_delta`/`apply_phase`.
        """
        out = [torch.zeros_like(x) for _ in self.kernels]
        for a, b in self.phases():
            rows, cols = self.phase_coords(a, b)
            if rows.numel() == 0 or cols.numel() == 0:
                continue
            guided = self._guided_kernel_cached(a, b)
            patches = self._phase_patches(x, a, b)
            pixel_rows = rows[:, None].expand(rows.numel(), cols.numel()).reshape(-1)
            pixel_cols = cols[None, :].expand(rows.numel(), cols.numel()).reshape(-1)
            for scale in range(len(self.kernels)):
                contribution = (
                    patches * guided[scale].unsqueeze(-1)
                ).sum(dim=(1, 2))
                out[scale][:, pixel_rows, pixel_cols] = contribution.permute(1, 0)
        return out

    def pad_residual(self, residuals: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """Zero-pad each `(3, H, W)` residual to `(3, H+2r, W+2r)`.

        The padded form is what `tiled_delta`/`apply_phase` consume in the hot
        loop, so the per-phase `F.pad` is paid once at construction instead of
        on every phase.
        """
        return [F.pad(r, (self.radius,) * 4) for r in residuals]

    def unpad_residual(self, residuals: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """Strip the zero border back to the `(3, H, W)` frame."""
        r = self.radius
        return [p[:, r:-r, r:-r] for p in residuals]

    def _window_energy(self) -> list[torch.Tensor]:
        """`Q_s(x) = sum over x's window of k_s^2`, for every pixel `x`.

        A disc of the exact squared kernel is convolved with an all-ones frame
        of the same shape, so the padding reproduces the objective's own
        zero-padded border handling: `Q_s` counts only the window taps that land
        inside the frame, which is exactly the set `_blur` sums over there.

        Depends only on the kernels and the frame size, so it is solved once
        rather than masked and squared again for every proposal.
        """
        if self.bilateral:
            # The effective kernel is `k_s * G_r`, so the quadratic term's
            # weight is the squared mass of that product, not of `k_s` alone.
            return self._bilateral_window_energy()
        ones = torch.ones(
            (1, self.height, self.width), device=self.device, dtype=self.dtype
        )
        return [self._blur(ones, kernel * kernel)[0] for kernel in self.kernels]

    def _bilateral_window_energy(self) -> list[torch.Tensor]:
        """`Q_s(x) = sum over x's window of (k_s * G_r)^2`, per pixel, per scale.

        The range weights are fixed, so this is a plain window sum of the
        squared effective kernel. It is evaluated phase by phase -- the phases
        partition the frame -- so the working set stays one phase's patches
        rather than the whole `H * W * window^2 * 3` field, and all scales are
        filled in the same pass.

        Only the taps that land inside the frame are counted. The reconstruction
        (`apply_phase`) clips out-of-frame taps, and the linear term reads them
        as zero from the padded residual, so the quadratic term must drop them
        too -- otherwise a border pixel's `Q_s` is inflated by the range weight
        of taps that never reach the frame. This mirrors the Gaussian path,
        where the zero-padded convolution of `k_s^2` with an all-ones frame
        counts exactly the in-frame taps.
        """
        out = [
            torch.zeros((self.height, self.width), device=self.device, dtype=self.dtype)
            for _ in self.kernels
        ]
        offsets = torch.arange(self.window, device=self.device) - self.radius
        for a, b in self.phases():
            rows, cols = self.phase_coords(a, b)
            if rows.numel() == 0 or cols.numel() == 0:
                continue
            guided = self._guided_kernel_cached(a, b)
            # A tap at offset `di` from pixel row `r` is in-frame iff
            # `0 <= r + di < H`; same for columns. The mask is the outer
            # product of the two, so `mask[i, j, di, dj]` is 1 exactly when the
            # tap lands inside the frame.
            row_in = (rows[:, None] + offsets[None, :] >= 0) & (
                rows[:, None] + offsets[None, :] < self.height
            )
            col_in = (cols[:, None] + offsets[None, :] >= 0) & (
                cols[:, None] + offsets[None, :] < self.width
            )
            mask = row_in[:, None, :, None] & col_in[None, :, None, :]
            for scale in range(len(self.kernels)):
                out[scale][rows[:, None], cols[None, :]] = (
                    guided[scale]
                    .reshape(rows.numel(), cols.numel(), self.window, self.window)
                    .mul(mask)
                    .square()
                    .sum(dim=(2, 3))
                )
        return out

    def render_opponent(self, indices: torch.Tensor) -> torch.Tensor:
        """The exact palette render of `indices`, in opponent space."""
        return self.palette_opponent[indices].permute(2, 0, 1)

    def initial_blurred(self, indices: torch.Tensor) -> list[torch.Tensor]:
        """Blur the render at every scale; the start of the incremental state."""
        render = self.render_opponent(indices)
        if self.bilateral:
            return self._blur_bilateral_full(render)
        return [self._blur(render, kernel) for kernel in self.kernels]

    def initial_residual(self, indices: torch.Tensor) -> list[torch.Tensor]:
        """Initial per-scale reconstruction minus the fixed blurred target."""
        return [
            blurred - target
            for blurred, target in zip(
                self.initial_blurred(indices), self.blurred_target
            )
        ]

    def energy_tensor(
        self,
        blurred_render: Sequence[torch.Tensor],
        *,
        residual: bool = False,
        weights: str = "active",
    ) -> torch.Tensor:
        """The objective as a 0-dim device tensor, so the hot loop can compare
        it without a host round-trip.

        `weights` selects which weight pair scores the render: `"active"` (the
        default) is the landscape the optimizer is currently descending, and
        `"true"` is the fixed objective that `full_energy`, `stats.history`,
        and `_best_energy` mean. When stochastic weights are off the two are
        identical; when they are on, only the per-sweep bookkeeping should
        score with `"true"`.
        """
        if weights == "true":
            scale_weights = self.true_scale_weights
            channel_weights = self.true_channel_weights
        else:
            scale_weights = self.scale_weights
            channel_weights = self.channel_weights
        total = torch.zeros((), device=self.device, dtype=self.dtype)
        for weight, blurred, target in zip(
            scale_weights, blurred_render, self.blurred_target
        ):
            difference = blurred if residual else blurred - target
            total = total + weight * (
                channel_weights.view(3, 1, 1) * difference.square()
            ).sum()
        return total

    def energy_from_blurred(self, blurred_render: Sequence[torch.Tensor]) -> float:
        """The objective value implied by a maintained blurred reconstruction."""
        return float(self.energy_tensor(blurred_render))

    def full_energy(self, indices: torch.Tensor) -> float:
        """The objective from scratch; used for reporting and verification.

        Always scored with the **true** weights, so a measurement of the final
        state is comparable across runs regardless of the active landscape.
        """
        return float(
            self.energy_tensor(
                self.initial_blurred(indices), weights="true"
            )
        )

    def reconstruction_srgb(
        self,
        blurred_render: Sequence[torch.Tensor],
        scale: int | None = None,
        *,
        residual: bool = False,
    ) -> torch.Tensor:
        """Invert the maintained opponent blurs back to an sRGB preview.

        This is the image the eye would see if it low-passed the dither, so it
        can be compared directly against the gamut-mapped source. Each scale's
        opponent blur is inverse-transformed and encoded back to sRGB; the
        result is the same low-pass at the same viewing scale.

        Args:
            blurred_render: the maintained per-scale reconstructions.
            scale: when given, only that one scale is transformed, which is all
                a preview needs and skips the inverse transform on the rest.
        """
        inverse = self.inverse_matrix
        selected = range(len(blurred_render)) if scale is None else (scale,)
        previews = []
        for index in selected:
            blurred = blurred_render[index]
            if residual:
                blurred = blurred + self.blurred_target[index]
            rgb_linear = torch.einsum("kc,cij->kij", inverse, blurred)
            previews.append(linear_to_srgb_torch(rgb_linear))
        return torch.stack(previews, dim=0)

    # -- phases ------------------------------------------------------------
    def phases(self) -> list[tuple[int, int]]:
        """Every lattice phase offset `(row mod P, column mod P)`."""
        return [(a, b) for a in range(self.window) for b in range(self.window)]

    def phase_coords(self, a: int, b: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The pixel rows and columns belonging to one phase."""
        cached = self._phase_coords_cache.get((a, b))
        if cached is not None:
            return cached
        rows = torch.arange(
            a, max(a, self.height), self.window, device=self.device, dtype=torch.int32
        )
        cols = torch.arange(
            b, max(b, self.width), self.window, device=self.device, dtype=torch.int32
        )
        self._phase_coords_cache[(a, b)] = (rows, cols)
        return rows, cols

    def tiled_delta(
        self,
        indices: torch.Tensor,
        a: int,
        b: int,
        proposed: torch.Tensor,
        blurred_render: Sequence[torch.Tensor],
        *,
        residual: bool = False,
        padded: bool = False,
        current: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact deltas for one whole lattice phase `(a, b)`, row-major.

        A phase's pixels are exactly `window` apart, so their windows *tile* the
        frame: the patch for pixel `(a + i*window, b + j*window)` starts at
        `(a + i*window, b + j*window)` in the zero-padded frame. That makes the
        window sum a `reshape` plus a reduction instead of a gather, and removes
        the `(n, 3, window, window)` intermediate entirely.

        Because the supports are disjoint, only the `p == q` term of
        `sum_x B(x)^2` survives, which is what collapses the quadratic into the
        precomputed `window_energy`:

            dE = sum_s w_s sum_c w_c (2 D_c B_sc(x) + D_c^2 Q_s(x))

        with `B_sc` the residual weighted by the kernel over `x`'s window. This
        is algebraically identical to the masked patch sum, to float32 rounding.

        Args:
            indices: `(H, W)` current palette indices.
            a, b: the phase offset, as returned by `phases`.
            proposed: `(R, C)` proposed palette indices, `R = len(phase_coords[0])`.
            blurred_render: the maintained per-scale reconstructions.

        Returns:
            `(R * C,)` float tensor of `E(proposed) - E(current)`, row-major.
        """
        rows, cols = self.phase_coords(a, b)
        rows_out, cols_out = rows.numel(), cols.numel()
        out = torch.zeros(rows_out * cols_out, device=self.device, dtype=self.dtype)
        if rows_out == 0 or cols_out == 0:
            return out

        proposed = proposed.reshape(rows_out, cols_out)
        if current is None:
            current = indices[rows[:, None], cols[None, :]]
        change = (
            self.palette_opponent[proposed] - self.palette_opponent[current]
        ).reshape(rows_out * cols_out, 3)
        channel_weight = self.channel_weights.view(3)
        height, width = rows_out * self.window, cols_out * self.window

        for scale, (weight, blurred, target, kernel, q_s) in enumerate(
            zip(
                self.scale_weights,
                blurred_render,
                self.blurred_target,
                self.kernels,
                self.window_energy,
            )
        ):
            if padded:
                # `blurred_render` is already the zero-padded residual, so the
                # per-phase `F.pad` (and its full-frame fill) is skipped.
                padded_diff = blurred
            else:
                difference = blurred if residual else blurred - target
                # `F.pad` on a `(3, H, W)` tensor pads the two spatial axes, so
                # no batch dimension (and no full-frame copy) is needed.
                padded_diff = F.pad(difference, (self.radius,) * 4)
            # The window sum is a reshape and a reduction, with the kernel
            # broadcast over the trailing window axes -- no gather, and no
            # `(n, 3, window, window)` intermediate to materialise. With
            # `bilateral` the kernel is the guided range weights instead, which
            # are fixed by the target, so the tiling is unchanged.
            if self.bilateral:
                # The guided weights vary per pixel, so the tap weights are
                # gathered on the same lattice and the sum is a reduction over
                # the trailing window axes. The result is reshaped back to the
                # channel-first tile layout the Gaussian path produces.
                tiles = (
                    self._phase_patches(padded_diff, a, b, padded=True)
                    * self._guided_kernel_cached(a, b)[scale].unsqueeze(-1)
                ).sum(dim=(1, 2))
                tiles = tiles.reshape(rows_out, cols_out, 3).permute(2, 0, 1)
            else:
                tiles = (
                    padded_diff[:, a : a + height, b : b + width]
                    .reshape(3, rows_out, self.window, cols_out, self.window)
                    * kernel.view(1, 1, self.window, 1, self.window)
                ).sum(dim=(2, 4))
            # The weight each pixel's own window carries, gathered on the same
            # lattice -- a plain strided slice, no padding needed.
            q = q_s[a::self.window, b::self.window].reshape(-1)
            # Row-major pixel order is (row_out, col_out), but the tile sum left
            # the channel first, so permute the channel back to last.
            moved = tiles.permute(1, 2, 0).reshape(rows_out * cols_out, 3)
            term = 2.0 * change * moved + change.square() * q[:, None]
            out = out + weight * (term * channel_weight).sum(1)
        return out

    def delta_for_changes(
        self,
        indices: torch.Tensor,
        rows: torch.Tensor,
        cols: torch.Tensor,
        proposed: torch.Tensor,
        blurred_render: Sequence[torch.Tensor],
        *,
        residual: bool = False,
    ) -> torch.Tensor:
        """Exact energy delta of setting each `(row, col)` pixel to `proposed`.

        All deltas are computed against the same `blurred_render`, so a whole
        lattice phase -- whose pixels have disjoint affected regions -- can be
        scored in one pass and the results are additive. `tiled_delta` is
        the fast path for exactly that case and is what the optimizer uses;
        this general form exists for arbitrary coordinate lists (tests, and any
        caller scoring pixels that are not one lattice phase).

        Args:
            indices: `(H, W)` current palette indices.
            rows, cols: `(n,)` integer pixel coordinates.
            proposed: `(n,)` proposed palette indices (each a different ink).
            blurred_render: the maintained per-scale reconstructions.

        Returns:
            `(n,)` float tensor of `E(proposed) - E(current)`.
        """
        n = rows.numel()
        delta = torch.zeros(n, device=self.device, dtype=self.dtype)
        if n == 0:
            return delta
        change = self.palette_opponent[proposed] - self.palette_opponent[
            indices[rows, cols]
        ]
        changed_square = change.square()
        channel_weight = self.channel_weights.view(3)
        for start in range(0, n, self.chunk):
            stop = min(start + self.chunk, n)
            block_rows = rows[start:stop]
            block_cols = cols[start:stop]
            subtotal = torch.zeros(stop - start, device=self.device, dtype=self.dtype)
            for scale, (weight, blurred, target, kernel, q_s) in enumerate(
                zip(
                    self.scale_weights,
                    blurred_render,
                    self.blurred_target,
                    self.kernels,
                    self.window_energy,
                )
            ):
                difference = blurred if residual else blurred - target
                # `G_sc(x) = sum over x's window of res_sc * k_s`, the field the
                # changes move. The kernels are symmetric, so `conv2d` evaluates
                # this same window sum with the objective's own zero padding.
                if self.bilateral:
                    # The guided weights vary per pixel, so the window sum is a
                    # gather and a reduction rather than a convolution.
                    gathered = (
                        self._patches_at(
                            F.pad(difference, (self.radius,) * 4),
                            block_rows,
                            block_cols,
                        )
                        * self._guided_kernel_at(block_rows, block_cols)[
                            scale
                        ].unsqueeze(-1)
                    ).sum(dim=(1, 2))
                else:
                    gathered = self._blur(difference, kernel)[
                        :, block_rows, block_cols
                    ].permute(1, 0)
                linear = (
                    2.0 * (channel_weight * change[start:stop] * gathered).sum(1)
                )
                quadratic = (channel_weight * changed_square[start:stop]).sum(1) * (
                    q_s[block_rows, block_cols]
                )
                subtotal = subtotal + weight * (linear + quadratic)
            delta[start:stop] = subtotal
        return delta

    def apply_phase(
        self,
        blurred_render: Sequence[torch.Tensor],
        indices: torch.Tensor,
        rows: torch.Tensor,
        cols: torch.Tensor,
        proposed: torch.Tensor,
        accepted: torch.Tensor,
        phase_offset: tuple[int, int],
        *,
        padded: bool = False,
        current_2d: torch.Tensor | None = None,
    ) -> None:
        """Scatter accepted ink changes into the state and reconstruction.

        `rows` and `cols` are the phase's unique row and column coordinates,
        and `proposed`/`accepted` are flattened in `(len(rows), len(cols))`
        row-major order, matching `phase_coords`. The block expansion exploits
        the phase lattice: pixels sit exactly one window apart, so their kernel
        supports are disjoint and the whole phase's contribution to each scale
        is one reshape-and-add.

        Only the phase's own pixels are touched: the state update is a scatter
        over the lattice coordinates rather than a full-frame `where`. Rejected
        changes are zeroed on-device before the dense, contiguous block
        expansion, avoiding a host synchronization to inspect the mask.
        """
        block_rows = rows.numel()
        block_cols = cols.numel()
        proposed_2d = proposed.reshape(block_rows, block_cols)
        accepted_2d = accepted.reshape(block_rows, block_cols)
        if current_2d is None:
            current_2d = indices[rows][:, cols]
        change_2d = self.palette_opponent[proposed_2d] - self.palette_opponent[current_2d]
        change_2d = change_2d * accepted_2d[:, :, None].to(self.dtype)
        blocks = change_2d.permute(2, 0, 1).contiguous()
        top = phase_offset[0] - self.radius
        left = phase_offset[1] - self.radius
        for scale, kernel in enumerate(self.kernels):
            if self.bilateral:
                # The guided weights vary per pixel, so the phase's taps are
                # gathered on the lattice and the block expansion is the same
                # reshape-and-add, with the tap weights in place of the kernel.
                # The flat order is (row_out, col_out), so the reshape is
                # `(R, C, W, W)` and the permute moves the column axis next to
                # the row axis to match the broadcast below.
                guided = (
                    self._guided_kernel_cached(phase_offset[0], phase_offset[1])[
                        scale
                    ]
                    .reshape(block_rows, block_cols, self.window, self.window)
                    .permute(0, 2, 1, 3)
                )
                field = (
                    blocks[:, :, None, :, None]
                    * guided.view(
                        1, block_rows, self.window, block_cols, self.window
                    )
                )
            else:
                field = (
                    blocks[:, :, None, :, None]
                    * kernel.view(1, 1, self.window, 1, self.window)
                )
            # Broadcast shape (C, R, Wr, Cc, Wc): flattening the row dims gives
            # block_row-major, kernel_row-minor positions, which is exactly the
            # phase lattice's (pitch = window) row ordering.
            field = field.reshape(
                3, block_rows * self.window, block_cols * self.window
            )
            # The field extends past the frame for border phases; clip it so
            # only in-frame reconstruction positions are updated. In the padded
            # buffer the frame sits at `[radius, radius + H)`, so the clipped
            # write is shifted by `radius`; the padding border stays zero, which
            # is exactly what `tiled_delta` reads for the zero-padded objective.
            r0 = max(0, -top)
            r1 = min(field.shape[1], self.height - top)
            c0 = max(0, -left)
            c1 = min(field.shape[2], self.width - left)
            if r1 <= r0 or c1 <= c0:
                continue
            if padded:
                blurred_render[scale][
                    :,
                    top + r0 + self.radius : top + r1 + self.radius,
                    left + c0 + self.radius : left + c1 + self.radius,
                ] += field[:, r0:r1, c0:c1]
            else:
                blurred_render[scale][
                    :, top + r0 : top + r1, left + c0 : left + c1
                ] += field[:, r0:r1, c0:c1]

        # Scatter only the phase's pixels, keeping the current ink where the
        # move was rejected. Both operands are phase-sized, not full-frame.
        settled = torch.where(accepted_2d, proposed_2d, current_2d)
        indices[rows[:, None], cols[None, :]] = settled.to(indices.dtype)


# ---------------------------------------------------------------------------
# Temperature schedule
# ---------------------------------------------------------------------------
def calibrate_temperature(
    energy: ReconstructionEnergy,
    indices: torch.Tensor,
    blurred_render: Sequence[torch.Tensor],
    generator: torch.Generator,
    quantile: float = _TEMPERATURE_QUANTILE,
    acceptance: float = _TEMPERATURE_ACCEPTANCE,
    *,
    residual: bool = False,
    distribution: torch.Tensor | None = None,
    padded: bool = False,
    mask: torch.Tensor | None = None,
) -> float:
    """Pick `T0` from the positive deltas at the initial state.

    Temperature is meaningless until it is scaled to the actual energy deltas,
    so it is calibrated so that a representative uphill move starts with about
    `acceptance` probability: `T0 = -Q(quantile) / log(acceptance)`, with `Q`
    the requested quantile of the uphill deltas. A state with no uphill moves
    has no scale to calibrate from, and falls back to a tiny positive value.

    When `distribution` is given, proposals are drawn from it (importance
    sampling) so the calibrated temperature reflects the same proposal
    distribution the optimizer will use; otherwise it falls back to uniform
    random proposals.
    """
    positives: list[torch.Tensor] = []
    for a, b in energy.phases():
        rows, cols = energy.phase_coords(a, b)
        if rows.numel() == 0 or cols.numel() == 0:
            continue
        shape = (rows.numel(), cols.numel())
        pixel_rows = rows[:, None].expand(shape).reshape(-1)
        pixel_cols = cols[None, :].expand(shape).reshape(-1)
        current = indices[pixel_rows, pixel_cols]
        variate = (
            blue_noise_variate(mask, pixel_rows, pixel_cols, generator)
            if mask is not None
            else None
        )
        if distribution is not None:
            flat = pixel_rows * energy.width + pixel_cols
            proposed = sample_proposals(
                distribution, flat, current, generator, variate=variate
            )
        else:
            proposed = uniform_proposals(current, generator, variate=variate)
        delta = energy.tiled_delta(
            indices,
            a,
            b,
            proposed.reshape(shape),
            blurred_render,
            residual=residual,
            padded=padded,
        )
        positives.append(delta[delta > 0.0])
    if not positives or sum(int(p.numel()) for p in positives) == 0:
        return 1e-6
    stacked = torch.cat(positives)
    threshold = torch.quantile(stacked, quantile)
    return float(-threshold / np.log(acceptance))


def scheduled_temperature(
    t0: float,
    min_ratio: float,
    phase_index: int,
    cooling_phases: int,
) -> float:
    """Geometric temperature at a global phase index, clamped at `T_min`."""
    t_min = t0 * min_ratio
    if cooling_phases <= 0:
        return t_min
    fraction = min(1.0, max(0.0, phase_index / cooling_phases))
    return float(t0 * (min_ratio**fraction))


def stochastic_weights(
    scale_weights: Sequence[float],
    channel_weights: Sequence[float],
    jitter: float,
    generator: torch.Generator,
) -> tuple[tuple[float, ...], torch.Tensor]:
    """Perturb each weight by ±`jitter`, then renormalize to the original mean.

    Wronski scales each loss component by an independent `uniform(0, 1)`, which
    halves the loss magnitude on average. Renormalizing instead keeps the
    objective's scale fixed, so the calibrated temperature stays valid and the
    reported history stays comparable in magnitude.

    `jitter=0.0` returns the inputs unchanged (bit-for-bit the current
    behaviour); `jitter=1.0` gives each weight a factor in `[0, 2]`. Each group
    is renormalized so `sum(active) == sum(true)` within float tolerance.

    Args:
        scale_weights: the true per-scale weights.
        channel_weights: the true per-channel weights `(luma, chroma, chroma)`.
        jitter: the half-width of the uniform perturbation, in `[0, 1]`.
        generator: the annealer's device RNG, drawn once per sweep.

    Returns:
        `(active_scale_weights, active_channel_weights)` where the channel
        weights are a `(1, 3)` device tensor.
    """
    scale = tuple(float(w) for w in scale_weights)
    channel = tuple(float(w) for w in channel_weights)
    if jitter <= 0.0:
        return scale, torch.tensor(
            channel, device=generator.device, dtype=torch.float32
        ).view(1, 3)

    def perturb(values: Sequence[float]) -> list[float]:
        n = len(values)
        factors = 1.0 + jitter * (
            2.0 * torch.rand(n, generator=generator, device=generator.device) - 1.0
        )
        perturbed = [v * float(f) for v, f in zip(values, factors.tolist())]
        total = sum(values)
        current = sum(perturbed)
        if current > 0.0:
            perturbed = [v * total / current for v in perturbed]
        return perturbed

    active_scale = perturb(scale)
    active_channel = perturb(channel)
    return tuple(active_scale), torch.tensor(
        active_channel, device=generator.device, dtype=torch.float32
    ).view(1, 3)


# ---------------------------------------------------------------------------
# Metropolis acceptance
# ---------------------------------------------------------------------------
def metropolis_accept(
    delta: torch.Tensor, temperature: float, uniform: torch.Tensor
) -> torch.Tensor:
    """Downhill always accepted; uphill accepted against `log(u) < -dE / T`.

    The log form avoids an unnecessary exponential and behaves better as the
    temperature approaches zero: any `u < 1` gives a finite `log(u)`, so an
    uphill move is rejected exactly when `-dE / T` falls below it.
    """
    if temperature <= 0.0:
        return delta <= 0.0
    tiny = torch.finfo(uniform.dtype).tiny
    uphill = torch.log(uniform.clamp_min(tiny)) < (-delta / temperature)
    return (delta <= 0.0) | uphill


# ---------------------------------------------------------------------------
# Importance-sampled proposals
# ---------------------------------------------------------------------------
def _clamp_renormalize(weights: torch.Tensor, minimum: float) -> torch.Tensor:
    """Clamp each ink's probability to at least `minimum`, then renormalize.

    The clamp guarantees every ink stays reachable -- a pixel whose ideal mix
    uses none of an ink still proposes it with probability `minimum` -- and the
    renormalization keeps the distribution a valid probability mass function.
    """
    clamped = weights.clamp_min(minimum)
    return clamped / clamped.sum(-1, keepdim=True).clamp_min(1e-9)


def ink_sampling_distribution(
    target_linear: torch.Tensor, minimum: float = DEFAULT_MIN_INK_PROBABILITY
) -> torch.Tensor:
    """The per-pixel proposal distribution over inks, from ideal coverage.

    The ideal ink weighting is exactly the coverage-dither mix: the simplex
    proportions whose linear-light blend reproduces each pixel's colour. Using
    it as the proposal distribution concentrates annealing effort on the inks
    that actually matter at each pixel, instead of drawing uniformly over all
    six. Each ink's probability is clamped to at least `minimum` and the row
    renormalized, so no ink is impossible to propose.

    Args:
        target_linear: `(3, H, W)` linear-light target (the gamut-mapped source).
        minimum: the floor probability applied to every ink before renormalizing.

    Returns:
        `(H, W, NUM_COLOURS)` non-negative probabilities, each pixel summing to one.
    """
    linear_hwc = target_linear.permute(1, 2, 0).contiguous()
    weights = _palette_mix_weights_torch(linear_hwc)
    return _clamp_renormalize(weights, minimum)


def uniform_proposals(
    current: torch.Tensor,
    generator: torch.Generator,
    variate: torch.Tensor | None = None,
) -> torch.Tensor:
    """A uniformly random ink different from `current`, per pixel.

    The offset is drawn from the generator by default, which is white noise.
    When `variate` is given -- the blue-noise mask -- the offset is inverse-CDF
    sampled from it instead: the distribution over the five inks that are not
    already in place is unchanged, but neighbouring pixels' picks are
    anti-correlated rather than independent, which is the spatial character the
    coverage dither's threshold carries.

    Args:
        current: `(n,)` current palette indices.
        generator: the annealer's device RNG.
        variate: `(n,)` uniform variates in [0, 1), or None for white noise.

    Returns:
        `(n,)` int32 proposed palette indices, each different from `current`.
    """
    if variate is None:
        alternate = torch.randint(
            1, NUM_COLOURS, current.shape, generator=generator,
            device=current.device, dtype=torch.int32,
        )
    else:
        # The variate is flattened over the phase's pixels; the single-pixel path
        # passes a shape that already matches, but the grouped path passes
        # `(k, R, C)` current against `(k*R*C,)` variates, so match the shape.
        alternate = (
            (variate.reshape(current.shape) * (NUM_COLOURS - 1))
            .floor()
            .to(torch.int32)
            + 1
        ).clamp_max(NUM_COLOURS - 1)
    return (current + alternate) % NUM_COLOURS


def blue_noise_variate(
    mask: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    """The blue-noise mask sampled at `(rows, cols)` under a random per-phase roll.

    The mask is a permutation of the uniform ranks, so sampling it is a valid
    inverse-CDF variate. Sampling it at a fixed pixel every phase would bake the
    mask's own pattern into the dither as a fixed spatial bias rather than as
    noise, so the buffer is rolled by a fresh random offset each phase: the
    phases decorrelate while each one keeps the mask's blue-noise character.

    The roll is applied as a modular coordinate offset at gather time rather
    than by materialising `torch.roll(mask, ...)`. The two are identical in
    effect, but this touches only the phase's pixels instead of copying the
    whole frame every phase.

    Args:
        mask: `(H, W)` blue-noise threshold field in [0, 1).
        rows: `(n,)` row coordinates to sample.
        cols: `(n,)` column coordinates to sample.
        generator: the annealer's device RNG, for the roll offset.

    Returns:
        `(n,)` variates in [0, 1), the mask rolled by a random offset.
    """
    height, width = mask.shape
    dy = torch.randint(
        height, (1,), generator=generator, device=mask.device, dtype=torch.int32
    )
    dx = torch.randint(
        width, (1,), generator=generator, device=mask.device, dtype=torch.int32
    )
    return mask[(rows + dy) % height, (cols + dx) % width]


def sample_proposals(
    distribution: torch.Tensor,
    pixel_indices: torch.Tensor,
    current_ink: torch.Tensor,
    generator: torch.Generator,
    variate: torch.Tensor | None = None,
) -> torch.Tensor:
    """Draw one proposed ink per pixel by inverse-CDF sampling.

    `distribution` is the full `(H, W, NUM_COLOURS)` per-pixel ink distribution.
    Each pixel's row is gathered by its flat `pixel_indices` (row-major over
    `H*W`), the current ink is zeroed out so a proposal is always a change (the
    annealer never proposes the ink already in place), and the remaining
    probabilities are renormalized. Sampling is inverse-CDF over the cumulative
    distribution, matching the coverage-dither pick.

    Args:
        distribution: `(H, W, NUM_COLOURS)` per-pixel ink probabilities.
        pixel_indices: `(n,)` flat pixel indices into the distribution.
        current_ink: `(n,)` current palette index at each pixel.
        generator: the annealer's device RNG.
        variate: `(n,)` uniform variates in [0, 1) to sample the cumulative
            distribution against, or None to draw white noise from `generator`.
            The blue-noise path passes the rolled mask here.

    Returns:
        `(n,)` int32 proposed palette indices, each different from `current_ink`.
    """
    n = pixel_indices.numel()
    if n == 0:
        return torch.empty(0, dtype=torch.int32, device=distribution.device)
    flat = distribution.reshape(-1, NUM_COLOURS)
    dist = flat[pixel_indices].clone()
    dist = dist.scatter(1, current_ink[:, None].long(), 0.0)
    dist = dist / dist.sum(-1, keepdim=True).clamp_min(1e-9)
    if variate is None:
        variate = torch.rand(n, generator=generator, device=distribution.device)
    proposed = (dist.cumsum(-1) < variate[:, None]).sum(-1)
    return proposed.clamp_max(NUM_COLOURS - 1).to(torch.int32)


# ---------------------------------------------------------------------------
# Preview compositing and scheduling (UI-free so they can be tested)
# ---------------------------------------------------------------------------
def fit_rect(
    image_size: tuple[int, int], window_size: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Aspect-preserving letterbox rect for an image inside a window.

    Returns:
        `(offset_x, offset_y, draw_width, draw_height)` in window pixels.
    """
    image_w, image_h = image_size
    window_w, window_h = window_size
    if image_w <= 0 or image_h <= 0 or window_w <= 0 or window_h <= 0:
        return 0, 0, 0, 0
    scale = min(window_w / image_w, window_h / image_h)
    draw_w = max(1, int(round(image_w * scale)))
    draw_h = max(1, int(round(image_h * scale)))
    offset_x = (window_w - draw_w) // 2
    offset_y = (window_h - draw_h) // 2
    return offset_x, offset_y, draw_w, draw_h


def window_to_image(
    point: tuple[float, float],
    image_size: tuple[int, int],
    window_size: tuple[int, int],
) -> tuple[float, float] | None:
    """Map a window coordinate into image space, clamping the letterbox.

    A cursor in the letterbox clamps to the nearest image edge rather than
    mapping outside the picture.
    """
    image_w, image_h = image_size
    offset_x, offset_y, draw_w, draw_h = fit_rect(image_size, window_size)
    if draw_w <= 0 or draw_h <= 0:
        return None
    x = (point[0] - offset_x) * image_w / draw_w
    y = (point[1] - offset_y) * image_h / draw_h
    x = min(max(x, 0.0), float(image_w))
    y = min(max(y, 0.0), float(image_h))
    return x, y


def composite_quadrants(
    source: np.ndarray,
    dither: np.ndarray,
    reconstruction: np.ndarray,
    blue_noise: np.ndarray,
    split: tuple[int, int],
) -> np.ndarray:
    """Four-way comparison split at an image-space cursor.

    Layout around the cursor `(split_x, split_y)`:

        +----------------+----------------+
        | source         | dither         |
        | (gamut-mapped) | (current)      |
        +----------------+----------------+
        | blue noise     | reconstruction |
        | (init)         | (low-passed)   |
        +----------------+----------------+

    The top row compares the source against the palette-exact dither; the
    bottom row compares the coverage blue-noise start against the dither seen
    through the eye's low-pass, which is the image the optimizer is actually
    matching. One-pixel dividers mark the split, clamped to the image edges.
    """
    shapes = {panel.shape for panel in (source, dither, reconstruction, blue_noise)}
    if len(shapes) != 1:
        raise ValueError("all four panels must share a shape")
    height, width = source.shape[:2]
    split_x = int(min(max(split[0], 0), width))
    split_y = int(min(max(split[1], 0), height))

    composite = np.empty_like(source)
    composite[:split_y, :split_x] = source[:split_y, :split_x]
    composite[:split_y, split_x:] = dither[:split_y, split_x:]
    composite[split_y:, :split_x] = blue_noise[split_y:, :split_x]
    composite[split_y:, split_x:] = reconstruction[split_y:, split_x:]
    if 0 < split_x < width:
        composite[:, split_x - 1] = 255
    if 0 < split_y < height:
        composite[split_y - 1, :] = 255
    return composite


class FrameClock:
    """Fixed-interval presentation clock that skips missed deadlines.

    The cadence is measured with `time.perf_counter`, not iteration count, so a
    slow optimization step cannot make the preview run fast to catch up.
    """

    def __init__(self, interval: float = PRESENTATION_INTERVAL) -> None:
        self.interval = interval
        self.deadline: float | None = None

    def reset(self, now: float) -> None:
        self.deadline = now + self.interval

    def due(self, now: float) -> bool:
        """Whether a frame is due; advances past every missed deadline."""
        if self.deadline is None:
            self.reset(now)
            return False
        if now < self.deadline:
            return False
        # Fixed-interval deadlines, advanced by whole intervals. The epsilon
        # absorbs float error that can otherwise leave a "next" deadline only a
        # rounding step past `now`, which would fire a second, stale frame.
        epsilon = self.interval * 1e-9
        missed = int((now + epsilon - self.deadline) // self.interval) + 1
        self.deadline += missed * self.interval
        return True


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file, read in chunks so large photos do not load at once."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_palette_png(indices: np.ndarray, out_path: str | Path) -> None:
    """Write a palette-exact PNG using the repository's six RGB values."""
    from PIL import Image

    indices = np.asarray(indices)
    rgb = np.take(np.array(PALETTE_RGB_255, dtype=np.uint8), indices.astype(np.uint8), axis=0)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out_img = Image.fromarray(rgb, "RGB")
    out_img = out_img.quantize(dither=Image.Dither.NONE)
    out_img.save(out)


def _atomic_replace(path: Path, writer) -> None:
    """Write through a temporary sibling, then replace, so a crash keeps the old file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    writer(partial)
    partial.replace(path)


def save_state(path: str | Path, state: dict) -> None:
    """Atomically save the resume state."""
    path = Path(path)

    def write(partial: Path) -> None:
        torch.save(state, partial)

    _atomic_replace(path, write)


def load_state(path: str | Path) -> dict:
    """Load a resume state."""
    return torch.load(Path(path), map_location="cpu", weights_only=False)


def build_state(
    *,
    indices: np.ndarray,
    best_indices: np.ndarray,
    current_energy: float,
    best_energy: float,
    sweep: int,
    phase_index: int,
    proposals: int,
    temperature: float,
    t0: float,
    min_ratio: float,
    cooling_sweeps: int,
    total_sweeps: int,
    phase_order: np.ndarray,
    source_path: str,
    source_hash: str,
    shape: tuple[int, int],
    settings: dict,
    seed: int,
    generator_state: torch.Tensor,
) -> dict:
    """Assemble the versioned resume dictionary."""
    return {
        "version": STATE_VERSION,
        "indices": np.asarray(indices, dtype=np.uint8),
        "best_indices": np.asarray(best_indices, dtype=np.uint8),
        "current_energy": float(current_energy),
        "best_energy": float(best_energy),
        "sweep": int(sweep),
        "phase_index": int(phase_index),
        "proposals": int(proposals),
        "temperature": float(temperature),
        "t0": float(t0),
        "min_temperature_ratio": float(min_ratio),
        "cooling_sweeps": int(cooling_sweeps),
        "total_sweeps": int(total_sweeps),
        "phase_order": np.asarray(phase_order, dtype=np.int32),
        "source_path": str(source_path),
        "source_hash": str(source_hash),
        "shape": tuple(int(v) for v in shape),
        "palette": [list(entry) for entry in PALETTE_RGB_255],
        "palette_hash": palette_hash(),
        "palette_version": PALETTE_VERSION,
        "gamut_map_version": GAMUT_MAP_VERSION,
        "settings": dict(settings),
        "seed": int(seed),
        "generator_state": generator_state.cpu(),
    }


def validate_state(
    state: dict,
    *,
    source_hash: str | None = None,
    shape: tuple[int, int] | None = None,
    settings: dict | None = None,
) -> None:
    """Reject a resume state that would silently optimise a different problem."""
    if int(state.get("version", -1)) != STATE_VERSION:
        raise ValueError(
            f"state version {state.get('version')} is not {STATE_VERSION}"
        )
    if state.get("gamut_map_version") != GAMUT_MAP_VERSION:
        raise ValueError(
            f"state gamut map {state.get('gamut_map_version')!r} is not {GAMUT_MAP_VERSION!r}"
        )
    if state.get("palette_hash") != palette_hash():
        raise ValueError("state palette does not match this build's palette")
    if source_hash is not None and state.get("source_hash") != source_hash:
        raise ValueError("state source hash does not match the source image")
    if shape is not None and tuple(state.get("shape", ())) != tuple(shape):
        raise ValueError("state shape does not match the fitted image")
    if settings is not None:
        stored = state.get("settings", {})
        # A key absent from the stored settings was not part of the objective
        # when the state was written, so the current default is the right
        # interpretation -- that is what lets a state saved before an option
        # existed still resume (with the option off, i.e. the old objective).
        defaults = AnnealSettings(
            hvs_model=(
                stored["hvs_model"] if "hvs_model" in stored
                else "bilateral" if stored.get("bilateral") else "gaussian"
            )
        ).as_dict()
        mismatched = {
            key: (stored.get(key, defaults.get(key)), value)
            for key, value in settings.items()
            if stored.get(key, defaults.get(key)) != value
        }
        if mismatched:
            raise ValueError(f"state settings do not match: {mismatched}")


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------
@dataclass
class AnnealSettings:
    """Every value that changes the objective or the schedule."""

    kernel_sizes: tuple[int, ...] = DEFAULT_KERNEL_SIZES
    scale_weights: tuple[float, ...] = DEFAULT_SCALE_WEIGHTS
    hvs_model: str = DEFAULT_HVS_MODEL
    alpha: float = DEFAULT_ALPHA
    dispersion: float = DEFAULT_DISPERSION
    display_dpi: float = DEFAULT_DISPLAY_DPI
    viewing_distance_cm: float = DEFAULT_VIEWING_DISTANCE_CM
    luma_weight: float = DEFAULT_LUMA_WEIGHT
    chroma_weight: float = DEFAULT_CHROMA_WEIGHT
    chunk: int = 0
    importance_sample: bool = False
    min_ink_probability: float = DEFAULT_MIN_INK_PROBABILITY
    # Draw the proposal variate from the panel's blue-noise mask (rolled by a
    # fresh random offset each phase) instead of white noise. It changes the
    # proposal distribution, so it is part of the objective for a resume.
    blue_noise_proposals: bool = False
    skip_gamut_map: bool = False
    greedy: bool = True
    bilateral: bool = False
    range_sigma: float = DEFAULT_RANGE_SIGMA
    # Which pixels a proposal may move together. `SINGLE` is the historical
    # one-pixel-per-site move set; the grouped sets move 2 or 4 adjacent pixels
    # as one unit, which lets greedy descent escape the discrete local minimum
    # a single-pixel move set freezes at. Part of the objective *and* the
    # schedule (a wider group needs a wider lattice, so the phase count
    # changes), so it must match for a resume.
    move_set: str = SINGLE
    # Randomize the reconstruction-scale weights once per sweep, so the
    # landscape keeps shifting under the optimizer instead of letting it settle
    # into one basin. Unlike `greedy`, this changes the *trajectory* and makes
    # `stats.history` incomparable between runs, so it is part of the objective
    # for a resume: a resumed run must not silently switch modes.
    stochastic_weights: bool = False
    weight_jitter: float = DEFAULT_WEIGHT_JITTER

    def __post_init__(self) -> None:
        if self.hvs_model not in ("alpha-stable", "gaussian", "bilateral"):
            raise ValueError(f"unknown HVS model: {self.hvs_model}")
        if self.bilateral:
            self.hvs_model = "bilateral"
        self.bilateral = self.hvs_model == "bilateral"

    def as_dict(self) -> dict:
        # `greedy` is deliberately absent: it selects the descent rule, not the
        # objective, so a state saved before greedy existed still resumes (the
        # CLI flag then decides which rule the continued run uses). Everything
        # here must match for a resume, per `validate_state`.
        return {
            "kernel_sizes": list(self.kernel_sizes),
            "scale_weights": list(self.scale_weights),
            "hvs_model": self.hvs_model,
            "alpha": self.alpha,
            "dispersion": self.dispersion,
            "display_dpi": self.display_dpi,
            "viewing_distance_cm": self.viewing_distance_cm,
            "luma_weight": self.luma_weight,
            "chroma_weight": self.chroma_weight,
            "importance_sample": self.importance_sample,
            "min_ink_probability": self.min_ink_probability,
            "blue_noise_proposals": self.blue_noise_proposals,
            "skip_gamut_map": self.skip_gamut_map,
            "bilateral": self.bilateral,
            "range_sigma": self.range_sigma,
            "move_set": self.move_set,
            "stochastic_weights": self.stochastic_weights,
            "weight_jitter": self.weight_jitter,
        }


@dataclass
class AnnealStats:
    """Running counters reported in the title bar and on exit."""

    sweep: int = 0
    phase_index: int = 0
    proposals: int = 0
    accepted_downhill: int = 0
    accepted_uphill: int = 0
    temperature: float = 0.0
    current_energy: float = 0.0
    best_energy: float = float("inf")
    initial_energy: float = 0.0
    history: list[float] = field(default_factory=list)


class Annealer:
    """The optimizer state machine, independent of any window or CLI."""

    def __init__(
        self,
        energy: ReconstructionEnergy,
        settings: AnnealSettings,
        *,
        indices: torch.Tensor | None = None,
        start_indices: torch.Tensor | None = None,
        seed: int = 0,
        sweeps: int = DEFAULT_SWEEPS,
        cooling_sweeps: int | None = None,
        temperature: float | None = None,
        min_temperature_ratio: float = DEFAULT_MIN_TEMPERATURE_RATIO,
        fused_bilateral: bool = True,
        cuda_graphs: bool = True,
    ) -> None:
        self.energy = energy
        self.settings = settings
        self.device = energy.device
        self._cuda_graph_runner = None
        self._cuda_graphs_enabled = bool(cuda_graphs) and self.device.type == "cuda"
        self.seed = int(seed)
        self.greedy = bool(settings.greedy)
        self.stochastic_weights = bool(settings.stochastic_weights)
        self.weight_jitter = float(settings.weight_jitter)
        self.sweeps = int(sweeps)
        self.cooling_sweeps = (
            int(cooling_sweeps) if cooling_sweeps is not None else max(1, self.sweeps)
        )
        self.min_temperature_ratio = float(min_temperature_ratio)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(self.seed)

        if indices is None:
            raise ValueError("indices are required")
        self.indices = indices.to(self.device, torch.int32).clone()
        self.reconstruction_residual = energy.initial_residual(self.indices)
        # The zero-padded residual is what the hot loop consumes; it is built
        # once here and maintained in place by `apply_phase`, so the per-phase
        # `F.pad` (and its full-frame fill) is skipped. `reconstruction_residual`
        # is kept as a view into the padded buffer so the two stay in sync after
        # every in-place update.
        self.padded_residual = energy.pad_residual(self.reconstruction_residual)
        self.reconstruction_residual = energy.unpad_residual(self.padded_residual)

        self.stats = AnnealStats()
        self.stats.initial_energy = float(
            energy.energy_tensor(self.reconstruction_residual, residual=True)
        )
        self.stats.current_energy = self.stats.initial_energy
        self.stats.best_energy = self.stats.initial_energy
        # Device-resident best state, updated in place (no clone per phase), and
        # aliased as `best_indices` for the serializer.
        self.best_indices = self.indices.clone()
        self._best_indices = self.best_indices
        # Device-resident mirrors of the counters, so the hot loop never reads
        # a scalar back to the host. `sync_stats` copies them out for reporting.
        self._current_energy = torch.tensor(
            self.stats.initial_energy, device=self.device, dtype=self.energy.dtype
        )
        self._best_energy = self._current_energy.clone()
        self._downhill = torch.zeros((), device=self.device, dtype=torch.int64)
        self._uphill = torch.zeros((), device=self.device, dtype=torch.int64)
        # The coverage blue-noise start, kept for the comparison panel. On a
        # fresh run it is the incoming state; on a resume it is recomputed by
        # the CLI and passed in, so the panel always shows the true start.
        self.start_indices = (
            start_indices.to(self.device, torch.int32).clone()
            if start_indices is not None
            else self.indices.clone()
        )

        self.phase_count = len(self.energy.phases())
        # Grouped-move state. `single` keeps the historical lattice and phase
        # count exactly; a grouped move set widens the lattice just enough that
        # a group's kernel footprint stays inside its own tile, so neighbouring
        # groups are disjoint and their exact joint deltas add. That also sets
        # the phase count, and so the temperature schedule.
        self.move_set = settings.move_set
        self.layout, self.group_rule, self.oriented = move_rule(self.move_set)
        self.members = LAYOUTS[self.layout]
        self.grouped = self.move_set != SINGLE
        if self.grouped:
            self.pitch = pitch_for(self.energy, self.move_set)
            self._phase_offsets = self.energy.phase_offsets(self.pitch)
            self.phase_count = len(self._phase_offsets)
            self._layout_candidates = candidate_layouts(self.move_set)
            # The pitch is the widest candidate's, so every orientation is
            # scored against the same lattice and the phase count never moves.
            self._grid_cache: dict[
                tuple[int, int, tuple[tuple[int, int], ...]],
                tuple[torch.Tensor, torch.Tensor],
            ] = {}
        # The importance-sampling proposal distribution is a pre-process step:
        # it is derived once from the fixed target and reused for every phase.
        # When disabled, proposals fall back to uniform random inks.
        self.distribution = (
            ink_sampling_distribution(
                energy.target_linear, settings.min_ink_probability
            )
            if settings.importance_sample
            else None
        )
        # The blue-noise proposal variate, when enabled: the panel's threshold
        # mask, sampled under a fresh random roll each phase. Built once here
        # because it is a constant of the run.
        self.blue_noise = (
            torch.from_numpy(_blue_noise_threshold(energy.height, energy.width))
            .to(device=self.device, dtype=energy.dtype)
            if settings.blue_noise_proposals
            else None
        )
        if self.greedy:
            # Greedy takes only downhill moves, so T is never consulted.
            # Skipping calibration also skips a full scoring pass over every
            # phase, which is pure cost when nothing reads the result.
            self.t0 = 0.0
        else:
            self.t0 = (
                float(temperature)
                if temperature is not None
                else calibrate_temperature(
                    energy,
                    self.indices,
                    self.reconstruction_residual,
                    self.generator,
                    residual=True,
                    distribution=self.distribution,
                    mask=self.blue_noise,
                )
            )
        self.cooling_phases = max(1, self.cooling_sweeps * self.phase_count)
        self.stats.temperature = self.t0
        self._phase_order, self._order_generator = self._make_phase_order(0)
        # Per-sweep stochastic weights. A separate generator (distinct stream
        # from `_order_generator`) so drawing weights never shifts the phase
        # permutation; derived from `seed + sweep` so a resume reproduces them
        # without persisting anything. Sweep 0's weights are drawn here so the
        # first sweep descends a (possibly perturbed) landscape.
        self._weights_generator = torch.Generator(device=self.device)
        self._set_sweep_weights(0)

        self._bilateral_cuda = None
        self._bilateral_backend = None
        if (
            fused_bilateral
            and self.device.type in ("cuda", "mps")
            and energy.hvs_model in ("bilateral", "alpha-stable")
            and not self.grouped
            and energy.window <= 31
            and len(energy.kernels) <= 8
            and self.indices.is_contiguous()
            and 3 * (energy.height + 2 * energy.radius) * (energy.width + 2 * energy.radius) < 2**31
            and len(energy.kernels) * energy.height * energy.width < 2**31
        ):
            if self.device.type == "cuda":
                from .anneal_cuda import load_extension

                self._bilateral_cuda = load_extension()
                self._bilateral_backend = self._bilateral_cuda
            else:
                from .anneal_mps import load_extension

                self._bilateral_backend = load_extension()
            if self._bilateral_backend is not None:
                self._cuda_kernels = torch.stack(energy.kernels)
                self._cuda_quadratic = torch.stack(energy.window_energy)
                self._cuda_palette = energy.palette_opponent.contiguous()
                self._fused_target = (
                    energy.padded_target if energy.bilateral else self.padded_residual[0]
                )

    @property
    def blurred_render(self) -> list[torch.Tensor]:
        """Current per-scale blurred render, reconstructed outside the hot loop."""
        return [
            residual + target
            for residual, target in zip(
                self.reconstruction_residual, self.energy.blurred_target
            )
        ]

    # -- phase ordering ----------------------------------------------------
    def _make_phase_order(self, sweep: int) -> tuple[list[tuple[int, int]], torch.Generator]:
        """A deterministically shuffled phase order for one sweep.

        Deriving the order from `seed + sweep` means a resume can reproduce the
        sweep's order without trusting a saved copy, while still shuffling so
        no spatial bias accumulates across sweeps.
        """
        order_generator = torch.Generator(device=self.device)
        order_generator.manual_seed(self.seed * 100003 + sweep)
        ordering = torch.randperm(
            self.phase_count, generator=order_generator, device=self.device
        )
        # `single` uses the `window`-spaced lattice; a grouped move set uses the
        # wider one its layout needs, which is why the offsets are not just
        # `energy.phases()`.
        phases = (
            self._phase_offsets if self.grouped else self.energy.phases()
        )
        # One batched host copy instead of 225 scalar `int()` reads; the
        # permutation is identical, but the queue is not drained per element.
        return [phases[index] for index in ordering.cpu().tolist()], order_generator

    def _set_sweep_weights(self, sweep: int) -> None:
        """Draw this sweep's active weights, or restore the true ones.

        With stochastic weights off this is a no-op that leaves the energy
        pointing at the true objective. With them on, the weights are derived
        from `seed + sweep` (a distinct stream from the phase order), so a
        resume reproduces them without persisting anything. Only the
        reconstruction-scale weights are randomized; the channel weights stay
        fixed, because letting chroma dominate some sweeps risks colour speckle
        (a failure mode the repo has already fought).
        """
        if not self.stochastic_weights:
            self.energy.set_active_weights(
                self.energy.true_scale_weights, self.energy.true_channel_weights
            )
            return
        self._weights_generator.manual_seed(self.seed * 100003 + sweep + 1)
        scale, _ = stochastic_weights(
            self.energy.true_scale_weights,
            self.energy.true_channel_weights.tolist()[0],
            self.weight_jitter,
            self._weights_generator,
        )
        self.energy.set_active_weights(scale, self.energy.true_channel_weights)

    # -- temperature -------------------------------------------------------
    def temperature(self) -> float:
        global_phase = self.stats.sweep * self.phase_count + self.stats.phase_index
        return scheduled_temperature(
            self.t0, self.min_temperature_ratio, global_phase, self.cooling_phases
        )

    # -- one phase ---------------------------------------------------------
    @torch.no_grad()
    def run_phase(self) -> dict:
        """Propose, score and apply one lattice phase; returns per-phase stats.

        This is the only place the sweep advances, so a caller (the interactive
        loop) can drive phases one at a time and still roll over into the next
        sweep without running off the end of the phase order.

        Nothing here reads a scalar back to the host: the energy comparison and
        the acceptance counters stay on the device, and the counters are copied
        to Python only for reporting. That keeps the CPU from stalling on a
        synchronous copy every microstep, which is what limits throughput.
        """
        if self.stats.phase_index >= self.phase_count:
            self._finish_sweep()
        if self.grouped:
            return self._run_grouped_phase()
        a, b = self._phase_order[self.stats.phase_index]
        rows, cols = self.energy.phase_coords(a, b)
        count = rows.numel() * cols.numel()
        temperature = self.temperature()
        self.stats.temperature = temperature

        if count == 0:
            self._advance_phase()
            return {"accepted": 0, "proposed": 0, "temperature": temperature}

        if self._bilateral_cuda is not None and self._cuda_graphs_enabled:
            if self._cuda_graph_runner is None:
                from .anneal_graph import BilateralPhaseGraphs

                self._cuda_graph_runner = BilateralPhaseGraphs(self)
            if self._cuda_graph_runner.run_phase(a, b):
                self.stats.proposals += count
                self.stats.current_energy = 0.0
                self._advance_phase()
                return {"accepted": 0, "proposed": count, "temperature": temperature}

        shape = (rows.numel(), cols.numel())
        pixel_rows = rows[:, None].expand(shape).reshape(-1)
        pixel_cols = cols[None, :].expand(shape).reshape(-1)
        current = self.indices[pixel_rows, pixel_cols]
        # The phase's current ink grid, gathered once and reused by both the
        # proposal sampling and the apply step (which would otherwise re-gather
        # the same full image rows).
        current_2d = current.reshape(shape)
        variate = (
            blue_noise_variate(
                self.blue_noise, pixel_rows, pixel_cols, self.generator
            )
            if self.blue_noise is not None
            else None
        )
        if self.distribution is not None:
            flat = pixel_rows * self.energy.width + pixel_cols
            proposed = sample_proposals(
                self.distribution, flat, current, self.generator, variate=variate
            )
        else:
            proposed = uniform_proposals(current, self.generator, variate=variate)

        # One phase at a time is scored against this single frozen
        # reconstruction, which is what makes the per-pixel deltas additive.
        if self._bilateral_backend is not None:
            uniform = (
                torch.empty(0, device=self.device)
                if self.greedy
                else torch.rand(count, generator=self.generator, device=self.device)
            )
            delta, accepted = self._bilateral_backend.bilateral_phase(
                self.padded_residual,
                self.indices,
                self._fused_target,
                self._cuda_palette,
                self._cuda_kernels,
                self._cuda_quadratic,
                self.energy.channel_weights.contiguous(),
                proposed,
                uniform,
                list(self.energy.scale_weights),
                a,
                b,
                self.energy.range_sigma,
                temperature,
                self.greedy,
                use_range=self.energy.bilateral,
            )
        else:
            delta = self.energy.tiled_delta(
                self.indices,
                a,
                b,
                proposed.reshape(shape),
                self.padded_residual,
                residual=True,
                padded=True,
                current=current_2d,
            )
            if self.greedy:
                accepted = delta <= 0.0
            else:
                uniform = torch.rand(count, generator=self.generator, device=self.device)
                accepted = metropolis_accept(delta, temperature, uniform)

        # Device-side counters: `run_phase` never forces a sync, so the caller
        # only pays for the copy when it actually wants to report.
        self._downhill.add_(((delta <= 0.0) & accepted).sum())
        self._uphill.add_(((delta > 0.0) & accepted).sum())
        self.stats.proposals += count

        if self._bilateral_backend is None:
            self.energy.apply_phase(
                self.padded_residual,
                self.indices,
                rows,
                cols,
                proposed,
                accepted,
                (a, b),
                padded=True,
                current_2d=current_2d,
            )
        # Pixels in a phase have disjoint reconstruction supports, so their
        # accepted deltas add exactly. Recomputing the full-frame objective
        # here would repeat work already done while scoring every proposal.
        # The fixed-shape masked reduction avoids the data-dependent `nonzero`
        # that boolean indexing (`delta[accepted]`) would force.
        energy_tensor = self._current_energy + torch.where(
            accepted, delta, 0.0
        ).sum()
        # Sync-free best-state update: `where` selects the new best energy and
        # `torch.where` picks which pixels to copy, so both stay on the device
        # and no scalar is read back mid-loop. Only the improved pixels change,
        # which is equivalent to the clone-on-improvement it replaces.
        #
        # With stochastic weights on, `energy_tensor` is an *active*-weight
        # value while `_best_energy` is a *true*-weight value, so comparing them
        # is meaningless. Skip the best-state update entirely and only maintain
        # `_current_energy`; the per-sweep `_finish_sweep` recomputes the true
        # objective and updates the best state there.
        if not self.stochastic_weights:
            improved = energy_tensor < self._best_energy
            self._best_energy = torch.where(
                improved, energy_tensor, self._best_energy
            )
            if not self.greedy:
                # Greedy descent is monotone, so `indices` is already the best
                # state; only Metropolis (which can accept uphill moves) needs
                # the full-frame best-state copy every phase.
                self._best_indices.copy_(
                    torch.where(improved, self.indices, self._best_indices)
                )
        self._current_energy = energy_tensor
        self.stats.current_energy = 0.0  # refreshed by `sync_stats`

        self._advance_phase()
        return {
            "accepted": 0,
            "proposed": count,
            "temperature": temperature,
        }

    def _advance_phase(self) -> None:
        """Advance the phase cursor, closing the sweep if it has wrapped."""
        self.stats.phase_index += 1
        if self.stats.phase_index >= self.phase_count:
            self._finish_sweep()

    # -- one grouped phase -------------------------------------------------
    def _group_grid(
        self, a: int, b: int, members: tuple[tuple[int, int], ...]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Group origins for one phase, cached per `(phase, layout)`.

        An oriented move set changes its layout every phase, so the cache is
        keyed by the layout as well as the offsets.
        """
        key = (a, b, members)
        grid = self._grid_cache.get(key)
        if grid is None:
            grid = self.energy.grouped_phase_coords(self.pitch, a, b, members)
            self._grid_cache[key] = grid
        return grid

    def _draw_layout(self) -> None:
        """Adopt this phase's group orientation, for an oriented move set."""
        if not self.oriented:
            return
        index = int(
            torch.randint(
                len(self._layout_candidates), (1,),
                generator=self.generator, device=self.device,
            )
        )
        drawn = self._layout_candidates[index]
        if drawn is not self.members:
            self.members = drawn

    @torch.no_grad()
    def _run_grouped_phase(self) -> dict:
        """Propose, score and apply one phase of grouped moves.

        Structurally the same as the single-pixel path, with two differences.
        The group's members are scored *together*, by one exact joint delta per
        group, so the interaction between adjacent pixels is included rather
        than approximated. And acceptance is per group, not per pixel: a group
        is taken whole when the joint delta is downhill, which is what lets a
        move that no single pixel could make be taken at all.

        Greedy over grouped moves is still monotone, because a group is only
        applied when its own exact joint delta is non-positive and groups are
        disjoint.
        """
        self._draw_layout()
        members = self.members
        a, b = self._phase_order[self.stats.phase_index]
        rows, cols = self._group_grid(a, b, members)
        groups = rows.numel() * cols.numel()
        temperature = self.temperature()
        self.stats.temperature = temperature
        if groups == 0:
            self._advance_phase()
            return {"accepted": 0, "proposed": 0, "temperature": temperature}

        member_rows, member_cols = self._member_coords(rows, cols, members)
        current = self.indices[member_rows, member_cols]  # (k, R, C)
        variate = (
            blue_noise_variate(
                self.blue_noise,
                member_rows.reshape(-1),
                member_cols.reshape(-1),
                self.generator,
            )
            if self.blue_noise is not None
            else None
        )
        proposed = propose_group(
            current,
            self.move_set,
            self.generator,
            distribution=self.distribution,
            pixel_flat=member_rows.reshape(-1) * self.energy.width
            + member_cols.reshape(-1),
            energy=self.energy,
            variate=variate,
        )

        # One exact joint delta per group. Groups are `pitch` apart with the
        # pitch chosen so a group's footprint stays inside its own tile, so the
        # per-group deltas add exactly and one pass scores the whole phase.
        delta = joint_group_delta(
            self.energy,
            self.indices,
            rows,
            cols,
            self.pitch,
            proposed,
            self.padded_residual,
            members,
        )
        if self.greedy:
            accepted = delta <= 0.0
        else:
            uniform = torch.rand(groups, generator=self.generator, device=self.device)
            accepted = metropolis_accept(delta, temperature, uniform)

        # A group is accepted or rejected whole, so the per-pixel counters take
        # the group decision across its members. A group only counts as downhill
        # when it actually changed an ink: a `transpose` of two equal inks is a
        # no-op that scores a zero delta and must not inflate the count.
        changed = (
            proposed.reshape(len(members), groups)
            != current.reshape(len(members), groups)
        )
        self._downhill = self._downhill + (
            (delta <= 0.0) & accepted & changed.any(0)
        ).sum()
        self._uphill = self._uphill + ((delta > 0.0) & accepted).sum()
        self.stats.proposals += groups * len(members)

        apply_group(
            self.energy,
            self.padded_residual,
            self.indices,
            rows,
            cols,
            self.pitch,
            proposed,
            accepted,
            members,
        )
        energy_tensor = self._current_energy + torch.where(
            accepted, delta, 0.0
        ).sum()
        # See the single-pixel path: with stochastic weights on, the active
        # `energy_tensor` is not comparable to the true `_best_energy`, so the
        # best-state update is deferred to `_finish_sweep`.
        if not self.stochastic_weights:
            improved = energy_tensor < self._best_energy
            self._best_energy = torch.where(
                improved, energy_tensor, self._best_energy
            )
            if not self.greedy:
                self._best_indices.copy_(
                    torch.where(improved, self.indices, self._best_indices)
                )
        self._current_energy = energy_tensor
        self.stats.current_energy = 0.0  # refreshed by `sync_stats`

        self._advance_phase()
        return {
            "accepted": int(accepted.sum()),
            "proposed": groups,
            "temperature": temperature,
        }

    def _member_coords(
        self,
        rows: torch.Tensor,
        cols: torch.Tensor,
        members: tuple[tuple[int, int], ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(k, R, C)` absolute coordinate grids, one plane per group member."""
        shape = (rows.numel(), cols.numel())
        member_rows = torch.stack([rows + row for row, _ in members], dim=0)
        member_cols = torch.stack([cols + col for _, col in members], dim=0)
        return (
            member_rows[:, :, None].expand(len(members), *shape),
            member_cols[:, None, :].expand(len(members), *shape),
        )
    def sync_stats(self) -> None:
        """Copy device-side counters into the Python-visible `stats`.

        Called at report time (preview cadence and save), so the optimization
        loop itself never blocks on a host read. The four counters are stacked
        into one tensor so this costs a single device sync rather than four.
        """
        downhill, uphill, current, best = torch.stack(
            (
                self._downhill.to(self.energy.dtype),
                self._uphill.to(self.energy.dtype),
                self._current_energy,
                self._best_energy,
            )
        ).cpu().tolist()
        self.stats.accepted_downhill = int(downhill)
        self.stats.accepted_uphill = int(uphill)
        self.stats.current_energy = float(current)
        self.stats.best_energy = float(best)

    def best_indices_numpy(self) -> "np.ndarray":
        """The best-so-far index map as a `(H, W)` uint8 array."""
        return self._best_indices.detach().cpu().numpy().astype(np.uint8)

    def _finish_sweep(self) -> None:
        """Close the current sweep and shuffle the next one's phase order.

        Recomputing the objective once per sweep bounds floating-point drift in
        the phase-wise delta accumulation. The one host read is deliberate:
        the history log wants a Python float, and a single sync per
        ~`phase_count` microsteps is far below the cost of syncing every phase.

        With stochastic weights on, the maintained `_current_energy` is an
        *active*-weight value, so it is recomputed here with the **true**
        weights before any comparison: `_best_energy`, `stats.history`, and the
        greedy best-state copy must all be true-vs-true. The next sweep's
        weights are then drawn, so the landscape shifts once per sweep.
        """
        self._current_energy.copy_(self.energy.energy_tensor(
            self.reconstruction_residual, residual=True, weights="true"
        ))
        improved = self._current_energy < self._best_energy
        self._best_energy.copy_(torch.where(
            improved, self._current_energy, self._best_energy
        ))
        # Greedy descent is monotone *within* a sweep, so `indices` is the best
        # state seen so far only when the landscape is fixed. Once the weights
        # shift per sweep, a later sweep can start from a worse state than an
        # earlier one reached, so greedy must copy the best state too.
        if not self.greedy or self.stochastic_weights:
            self._best_indices.copy_(
                torch.where(improved, self.indices, self._best_indices)
            )
        self.stats.current_energy = float(self._current_energy)
        self.stats.history.append(self.stats.current_energy)
        self.stats.sweep += 1
        self.stats.phase_index = 0
        self._phase_order, self._order_generator = self._make_phase_order(self.stats.sweep)
        self._set_sweep_weights(self.stats.sweep)

    @torch.no_grad()
    def run_phases(self, budget: int | None = None) -> int:
        """Run `budget` phases (all of them when None). Returns the count run.

        This is the batch the optimizer loop calls: it never synchronizes, so
        the GPU queue stays full and the host is free to poll events between
        batches.
        """
        run = 0
        while not self.finished() and (budget is None or run < budget):
            self.run_phase()
            run += 1
        return run

    @torch.no_grad()
    def run_sweep(self) -> dict:
        """Run phases until the sweep counter advances."""
        before = (int(self._downhill), int(self._uphill))
        target = self.stats.sweep + 1
        while self.stats.sweep < target:
            self.run_phase()
        self.sync_stats()
        return {
            "accepted": (int(self._downhill) - before[0])
            + (int(self._uphill) - before[1]),
            "proposals": self.phase_count,
        }

    def finished(self) -> bool:
        """Finite runs stop at `--sweeps`; zero runs until interrupted."""
        return self.sweeps > 0 and self.stats.sweep >= self.sweeps

    # -- resume ------------------------------------------------------------
    def restore(self, state: dict) -> None:
        """Adopt a validated resume state: indices, counters, order and RNG."""
        if self._cuda_graph_runner is not None:
            torch.cuda.synchronize(self.device)
            self._cuda_graph_runner = None
        self.indices = torch.from_numpy(state["indices"].astype(np.int32)).to(
            self.device
        )
        self.best_indices = torch.from_numpy(
            state.get("best_indices", state["indices"]).astype(np.int32)
        ).to(self.device)
        self._best_indices = self.best_indices
        self.reconstruction_residual = self.energy.initial_residual(self.indices)
        self.padded_residual = self.energy.pad_residual(self.reconstruction_residual)
        self.reconstruction_residual = self.energy.unpad_residual(self.padded_residual)
        self.stats.sweep = int(state.get("sweep", 0))
        self.stats.phase_index = int(state.get("phase_index", 0))
        self.stats.proposals = int(state.get("proposals", 0))
        self.stats.current_energy = float(
            state.get(
                "current_energy",
                self.energy.energy_tensor(
                    self.reconstruction_residual, residual=True
                ),
            )
        )
        self.stats.best_energy = float(state.get("best_energy", self.stats.current_energy))
        self._current_energy = torch.tensor(
            self.stats.current_energy, device=self.device, dtype=self.energy.dtype
        )
        self._best_energy = torch.tensor(
            self.stats.best_energy, device=self.device, dtype=self.energy.dtype
        )
        self.stats.temperature = float(state.get("temperature", self.t0))
        self.t0 = float(state.get("t0", self.t0))
        self.min_temperature_ratio = float(
            state.get("min_temperature_ratio", self.min_temperature_ratio)
        )
        self.cooling_sweeps = int(state.get("cooling_sweeps", self.cooling_sweeps))
        self.cooling_phases = max(1, self.cooling_sweeps * self.phase_count)
        generator_state = state.get("generator_state")
        if generator_state is not None:
            # `Generator.set_state` takes the byte tensor on the host even for a
            # CUDA generator; moving it to the device raises.
            self.generator.set_state(generator_state.cpu())
        self._phase_order, self._order_generator = self._make_phase_order(self.stats.sweep)
        # Redraw the active weights for the resumed sweep. The weights are
        # derived from `seed + sweep`, so this reproduces the exact landscape
        # the interrupted run was descending without persisting anything.
        self._set_sweep_weights(self.stats.sweep)

    def state(self, **extra) -> dict:
        """Build a resume dictionary from the current session."""
        self.sync_stats()
        return build_state(
            indices=self.indices.detach().cpu().numpy().astype(np.uint8),
            best_indices=self._best_indices.detach().cpu().numpy().astype(np.uint8),
            current_energy=self.stats.current_energy,
            best_energy=self.stats.best_energy,
            sweep=self.stats.sweep,
            phase_index=self.stats.phase_index,
            proposals=self.stats.proposals,
            temperature=self.stats.temperature,
            t0=self.t0,
            min_ratio=self.min_temperature_ratio,
            cooling_sweeps=self.cooling_sweeps,
            total_sweeps=self.sweeps,
            phase_order=np.array(
                [a * self.pitch + b for a, b in self._phase_order]
                if self.grouped
                else [a * self.energy.window + b for a, b in self._phase_order],
                dtype=np.int32,
            ),
            seed=self.seed,
            generator_state=self.generator.get_state(),
            **extra,
        )


# ---------------------------------------------------------------------------
# Source preparation
# ---------------------------------------------------------------------------
def srgb_to_linear_torch(rgb: torch.Tensor) -> torch.Tensor:
    """Torch sRGB -> linear-light, matching `palette.srgb_to_linear`."""
    clipped = rgb.clamp(0.0, 1.0)
    return torch.where(
        clipped <= 0.04045, clipped / 12.92, ((clipped + 0.055) / 1.055) ** 2.4
    )


def linear_to_srgb_torch(linear: torch.Tensor) -> torch.Tensor:
    """Torch linear-light -> sRGB, matching `palette.linear_to_srgb`."""
    clamped = linear.clamp(0.0, 1.0)
    safe = clamped.clamp_min(torch.finfo(clamped.dtype).tiny)
    return torch.where(
        clamped <= 0.0031308, 12.92 * clamped, 1.055 * safe ** (1.0 / 2.4) - 0.055
    )


def prepare_target(
    source_path: str | Path, device: torch.device, *, skip_gamut_map: bool = False
) -> tuple[torch.Tensor, np.ndarray]:
    """Decode and fit a source image, optionally skipping panel gamut mapping.

    Returns:
        `(target_linear, source_preview)` where the target is a `(3, H, W)`
        float tensor on `device` and the preview is the matching source as
        an `(H, W, 3)` uint8 array for the left-hand side of the wipe.
    """
    from PIL import Image, ImageOps

    with Image.open(source_path) as handle:
        image = fit_to_frame(ImageOps.exif_transpose(handle).convert("RGB"))
        array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)
    target_srgb = tensor if skip_gamut_map else gamut_map_to_panel(tensor)
    target_srgb = target_srgb[0].clamp(0.0, 1.0)
    target_linear = srgb_to_linear_torch(target_srgb)
    preview = (
        (target_srgb.permute(1, 2, 0).detach().cpu().numpy() * 255.0 + 0.5)
        .astype(np.uint8)
    )
    return target_linear, preview


def initial_indices(target_linear: torch.Tensor) -> torch.Tensor:
    """Coverage blue-noise initialization, as a `(H, W)` CUDA index map.

    The mask is loaded from its disk cache and moved to the device once; the
    per-pixel simplex solve then runs as batched Torch operations.
    """
    height, width = target_linear.shape[-2:]
    threshold = torch.from_numpy(
        np.ascontiguousarray(_blue_noise_threshold(height, width))
    ).to(target_linear.device)
    linear_hwc = target_linear.permute(1, 2, 0).contiguous()
    return coverage_dither_indices_torch(linear_hwc, threshold).to(torch.int32)


def palette_rgb_np() -> np.ndarray:
    """Palette as `(N, 3)` uint8, for previews."""
    return np.array(PALETTE_RGB_255, dtype=np.uint8)


def dither_preview(indices: np.ndarray) -> np.ndarray:
    """Map an index map to a palette-exact `(H, W, 3)` uint8 preview."""
    return np.take(palette_rgb_np(), np.asarray(indices, dtype=np.uint8), axis=0)


def reconstruction_preview(annealer: Annealer, scale: int = -1) -> np.ndarray:
    """The low-passed reconstruction as an `(H, W, 3)` uint8 preview.

    `scale` selects which reconstruction kernel to show; the default `-1` is the
    coarsest, which is the closest to what the eye averages. Only that one scale
    is transformed, so the preview costs one small einsum rather than one per
    kernel.
    """
    selected = scale if scale >= 0 else len(annealer.energy.kernels) + scale
    with torch.no_grad():
        previews = annealer.energy.reconstruction_srgb(
            annealer.reconstruction_residual,
            scale=selected,
            residual=True,
        )
    chosen = previews[0].permute(1, 2, 0).clamp_(0.0, 1.0)
    # One fused scale-and-round on the device, then a single bytes copy: this
    # is the hot path the profile showed inside numpy's `_wrapfunc`.
    return (chosen * 255.0 + 0.5).to(torch.uint8).cpu().numpy()


@dataclass
class Snapshot:
    """An immutable, CPU-side view of the optimizer for the UI thread.

    The optimizer owns every CUDA tensor; this is the hand-off point. Nothing
    here aliases device memory, so the UI can render while the optimizer keeps
    mutating its state.
    """

    indices: np.ndarray
    preview: np.ndarray
    reconstruction: np.ndarray
    sweep: int
    phase_index: int
    proposals: int
    temperature: float
    current_energy: float
    best_energy: float
    accepted_downhill: int
    accepted_uphill: int
    finished: bool


def make_snapshot(annealer: "Annealer", finished: bool = False) -> Snapshot:
    """Sample the optimizer state into CPU arrays. Runs on the worker thread."""
    annealer.sync_stats()
    stats = annealer.stats
    indices = annealer.indices.detach().cpu().numpy().astype(np.uint8)
    return Snapshot(
        indices=indices,
        preview=dither_preview(indices),
        reconstruction=reconstruction_preview(annealer),
        sweep=stats.sweep,
        phase_index=stats.phase_index,
        proposals=stats.proposals,
        temperature=stats.temperature,
        current_energy=stats.current_energy,
        best_energy=stats.best_energy,
        accepted_downhill=stats.accepted_downhill,
        accepted_uphill=stats.accepted_uphill,
        finished=finished,
    )


class SnapshotBroker:
    """A one-slot mailbox between the optimizer thread and the UI thread.

    `put` never blocks: the optimizer must never wait on the UI, which would
    steal its time. A frame the UI has not taken is simply overwritten by the
    next one, so the UI never displays stale work and the producer never queues
    a backlog. Waiting happens only on the consumer side, where `take` parks on
    a condition variable and releases the GIL -- a UI loop that polls
    `Event.is_set` in a tight loop would otherwise hold the GIL almost
    continuously and starve the optimizer.
    """

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._latest: Snapshot | None = None
        self._closed = False

    def put(self, snapshot: Snapshot) -> None:
        """Publish a frame, replacing any the UI has not taken yet."""
        with self._condition:
            if self._closed:
                return
            self._latest = snapshot
            self._condition.notify_all()

    def take(self, timeout: float | None = None) -> Snapshot | None:
        """Wait up to `timeout` for a frame, returning the newest one."""
        with self._condition:
            if self._latest is None and not self._closed:
                self._condition.wait(timeout)
            snapshot, self._latest = self._latest, None
            return snapshot

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


def _synchronize(device: torch.device) -> None:
    """Block until the accelerator's queued work completes, if it has a sync."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def save_artifacts(
    annealer: Annealer,
    out_path: Path,
    state_path: Path,
    source_meta: dict | None = None,
) -> None:
    """Atomically write the palette-exact PNG and the resume state.

    The device copy is forced first so a deferred accelerator error surfaces
    here, while the blue-noise start is still available as a fallback. That
    fallback keeps the PNG openable and palette-exact even if the device is
    dead, which matters because this runs on the way out of every run.
    """
    try:
        _synchronize(annealer.device)
        indices = annealer.indices.detach().cpu().numpy().astype(np.uint8)
        write_palette_png(indices, out_path)
        save_state(state_path, annealer.state(**(source_meta or {})))
        print(f"Output: {out_path}")
    except Exception as error:  # a dead CUDA context must not lose the run
        print(f"final device copy failed ({error}); saving blue-noise start")
        fallback_indices = annealer.start_indices.detach().cpu().numpy().astype(np.uint8)
        write_palette_png(fallback_indices, out_path)
        fallback = annealer.state(**(source_meta or {}))
        fallback["emergency_snapshot"] = True
        fallback["indices"] = fallback_indices.copy()
        save_state(state_path, fallback)


def run_batch(
    annealer: Annealer,
    out_path: Path,
    state_path: Path,
    *,
    autosave_seconds: float = DEFAULT_AUTOSAVE_SECONDS,
    source_meta: dict | None = None,
) -> None:
    """Run the annealing to completion without opening a window.

    This is the headless path: no pygame, no snapshots, no preview. Phases run
    back to back so the GPU queue never drains, which makes it faster than the
    interactive loop and the right mode for scripted or batch use. Progress is
    reported on the same phase bar; the atomic autosave and the final write are
    shared with the interactive path, so both produce identical artifacts.
    """
    total_phases = annealer.sweeps * annealer.phase_count if annealer.sweeps > 0 else None
    progress = tqdm(
        total=total_phases,
        initial=annealer.stats.sweep * annealer.phase_count + annealer.stats.phase_index,
        desc="anneal",
        unit="phase",
        disable=None,  # hidden when stderr is not a terminal
    )
    last_autosave = time.perf_counter()
    last_sweep = annealer.stats.sweep
    try:
        while not annealer.finished():
            annealer.run_phase()
            progress.update(1)
            # Reporting costs a device sync, so only refresh once per sweep or
            # at the autosave boundary rather than on every phase.
            now = time.perf_counter()
            autosave_due = autosave_seconds > 0 and now - last_autosave >= autosave_seconds
            if annealer.stats.sweep != last_sweep or autosave_due:
                annealer.sync_stats()
                last_sweep = annealer.stats.sweep
                progress.set_postfix_str(
                    f"sweep {annealer.stats.sweep} "
                    + ("" if annealer.greedy else f"T {annealer.stats.temperature:.2e} ")
                    + f"E {annealer.stats.current_energy:.4f} "
                    f"best {annealer.stats.best_energy:.4f}",
                    refresh=False,
                )
            if autosave_due:
                save_artifacts(annealer, out_path, state_path, source_meta)
                last_autosave = now
    finally:
        progress.close()
        save_artifacts(annealer, out_path, state_path, source_meta)


def run_interactive(
    annealer: Annealer,
    source_preview: np.ndarray,
    out_path: Path,
    state_path: Path,
    *,
    fps: int = DEFAULT_FPS,
    autosave_seconds: float = DEFAULT_AUTOSAVE_SECONDS,
    source_meta: dict | None = None,
) -> None:
    """Drive the optimizer on a worker thread and a pygame four-way window.

    Four panels split at the mouse cursor: the gamut-mapped source (top left)
    against the current palette-exact dither (top right), and the coverage
    blue-noise start (bottom left) against the low-passed reconstruction
    (bottom right).

    Optimization runs on a background thread so the UI's event polling, surface
    scaling and blitting never consume optimization time. All CUDA access stays
    on that one thread: the worker samples a CPU `Snapshot` at the preview
    cadence and the UI thread only ever touches those arrays. That keeps the
    GPU queue fed and avoids the per-frame host synchronizations that made the
    single-threaded loop wait on the device.
    """
    import pygame

    pygame.init()
    image_h, image_w = source_preview.shape[:2]
    pygame.display.set_caption("anneal")
    window_w, window_h = (1280, int(round(1280 * image_h / image_w)))
    screen = pygame.display.set_mode((window_w, window_h), pygame.RESIZABLE)

    split = (image_w // 2, image_h // 2)
    cursor = (window_w / 2.0, window_h / 2.0)
    # The blue-noise start never changes, so it is rendered once.
    blue_noise_preview = dither_preview(
        annealer.start_indices.detach().cpu().numpy().astype(np.uint8)
    )

    broker = SnapshotBroker()
    stop = threading.Event()
    done = threading.Event()
    worker_error: list[BaseException] = []
    present_interval = 1.0 / min(fps, MAX_FPS)

    # One tick per lattice phase. A finite run knows its total; an interrupted
    # run (`--sweeps 0`) shows elapsed phases with no total.
    total_phases = (
        annealer.sweeps * annealer.phase_count if annealer.sweeps > 0 else None
    )
    progress = tqdm(
        total=total_phases,
        initial=(
            annealer.stats.sweep * annealer.phase_count + annealer.stats.phase_index
        ),
        desc="anneal",
        unit="phase",
        disable=None,  # hidden when stderr is not a terminal
    )

    def optimise() -> None:
        """The heavy loop: run phases flat out, sampling CPU snapshots to the UI.

        A frame is published at most once per `present_interval`, so the preview
        cap is enforced by wall clock and the optimizer runs freely in between.
        `put` never blocks -- an unread frame is just overwritten -- so the
        optimizer never waits on the UI. No scalar is read back per phase, so
        the GPU queue stays deep.
        """
        last_publish = 0.0
        last_autosave = time.perf_counter()
        try:
            while not stop.is_set() and not annealer.finished():
                annealer.run_phase()
                now = time.perf_counter()
                if now - last_publish >= present_interval:
                    broker.put(make_snapshot(annealer))
                    last_publish = now
                if autosave_seconds > 0 and now - last_autosave >= autosave_seconds:
                    save_current()
                    last_autosave = now
            broker.put(make_snapshot(annealer, finished=True))
        except BaseException as error:  # surface to the UI thread
            worker_error.append(error)
        finally:
            broker.close()
            done.set()

    def save_current() -> None:
        """Write the artifacts; the shared helper handles the CUDA failure path."""
        save_artifacts(annealer, out_path, state_path, source_meta)

    def draw(snapshot: Snapshot) -> None:
        composite = composite_quadrants(
            source_preview,
            snapshot.preview,
            snapshot.reconstruction,
            blue_noise_preview,
            split,
        )
        surface = pygame.surfarray.make_surface(np.transpose(composite, (1, 0, 2)))
        window = screen.get_size()
        offset_x, offset_y, draw_w, draw_h = fit_rect((image_w, image_h), window)
        screen.fill((0, 0, 0))
        if draw_w and draw_h:
            scaled = pygame.transform.smoothscale(surface, (draw_w, draw_h))
            screen.blit(scaled, (offset_x, offset_y))
        pygame.display.set_caption(
            f"anneal sweep {snapshot.sweep} "
            + ("" if annealer.greedy else f"T {snapshot.temperature:.3e} ")
            + f"E {snapshot.current_energy:.4f} "
            f"best {snapshot.best_energy:.4f} "
            f"down {snapshot.accepted_downhill} up {snapshot.accepted_uphill}"
        )
        pygame.display.flip()
        progress.n = snapshot.sweep * annealer.phase_count + snapshot.phase_index
        progress.set_postfix_str(
            f"sweep {snapshot.sweep} "
            + ("" if annealer.greedy else f"T {snapshot.temperature:.2e} ")
            + f"E {snapshot.current_energy:.4f} "
            f"best {snapshot.best_energy:.4f} "
            f"down {snapshot.accepted_downhill} up {snapshot.accepted_uphill}",
            refresh=False,
        )

    worker = threading.Thread(target=optimise, name="anneal-optimiser", daemon=True)
    worker.start()
    stop_requested = False

    try:
        while not done.is_set():
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    stop_requested = True
                elif event.type == pygame.VIDEORESIZE:
                    screen = pygame.display.set_mode(
                        (event.w, event.h), pygame.RESIZABLE
                    )
                elif event.type == pygame.MOUSEMOTION:
                    cursor = event.pos

            if stop_requested:
                stop.set()

            # Block on the broker rather than spin: `take` releases the GIL
            # while it waits, so the optimizer thread gets the CPU instead of
            # contending for it. The short timeout bounds how long a resize or
            # quit event can wait to be processed.
            snapshot = broker.take(0.05)
            if snapshot is None:
                continue
            image_point = window_to_image(
                cursor, (image_w, image_h), screen.get_size()
            )
            if image_point is not None:
                split = (int(image_point[0]), int(image_point[1]))
            draw(snapshot)
    finally:
        stop.set()
        broker.close()
        worker.join()
        progress.close()
        save_current()
        pygame.quit()
        if worker_error:
            raise worker_error[0]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_int_list(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(",") if part.strip())


def _parse_float_list(text: str) -> tuple[float, ...]:
    return tuple(float(part) for part in text.split(",") if part.strip())


def build_parser() -> argparse.ArgumentParser:
    """Parse command-line options for simulated annealing."""
    parser = argparse.ArgumentParser(
        description="Simulated-annealing six-colour e-ink dither"
    )
    parser.add_argument(
        "input", nargs="?", help="source image or directory (skips existing directory outputs)"
    )
    parser.add_argument(
        "--out",
        default="",
        help="palette-exact PNG, or a directory to write <stem>.annealed.png into "
        "(default: beside the source as <stem>.annealed.png)",
    )
    parser.add_argument("--resume", default="", help="resume a validated state")
    parser.add_argument(
        "--skip-gamut-map",
        action="store_true",
        default=None,
        help="optimize against the fitted source without panel gamut mapping",
    )
    parser.add_argument(
        "--sweeps",
        type=int,
        default=None,
        help="0 runs until interrupted (default: 100 fresh, stored value on resume)",
    )
    parser.add_argument(
        "--cooling-sweeps",
        type=int,
        default=-1,
        help="length of the cooling schedule (default: matches finite sweeps, else 100)",
    )
    parser.add_argument(
        "--temperature", type=float, default=None, help="override calibrated T0"
    )
    parser.add_argument(
        "--min-temperature-ratio", type=float, default=None
    )
    parser.add_argument(
        "--hvs-model", choices=("alpha-stable", "gaussian", "bilateral"), default=None,
        help="HVS reconstruction model (default: alpha-stable)",
    )
    parser.add_argument(
        "--alpha", type=float, default=None, help="alpha-stable index (default: 1.05)"
    )
    parser.add_argument(
        "--dispersion", type=float, default=None,
        help="alpha-stable PSF dispersion (default: 27)",
    )
    parser.add_argument(
        "--display-dpi", type=float, default=None,
        help="display resolution (default: 150 dpi)",
    )
    parser.add_argument(
        "--viewing-distance-cm", type=float, default=None,
        help="viewing distance (default: 50 cm)",
    )
    parser.add_argument(
        "--kernel-sizes",
        type=_parse_int_list,
        default=None,
        help="comma-separated odd Gaussian/bilateral kernels (default: 3,7,15)",
    )
    parser.add_argument(
        "--scale-weights",
        type=_parse_float_list,
        default=None,
        help="comma-separated Gaussian/bilateral scale weights (default: 0.25,0.35,0.40)",
    )
    parser.add_argument("--luma-weight", type=float, default=None)
    parser.add_argument("--chroma-weight", type=float, default=None)
    parser.add_argument(
        "--bilateral",
        action="store_true",
        default=None,
        help="guided-bilateral reconstruction blur, so the low-pass follows the "
        "source's own edges instead of smearing ink across them",
    )
    parser.add_argument(
        "--no-fused-bilateral", "--no-fused-hvs",
        action="store_true",
        help="use PyTorch phases instead of fused CUDA/Metal for bilateral or alpha-stable HVS",
    )
    parser.add_argument(
        "--no-cuda-graphs",
        action="store_true",
        help="keep the fused CUDA kernel but disable phase graph replay",
    )
    parser.add_argument(
        "--range-sigma",
        type=float,
        default=None,
        help="guided-bilateral range sigma on the linear-light target "
        f"(default: {DEFAULT_RANGE_SIGMA})",
    )
    parser.add_argument(
        "--chunk", type=int, default=None, help="active patches per scored chunk"
    )
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="preview cap (<= 5)")
    parser.add_argument(
        "--batch",
        action="store_true",
        help="run headless with no preview window; --sweeps 0 still runs until interrupted",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto (CUDA, then MPS, else CPU), cpu, cuda or mps",
    )
    parser.add_argument(
        "--importance-sample",
        action="store_true",
        default=None,
        help="propose inks from the ideal-coverage distribution instead of uniformly",
    )
    parser.add_argument(
        "--min-ink-probability",
        type=float,
        default=None,
        help="floor probability per ink for importance sampling (default: 0.10)",
    )
    parser.add_argument(
        "--blue-noise-proposals",
        action="store_true",
        default=None,
        help="draw the proposal variate from the blue-noise mask, rolled by a "
        "fresh random offset each phase, instead of white noise",
    )
    parser.add_argument(
        "--metropolis",
        dest="greedy",
        action="store_false",
        default=None,
        help="accept uphill moves stochastically instead of the default greedy descent",
    )
    parser.add_argument(
        "--move-set",
        choices=list(MOVE_SETS),
        default=None,
        help="pixels a proposal may move together (default: single). Greedy "
        "single-pixel descent freezes at a discrete local minimum where no "
        "one-pixel change lowers the objective; a grouped set moves adjacent "
        "pixels as one unit and keeps descending. `quad-transpose` (swap two "
        "of four adjacent pixels) is the best measured, and `pair-swap` is "
        "the literal adjacent-pair swap.",
    )
    parser.add_argument(
        "--stochastic-weights",
        action="store_true",
        default=None,
        help="randomize the reconstruction-scale weights once per sweep, so the "
        "landscape keeps shifting under the optimizer instead of letting it "
        "settle into one basin (Wronski's trick). The true objective is "
        "unchanged; only the landscape the hot loop descends moves.",
    )
    parser.add_argument(
        "--weight-jitter",
        type=float,
        default=None,
        help="half-width of the per-sweep weight perturbation, in [0, 1] "
        f"(default: {DEFAULT_WEIGHT_JITTER}). 0 is a no-op; 1 gives each scale "
        "a factor in [0, 2], renormalized to the original sum.",
    )
    parser.add_argument(
        "--autosave-seconds", type=float, default=DEFAULT_AUTOSAVE_SECONDS
    )
    parser.add_argument("--seed", type=int, default=None)
    return parser


def _output_path(out_arg: str, source: Path) -> Path:
    """Resolve `--out` into the palette-exact PNG's path.

    An empty `--out` writes next to the source as `<stem>.annealed.png`. A
    directory -- whether it already exists or is named with a trailing
    separator -- receives that same filename *inside* it, which is how the
    `baselines` CLI treats an output directory, so one command can dither or
    anneal a whole folder without naming each result.
    """
    if not out_arg:
        return source.with_name(source.stem + ".annealed.png")
    out = Path(out_arg)
    if out.is_dir() or out_arg.endswith(("/", "\\")):
        return out / f"{source.stem}.annealed.png"
    return out


def _resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    """Source, output PNG and state paths, deriving them from a resume state."""
    if args.resume:
        state = load_state(args.resume)
        source = Path(args.input) if args.input else Path(state["source_path"])
        state_path = Path(args.resume)
        if args.out or not state_path.name.endswith(".anneal.pt"):
            out = _output_path(args.out, source)
        else:
            out = state_path.with_name(state_path.name.removesuffix(".anneal.pt"))
        return source, out, state_path
    if not args.input:
        raise SystemExit("input is required unless --resume is given")
    source = Path(args.input)
    out = _output_path(args.out, source)
    # The state sits beside the PNG, so a directory `--out` keeps them together.
    state_path = Path(str(out) + ".anneal.pt")
    return source, out, state_path


def resolve_settings(
    args: argparse.Namespace, resume_state: dict | None
) -> tuple[AnnealSettings, int, float, float]:
    """Merge CLI overrides over a resume state over the built-in defaults.

    On resume the objective must continue unchanged, so any energy setting the
    user did not explicitly pass is taken from the state rather than from the
    defaults. An explicit value is still allowed but must match the state, which
    `validate_state` enforces.

    Returns:
        `(settings, seed, min_temperature_ratio, temperature)`.
    """
    stored = (resume_state or {}).get("settings", {}) if resume_state else {}

    def pick(explicit, key, fallback):
        if explicit is not None:
            return explicit
        if key in stored:
            value = stored[key]
            return tuple(value) if isinstance(value, list) else value
        return fallback

    legacy_model = "gaussian" if resume_state and "hvs_model" not in stored else DEFAULT_HVS_MODEL
    model = pick(args.hvs_model, "hvs_model", legacy_model)
    if args.bilateral:
        if args.hvs_model not in (None, "bilateral"):
            raise ValueError("--bilateral conflicts with --hvs-model")
        model = "bilateral"
    elif "hvs_model" not in stored and stored.get("bilateral") and args.hvs_model is None:
        model = "bilateral"
    if model == "alpha-stable" and (
        args.kernel_sizes is not None or args.scale_weights is not None
    ):
        raise ValueError("alpha-stable uses a fixed 31x31 PSF, not pyramid kernel sizes or weights")
    settings = AnnealSettings(
        hvs_model=model,
        alpha=float(pick(args.alpha, "alpha", DEFAULT_ALPHA)),
        dispersion=float(pick(args.dispersion, "dispersion", DEFAULT_DISPERSION)),
        display_dpi=float(pick(args.display_dpi, "display_dpi", DEFAULT_DISPLAY_DPI)),
        viewing_distance_cm=float(
            pick(args.viewing_distance_cm, "viewing_distance_cm", DEFAULT_VIEWING_DISTANCE_CM)
        ),
        kernel_sizes=pick(args.kernel_sizes, "kernel_sizes", DEFAULT_KERNEL_SIZES),
        scale_weights=pick(args.scale_weights, "scale_weights", DEFAULT_SCALE_WEIGHTS),
        luma_weight=float(pick(args.luma_weight, "luma_weight", DEFAULT_LUMA_WEIGHT)),
        chroma_weight=float(
            pick(args.chroma_weight, "chroma_weight", DEFAULT_CHROMA_WEIGHT)
        ),
        chunk=int(pick(args.chunk, "chunk", 0)),
        greedy=bool(pick(args.greedy, "greedy", True)),
        importance_sample=bool(
            pick(args.importance_sample, "importance_sample", False)
        ),
        min_ink_probability=float(
            pick(
                args.min_ink_probability,
                "min_ink_probability",
                DEFAULT_MIN_INK_PROBABILITY,
            )
        ),
        blue_noise_proposals=bool(
            pick(args.blue_noise_proposals, "blue_noise_proposals", False)
        ),
        skip_gamut_map=bool(pick(args.skip_gamut_map, "skip_gamut_map", False)),
        bilateral=model == "bilateral",
        range_sigma=float(pick(args.range_sigma, "range_sigma", DEFAULT_RANGE_SIGMA)),
        move_set=str(pick(args.move_set, "move_set", SINGLE)),
        stochastic_weights=bool(
            pick(args.stochastic_weights, "stochastic_weights", False)
        ),
        weight_jitter=float(
            pick(args.weight_jitter, "weight_jitter", DEFAULT_WEIGHT_JITTER)
        ),
    )
    seed = int(
        args.seed
        if args.seed is not None
        else (resume_state or {}).get("seed", 0)
    )
    min_ratio = float(
        args.min_temperature_ratio
        if args.min_temperature_ratio is not None
        else (resume_state or {}).get(
            "min_temperature_ratio", DEFAULT_MIN_TEMPERATURE_RATIO
        )
    )
    temperature = (
        args.temperature
        if args.temperature is not None
        else (resume_state or {}).get("t0")
    )
    return settings, seed, min_ratio, temperature


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point: validate the device, build the optimizer, run window or batch."""
    args = build_parser().parse_args(argv)
    if args.fps > MAX_FPS or args.fps < 1:
        raise SystemExit(f"--fps must be between 1 and {MAX_FPS}")

    if args.device == "auto":
        if torch.cuda.is_available():
            args.device = "cuda"
        elif torch.backends.mps.is_available():
            args.device = "mps"
        else:
            args.device = "cpu"
    elif args.device not in ("cpu", "cuda", "mps"):
        raise SystemExit(f"unknown --device {args.device!r}; use auto, cpu, cuda or mps")

    if args.device == "mps":
        if not torch.backends.mps.is_available():
            raise SystemExit("MPS is not available on this machine")
        device = torch.device("mps")
    elif args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is not available on this machine")
        device = torch.device(args.device)
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise SystemExit(f"CUDA device {device.index} is unavailable")
    else:
        device = torch.device("cpu")
        print("Warning: running on CPU")

    if args.input and Path(args.input).is_dir():
        if args.resume:
            raise SystemExit("--resume requires a single source image, not a directory")
        source_dir = Path(args.input)
        output_dir = Path(args.out) if args.out else source_dir
        if output_dir.exists() and not output_dir.is_dir():
            raise SystemExit("--out must be a directory when input is a directory")
        output_dir.mkdir(parents=True, exist_ok=True)
        sources = sorted(
            source
            for source in source_dir.iterdir()
            if source.is_file()
            and source.suffix.lower()
            in {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".heic", ".heif"}
            and not source.name.lower().endswith(".annealed.png")
        )
        for source in sources:
            out = _output_path(str(output_dir), source)
            if out.exists():
                print(f"{source}: skipping existing output {out}")
                continue
            image_args = argparse.Namespace(**vars(args))
            image_args.input = str(source)
            image_args.out = str(out)
            _run_image(image_args, device)
        return 0

    return _run_image(args, device)


def _run_image(args: argparse.Namespace, device: torch.device) -> int:
    source_path, out_path, state_path = _resolve_paths(args)
    resume_state = load_state(args.resume) if args.resume else None
    settings, seed, min_ratio, temperature = resolve_settings(args, resume_state)
    settings_dict = settings.as_dict()
    source_hash = sha256_file(source_path)
    try:
        target_linear, source_preview = prepare_target(
            source_path, device, skip_gamut_map=settings.skip_gamut_map
        )
        energy = ReconstructionEnergy(
            target_linear,
            kernel_sizes=settings.kernel_sizes,
            scale_weights=settings.scale_weights,
            luma_weight=settings.luma_weight,
            chroma_weight=settings.chroma_weight,
            chunk=settings.chunk,
            bilateral=settings.bilateral,
            range_sigma=settings.range_sigma,
            hvs_model=settings.hvs_model,
            alpha=settings.alpha,
            dispersion=settings.dispersion,
            display_dpi=settings.display_dpi,
            viewing_distance_cm=settings.viewing_distance_cm,
        )
        print(f"{source_path}: initial_indices")

        # The coverage blue-noise start is deterministic from the target, so it
        # is available on both a fresh run and a resume; the panel shows it
        # either way rather than falling back to the current state.
        start_indices = initial_indices(target_linear)
        if resume_state is not None:
            validate_state(
                resume_state,
                source_hash=source_hash,
                shape=(energy.height, energy.width),
                settings=settings_dict,
            )
            indices = torch.from_numpy(resume_state["indices"].astype(np.int32)).to(device)
        else:
            indices = start_indices

        sweeps = (
            args.sweeps
            if args.sweeps is not None
            else int((resume_state or {}).get("total_sweeps", DEFAULT_SWEEPS))
        )
        cooling = (
            args.cooling_sweeps
            if args.cooling_sweeps >= 0
            else (sweeps if sweeps > 0 else 100)
        )
        annealer = Annealer(
            energy,
            settings,
            indices=indices,
            start_indices=start_indices,
            seed=seed,
            sweeps=sweeps,
            cooling_sweeps=cooling,
            temperature=temperature if temperature and temperature > 0 else None,
            min_temperature_ratio=min_ratio,
            fused_bilateral=not args.no_fused_bilateral,
            cuda_graphs=not args.no_cuda_graphs,
        )
        if resume_state is not None:
            annealer.restore(resume_state)

        source_meta = {
            "source_path": str(source_path.resolve()),
            "source_hash": source_hash,
            "shape": (energy.height, energy.width),
            "settings": settings_dict,
        }
        if args.batch:
            run_batch(
                annealer,
                out_path,
                state_path,
                autosave_seconds=args.autosave_seconds,
                source_meta=source_meta,
            )
        else:
            run_interactive(
                annealer,
                source_preview,
                out_path,
                state_path,
                fps=args.fps,
                autosave_seconds=args.autosave_seconds,
                source_meta=source_meta,
            )
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
