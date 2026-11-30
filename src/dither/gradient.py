"""Image-specific gradient dithering to the six-ink panel palette.

This is a sibling of `anneal.py` that optimizes a palette-exact six-ink dither
for one source image with backpropagation. It starts from the exact coverage
blue-noise result and uses the same multi-scale reconstruction loss as the
annealer, but replaces random discrete proposals with gradient updates to a
per-pixel ink distribution.

The primary state is six residual ink logits per pixel. A fixed-coverage
scalar-threshold optimizer is retained as an ablation so the value of changing
coverage can be measured directly.

The optimizer state lives on the accelerator (CUDA or MPS): the residual logits
(or threshold latent), the loss evaluation, the backpropagation, the Adam
optimizer state, and the best hard state are all device-resident. The CPU only
decodes the source, handles window events, copies previews, reports, and
persists state.

Usage:
    uv run python -m dither.gradient input.jpg \
        --out runs/gradient/input.png --steps 5000 --device cuda
    uv run python -m dither.gradient --resume runs/gradient/input.png.gradient.pt
"""

from __future__ import annotations

import argparse
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from . import anneal
from .anneal import (
    DEFAULT_AUTOSAVE_SECONDS,
    DEFAULT_CHROMA_WEIGHT,
    DEFAULT_FPS,
    DEFAULT_KERNEL_SIZES,
    DEFAULT_LUMA_WEIGHT,
    DEFAULT_SCALE_WEIGHTS,
    GAMUT_MAP_VERSION,
    PALETTE_VERSION,
    _gaussian_2d,
    _opponent_matrix,
    composite_quadrants,
    dither_preview,
    fit_rect,
    linear_to_srgb_torch,
    load_state,
    opponent,
    palette_hash,
    prepare_target,
    save_state,
    sha256_file,
    window_to_image,
    write_palette_png,
)
from .baselines import _blue_noise_threshold, _palette_mix_weights_torch
from .palette import NUM_COLOURS, PALETTE_RGB_255

# Bump when the reconstruction maths or the optimizer state changes: a state
# saved by an older objective or parameterization is not a valid resume.
STATE_VERSION = 1
PARAMETERIZATION_VERSION = "gradient:v1"

DEFAULT_STEPS = 5000
DEFAULT_LEARNING_RATE = 0.03
DEFAULT_TAU = 1.0
DEFAULT_MIN_TAU = 0.5
DEFAULT_PRIOR_FLOOR = 0.01
DEFAULT_INITIAL_MARGIN = 0.25
DEFAULT_COVERAGE_TETHER = 0.0
DEFAULT_GRADIENT_CLIP = None
# When the current hard energy exceeds the best by this factor, the residual
# logits are reset to the best-so-far logits. The straight-through gradient is
# not guaranteed to descend the discrete objective, so without this the current
# state can drift far from any good hard assignment and the best state stalls.
DEFAULT_RESET_THRESHOLD = 1.5
# Langevin noise: Gaussian noise added to the residual logits each step, scaled
# by sqrt(2 * lr * noise_tau) and annealed to zero over `noise_cooling_steps`.
# This is the gradient analog of the annealer's temperature: it lets the
# optimizer escape shallow local minima early and settle into a good basin
# later. Zero disables it. 0.3 was chosen by probing across five images: it
# lifts the mean energy reduction from ~32% (no noise) to ~41%, consistently
# across all images, while staying more conservative than 1.0.
DEFAULT_NOISE_TAU = 0.3
DEFAULT_NOISE_COOLING_STEPS = 0
MAX_FPS = 60
PRESENTATION_INTERVAL = 1.0 / MAX_FPS

PALETTE_NP = np.array(PALETTE_RGB_255, dtype=np.float32) / 255.0
PALETTE_LINEAR = anneal.PALETTE_LINEAR


# ---------------------------------------------------------------------------
# Differentiable reconstruction energy
# ---------------------------------------------------------------------------
class GradientEnergy:
    """The multi-scale reconstruction objective, differentiable end to end.

    This is the mathematical objective from `anneal.ReconstructionEnergy`
    written as a full-frame differentiable function rather than the annealer's
    local-delta methods. For a hard palette assignment `z`, exact palette render
    `P[z]`, gamut-mapped target `T`, gaussian kernels `K_s`, and the fixed
    opponent transform:

        R_s(z) = K_s * P[z]
        E(z) = sum_s w_s sum_x [ wY dY_s(x)^2 + wC (dCr_s(x)^2 + dCb_s(x)^2) ]

    where `Delta` is blurred render minus blurred target. The defaults match
    the annealer exactly so hard energies agree within fp32 tolerance.

    A forward call accepts either a `(H, W, NUM_COLOURS)` assignment tensor or a
    rendered `(3, H, W)` opponent image, blurs it at every scale, and returns
    one scalar.
    """

    def __init__(
        self,
        target_linear: torch.Tensor,
        kernel_sizes: Sequence[int] = DEFAULT_KERNEL_SIZES,
        scale_weights: Sequence[float] = DEFAULT_SCALE_WEIGHTS,
        luma_weight: float = DEFAULT_LUMA_WEIGHT,
        chroma_weight: float = DEFAULT_CHROMA_WEIGHT,
    ) -> None:
        if len(kernel_sizes) != len(scale_weights):
            raise ValueError("kernel_sizes and scale_weights must have equal length")
        if any(size < 3 or size % 2 == 0 for size in kernel_sizes):
            raise ValueError("kernel sizes must be odd integers >= 3")
        self.device = target_linear.device
        self.dtype = torch.float32
        self.target_linear = target_linear.to(self.dtype)
        self.height, self.width = target_linear.shape[-2:]
        self.kernel_sizes = tuple(int(size) for size in kernel_sizes)
        self.scale_weights = tuple(float(weight) for weight in scale_weights)
        self.channel_weights = torch.tensor(
            [luma_weight, chroma_weight, chroma_weight],
            device=self.device,
            dtype=self.dtype,
        ).view(1, 3)
        self.matrix = _opponent_matrix().to(self.device)
        self.inverse_matrix = torch.linalg.inv(self.matrix).to(self.dtype)
        self.palette_linear = torch.from_numpy(PALETTE_LINEAR).to(
            device=self.device, dtype=self.dtype
        )
        self.palette_opponent = self.palette_linear @ self.matrix.T  # (N, 3)

        # Each scale uses its own native Gaussian kernel. The annealer pads
        # every kernel to the largest window because its tiled local updates
        # need one shared shape; full-frame gradient evaluation does not, and
        # native kernels are cheaper (283 taps vs 675 for the 3,7,15 set).
        self.kernels: list[torch.Tensor] = []
        for size in self.kernel_sizes:
            kernel = _gaussian_2d(size, size / 3.0).to(self.device, self.dtype)
            self.kernels.append(kernel)

        target_opponent = opponent(self.target_linear, self.matrix)
        self.blurred_target = [
            self._blur(target_opponent, kernel) for kernel in self.kernels
        ]

    def _blur(self, x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        """Zero-padded Gaussian blur of a `(3, H, W)` tensor."""
        channels = x.shape[0]
        size = kernel.shape[-1]
        weight = kernel.view(1, 1, size, size).expand(channels, 1, size, size)
        return F.conv2d(x.unsqueeze(0), weight, groups=channels, padding=size // 2)[0]

    def render_opponent(self, assignment: torch.Tensor) -> torch.Tensor:
        """The exact palette render of an assignment, in opponent space.

        Accepts either a `(H, W, NUM_COLOURS)` assignment (whose rows sum to
        one) or an already-rendered `(3, H, W)` opponent image, which is passed
        through unchanged.
        """
        if assignment.ndim == 3 and assignment.shape[0] == 3:
            return assignment
        return torch.einsum("hwi,ic->chw", assignment, self.palette_opponent)

    def forward(self, assignment: torch.Tensor) -> torch.Tensor:
        """The full-frame reconstruction energy as a 0-dim device tensor."""
        render = self.render_opponent(assignment)
        total = torch.zeros((), device=self.device, dtype=self.dtype)
        for weight, kernel, target in zip(
            self.scale_weights, self.kernels, self.blurred_target
        ):
            blurred = self._blur(render, kernel)
            difference = blurred - target
            total = total + weight * (
                self.channel_weights.view(3, 1, 1) * difference.square()
            ).sum()
        return total

    def hard_energy(self, indices: torch.Tensor) -> float:
        """The objective of a hard index map, as a Python float."""
        assignment = F.one_hot(indices.long(), NUM_COLOURS).to(self.dtype)
        return float(self.forward(assignment))

    def reconstruction_srgb(
        self, indices: torch.Tensor, scale: int = -1
    ) -> torch.Tensor:
        """The low-passed reconstruction as an sRGB `(3, H, W)` tensor.

        `scale` selects which reconstruction kernel to show; the default `-1`
        is the coarsest, which is the closest to what the eye averages.
        """
        selected = scale if scale >= 0 else len(self.kernels) + scale
        render = self.render_opponent(
            F.one_hot(indices.long(), NUM_COLOURS).to(self.dtype)
        )
        blurred = self._blur(render, self.kernels[selected])
        rgb_linear = torch.einsum("kc,cij->kij", self.inverse_matrix, blurred)
        return linear_to_srgb_torch(rgb_linear)


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------
def coverage_weights(target_linear: torch.Tensor) -> torch.Tensor:
    """The per-pixel simplex ink proportions, as `(H, W, NUM_COLOURS)`."""
    linear_hwc = target_linear.permute(1, 2, 0).contiguous()
    return _palette_mix_weights_torch(linear_hwc)


def build_prior(coverage: torch.Tensor, prior_floor: float) -> torch.Tensor:
    """The fixed prior with a small floor so every ink remains reachable.

        wbar_i(x) = max(w_i(x), eps) / sum_j max(w_j(x), eps)

    Returns the normalized probabilities; the optimizer keeps their log.
    """
    floored = coverage.clamp_min(prior_floor)
    return floored / floored.sum(-1, keepdim=True).clamp_min(1e-9)


def initial_residual(
    log_prior: torch.Tensor, start_indices: torch.Tensor, margin: float
) -> torch.Tensor:
    """Residual logits that make the blue-noise selection the unique argmax.

    The residual starts at zero, then the smallest per-pixel bump is added to
    the blue-noise-selected ink so that

        argmax(log_prior + residual, dim=-1) == start_indices

    by a configurable margin, without replacing the coverage prior with a
    saturated one-hot distribution.
    """
    logits = log_prior
    selected = logits.gather(-1, start_indices.unsqueeze(-1)).squeeze(-1)
    # The largest logit among the *other* inks, per pixel.
    masked = logits.scatter(
        -1, start_indices.unsqueeze(-1), torch.full_like(logits, -torch.inf)
    )
    max_other = masked.max(-1).values
    bump = (max_other + margin - selected).clamp_min(0.0)
    residual = torch.zeros_like(logits)
    return residual.scatter(-1, start_indices.unsqueeze(-1), bump.unsqueeze(-1))


def initial_threshold_latent(
    mask: torch.Tensor, prior_floor: float
) -> torch.Tensor:
    """A trainable scalar latent reproducing the blue-noise mask at step zero.

        a(x) = logit(clamp(m0(x), eps, 1 - eps))

    so `sigmoid(a) == clamp(m0, eps, 1 - eps)`. The blue-noise mask is a
    permutation of uniform ranks strictly inside (0, 1), so for reasonable
    frame sizes the clamp is the identity and step zero reproduces the exact
    inverse-CDF selection.
    """
    clamped = mask.clamp(prior_floor, 1.0 - prior_floor)
    return torch.log(clamped / (1.0 - clamped))


def straight_through(soft: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The straight-through assignment and its hard indices.

    `assignment` equals `hard` numerically in the forward pass while its
    backward path is the softmax derivative:

        q = p + stopgrad(h - p)
    """
    hard_indices = soft.argmax(-1)
    hard = F.one_hot(hard_indices, NUM_COLOURS).to(soft.dtype)
    assignment = soft + (hard - soft).detach()
    return hard_indices, assignment


# ---------------------------------------------------------------------------
# Settings and stats
# ---------------------------------------------------------------------------
@dataclass
class GradientSettings:
    """Every value that changes the objective or the schedule."""

    kernel_sizes: tuple[int, ...] = DEFAULT_KERNEL_SIZES
    scale_weights: tuple[float, ...] = DEFAULT_SCALE_WEIGHTS
    luma_weight: float = DEFAULT_LUMA_WEIGHT
    chroma_weight: float = DEFAULT_CHROMA_WEIGHT
    parameterization: str = "coverage"
    prior_floor: float = DEFAULT_PRIOR_FLOOR
    initial_margin: float = DEFAULT_INITIAL_MARGIN
    tau: float = DEFAULT_TAU
    min_tau: float = DEFAULT_MIN_TAU
    cooling_steps: int = 0
    coverage_tether: float = DEFAULT_COVERAGE_TETHER
    coverage_tether_steps: int = 0
    gradient_clip: float | None = DEFAULT_GRADIENT_CLIP
    reset_threshold: float = DEFAULT_RESET_THRESHOLD
    noise_tau: float = DEFAULT_NOISE_TAU
    noise_cooling_steps: int = DEFAULT_NOISE_COOLING_STEPS

    def as_dict(self) -> dict:
        return {
            "kernel_sizes": list(self.kernel_sizes),
            "scale_weights": list(self.scale_weights),
            "luma_weight": self.luma_weight,
            "chroma_weight": self.chroma_weight,
            "parameterization": self.parameterization,
            "prior_floor": self.prior_floor,
            "initial_margin": self.initial_margin,
            "tau": self.tau,
            "min_tau": self.min_tau,
            "cooling_steps": self.cooling_steps,
            "coverage_tether": self.coverage_tether,
            "coverage_tether_steps": self.coverage_tether_steps,
            "gradient_clip": self.gradient_clip,
            "reset_threshold": self.reset_threshold,
            "noise_tau": self.noise_tau,
            "noise_cooling_steps": self.noise_cooling_steps,
        }


@dataclass
class GradientStats:
    """Running counters reported in the title bar and on exit."""

    step: int = 0
    current_energy: float = 0.0
    best_energy: float = float("inf")
    initial_energy: float = 0.0
    tau: float = 0.0
    learning_rate: float = 0.0
    tether: float = 0.0
    changed: int = 0
    history: list[float] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------
class GradientOptimizer:
    """The gradient optimizer state machine, independent of any window or CLI.

    One step is: clear gradients, compute `tau`, build the straight-through
    hard assignment, evaluate the full reconstruction loss, update the
    device-resident best state if the hard energy improved, backpropagate,
    optionally clip the global gradient norm, apply the Adam update, and
    advance the step and scheduler state.

    Unlike greedy annealing, a straight-through gradient update is not
    guaranteed to improve the discrete objective. The best state is therefore
    the output of record, while the current residual and optimizer state remain
    the resumable optimization state.
    """

    def __init__(
        self,
        energy: GradientEnergy,
        settings: GradientSettings,
        *,
        start_indices: torch.Tensor,
        coverage: torch.Tensor,
        seed: int = 0,
        steps: int = DEFAULT_STEPS,
        learning_rate: float = DEFAULT_LEARNING_RATE,
    ) -> None:
        self.energy = energy
        self.settings = settings
        self.device = energy.device
        self.seed = int(seed)
        self.steps = int(steps)
        self.learning_rate = float(learning_rate)
        self.parameterization = settings.parameterization
        if self.parameterization not in ("coverage", "threshold"):
            raise ValueError(
                f"unknown --parameterization {self.parameterization!r}; "
                "use coverage or threshold"
            )

        self.coverage = coverage.to(self.device, energy.dtype)
        self.prior = build_prior(self.coverage, settings.prior_floor)
        self.log_prior = self.prior.log()
        self.start_indices = start_indices.to(self.device, torch.int64).clone()

        if self.parameterization == "coverage":
            self.residual = torch.nn.Parameter(
                initial_residual(
                    self.log_prior, self.start_indices, settings.initial_margin
                )
            )
            self.parameters = [self.residual]
            self.reference = self.prior
        else:
            mask = torch.from_numpy(
                np.ascontiguousarray(_blue_noise_threshold(energy.height, energy.width))
            ).to(self.device, energy.dtype)
            self.latent = torch.nn.Parameter(
                initial_threshold_latent(mask, settings.prior_floor)
            )
            self.parameters = [self.latent]
            # Cumulative coverage boundaries for the differentiable intervals.
            self.cumsum = self.coverage.cumsum(-1)
            boundaries = torch.zeros(
                (energy.height, energy.width, NUM_COLOURS + 1),
                device=self.device,
                dtype=energy.dtype,
            )
            boundaries[..., 1:NUM_COLOURS] = self.cumsum[..., 0 : NUM_COLOURS - 1]
            boundaries[..., NUM_COLOURS] = 1.0
            self.boundaries = boundaries
            self.reference = self.prior

        self.optimizer = torch.optim.Adam(self.parameters, lr=self.learning_rate)
        self.step_count = 0
        # Device RNG for the Langevin noise, seeded so a resume reproduces the
        # same noise sequence as an uninterrupted run.
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(self.seed)

        # Device-resident best state, updated in place (no clone per step).
        self.best_indices = self.start_indices.clone()
        self._best_indices = self.best_indices
        # The initial hard energy is the blue-noise start's energy; the best
        # state can never be worse than it.
        initial_assignment = F.one_hot(self.start_indices, NUM_COLOURS).to(
            energy.dtype
        )
        self._initial_energy = energy.forward(initial_assignment).detach()
        self._current_energy = self._initial_energy.clone()
        self._best_energy = self._initial_energy.clone()
        self._tether_value = torch.tensor(0.0, device=self.device, dtype=energy.dtype)
        # The residual logits that produced the best hard energy, kept so the
        # current state can be reset to it when it drifts too far (see `step`).
        # Only the coverage parameterization uses the reset mechanism.
        self._best_logits = (
            self._current_logits().detach().clone()
            if self.parameterization == "coverage"
            else None
        )
        # Device-resident reset counter so the hot loop never blocks on a host
        # read; it is synced only at report/save time.
        self._reset_count = torch.tensor(0, device=self.device, dtype=torch.int64)

        self.stats = GradientStats()
        self.stats.learning_rate = self.learning_rate
        self.stats.tau = self.current_tau()

    # -- schedule ----------------------------------------------------------
    def current_tau(self) -> float:
        """The softmax relaxation temperature at the current step.

            tau(n) = tau0 * (tau_min / tau0) ** min(1, n / N)
        """
        if self.settings.cooling_steps <= 0:
            return self.settings.min_tau
        fraction = min(1.0, self.step_count / self.settings.cooling_steps)
        return float(
            self.settings.tau
            * (self.settings.min_tau / self.settings.tau) ** fraction
        )

    def current_lambda(self) -> float:
        """The coverage-tether weight, decaying to zero over its schedule."""
        if self.settings.coverage_tether <= 0.0:
            return 0.0
        if self.settings.coverage_tether_steps <= 0:
            return self.settings.coverage_tether
        fraction = min(1.0, self.step_count / self.settings.coverage_tether_steps)
        return self.settings.coverage_tether * (1.0 - fraction)

    def current_noise_std(self) -> float:
        """The Langevin noise standard deviation at the current step.

        The noise is `sqrt(2 * lr * tau_noise(n))` with `tau_noise` annealed
        geometrically to zero over `noise_cooling_steps`, matching the
        Langevin-dynamics form `theta -= lr * grad + sqrt(2*lr*tau) * N(0, I)`.
        """
        if self.settings.noise_tau <= 0.0:
            return 0.0
        if self.settings.noise_cooling_steps <= 0:
            tau_noise = self.settings.noise_tau
        else:
            fraction = min(1.0, self.step_count / self.settings.noise_cooling_steps)
            tau_noise = self.settings.noise_tau * (1.0 - fraction)
        return float((2.0 * self.learning_rate * tau_noise) ** 0.5)

    # -- forward -----------------------------------------------------------
    def _current_logits(self) -> torch.Tensor:
        """The current total logits (prior + residual) for the coverage mode."""
        return self.log_prior + self.residual

    def _soft_and_hard(self, tau: float) -> tuple[torch.Tensor, torch.Tensor]:
        """The soft probabilities and exact hard indices for the current state."""
        if self.parameterization == "coverage":
            logits = self._current_logits()
            soft = torch.softmax(logits / tau, dim=-1)
            hard_indices = soft.argmax(-1)
        else:
            m = torch.sigmoid(self.latent)
            left = torch.sigmoid(
                (m.unsqueeze(-1) - self.boundaries[..., :-1]) / tau
            )
            right = torch.sigmoid(
                (m.unsqueeze(-1) - self.boundaries[..., 1:]) / tau
            )
            soft = left - right
            hard_indices = (self.cumsum < m.unsqueeze(-1)).sum(-1).clamp_max(
                NUM_COLOURS - 1
            )
        return soft, hard_indices

    def _tether(self, soft: torch.Tensor) -> torch.Tensor:
        """The optional KL coverage tether, as a 0-dim device tensor."""
        return (soft * (soft.log() - self.log_prior)).sum(-1).mean()

    # -- one step ----------------------------------------------------------
    def step(self) -> dict:
        """Run one gradient update; returns per-step stats (device-free)."""
        self.optimizer.zero_grad(set_to_none=True)
        tau = self.current_tau()
        soft, hard_indices = self._soft_and_hard(tau)
        hard = F.one_hot(hard_indices, NUM_COLOURS).to(soft.dtype)
        assignment = soft + (hard - soft).detach()

        loss = self.energy.forward(assignment)
        tether = self._tether(soft) if self.current_lambda() > 0.0 else None
        total = loss if tether is None else loss + self.current_lambda() * tether

        # Best-state comparison stays on the device: no host sync per step.
        detached_loss = loss.detach()
        improved = detached_loss < self._best_energy
        self._best_energy = torch.where(improved, detached_loss, self._best_energy)
        self._best_indices.copy_(
            torch.where(improved, hard_indices, self._best_indices)
        )
        if self.parameterization == "coverage":
            # Keep the logits that produced the best hard energy, updated on
            # the device so the reset mechanism never needs a host read.
            self._best_logits.copy_(
                torch.where(
                    improved, self._current_logits().detach(), self._best_logits
                )
            )
        self._current_energy = detached_loss
        if tether is not None:
            self._tether_value = tether.detach()

        total.backward()
        if self.settings.gradient_clip is not None:
            torch.nn.utils.clip_grad_norm_(
                self.parameters, self.settings.gradient_clip
            )
        self.optimizer.step()
        self.step_count += 1
        self.stats.tau = tau

        # Langevin noise: add annealed Gaussian noise to the residual logits so
        # the optimizer can escape shallow local minima early, then settle into
        # a good basin as the noise decays to zero. Only the coverage
        # parameterization carries a per-pixel logit field to perturb.
        noise_std = self.current_noise_std()
        if self.parameterization == "coverage" and noise_std > 0.0:
            with torch.no_grad():
                self.residual.add_(
                    torch.randn(
                        self.residual.shape,
                        generator=self.generator,
                        device=self.device,
                        dtype=self.energy.dtype,
                    )
                    * noise_std
                )

        # The straight-through gradient is not guaranteed to descend the
        # discrete objective, so the current hard energy can drift far above
        # the best. When it does, reset the residual logits to the best-so-far
        # logits so the optimizer keeps searching near good hard assignments
        # instead of wandering into a bad region. This is what lets the best
        # state keep improving over many steps. The comparison and the copy
        # stay on the device so the hot loop never blocks on a host read.
        if self.parameterization == "coverage" and self.settings.reset_threshold > 0.0:
            needs_reset = (
                self._current_energy
                > self.settings.reset_threshold * self._best_energy
            )
            with torch.no_grad():
                self.residual.copy_(
                    torch.where(
                        needs_reset, self._best_logits - self.log_prior, self.residual
                    )
                )
            self._reset_count += needs_reset.to(self._reset_count.dtype)
        return {"step": self.step_count, "tau": tau}

    def finished(self) -> bool:
        """Finite runs stop at `--steps`; zero runs until interrupted."""
        return self.steps > 0 and self.step_count >= self.steps

    # -- reporting ---------------------------------------------------------
    def sync_stats(self) -> None:
        """Copy device-side scalars into the Python-visible `stats`."""
        current, best, initial, tether = torch.stack(
            (
                self._current_energy,
                self._best_energy,
                self._initial_energy,
                self._tether_value,
            )
        ).cpu().tolist()
        self.stats.current_energy = float(current)
        self.stats.best_energy = float(best)
        self.stats.initial_energy = float(initial)
        self.stats.tether = float(tether)
        self.stats.step = self.step_count
        self.stats.tau = self.current_tau()
        self.stats.learning_rate = self.learning_rate
        self.stats.changed = int(
            (self._best_indices != self.start_indices).sum().item()
        )

    def best_indices_numpy(self) -> "np.ndarray":
        """The best-so-far index map as a `(H, W)` uint8 array."""
        return self._best_indices.detach().cpu().numpy().astype(np.uint8)

    def current_indices_numpy(self) -> "np.ndarray":
        """The current hard index map as a `(H, W)` uint8 array."""
        _, hard = self._soft_and_hard(self.current_tau())
        return hard.detach().cpu().numpy().astype(np.uint8)

    # -- resume ------------------------------------------------------------
    def restore(self, state: dict) -> None:
        """Adopt a validated resume state: parameters, best state, Adam state."""
        if self.parameterization == "coverage":
            self.residual.data.copy_(
                torch.from_numpy(state["residual"]).to(self.device, self.energy.dtype)
            )
        else:
            self.latent.data.copy_(
                torch.from_numpy(state["latent"]).to(self.device, self.energy.dtype)
            )
        self.step_count = int(state.get("step", 0))
        self.learning_rate = float(state.get("learning_rate", self.learning_rate))
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate
        self.optimizer.load_state_dict(state["optimizer_state"])
        self._best_indices.copy_(
            torch.from_numpy(state["best_indices"].astype(np.int64)).to(self.device)
        )
        self._best_energy = torch.tensor(
            float(state.get("best_energy", float("inf"))),
            device=self.device,
            dtype=self.energy.dtype,
        )
        self._current_energy = torch.tensor(
            float(state.get("current_energy", 0.0)),
            device=self.device,
            dtype=self.energy.dtype,
        )
        self._initial_energy = torch.tensor(
            float(state.get("initial_energy", 0.0)),
            device=self.device,
            dtype=self.energy.dtype,
        )
        if self.parameterization == "coverage" and "best_logits" in state:
            self._best_logits.copy_(
                torch.from_numpy(state["best_logits"]).to(
                    self.device, self.energy.dtype
                )
            )
        self._reset_count = torch.tensor(
            int(state.get("resets", 0)), device=self.device, dtype=torch.int64
        )
        generator_state = state.get("generator_state")
        if generator_state is not None:
            # `Generator.set_state` takes the byte tensor on the host even for a
            # CUDA generator; moving it to the device raises.
            self.generator.set_state(generator_state.cpu())
        self.stats.step = self.step_count
        self.stats.tau = self.current_tau()
        self.sync_stats()

    def state(self, **extra) -> dict:
        """Build a resume dictionary from the current session."""
        self.sync_stats()
        state = {
            "version": STATE_VERSION,
            "parameterization_version": PARAMETERIZATION_VERSION,
            "parameterization": self.parameterization,
            "coverage": self.coverage.detach().cpu().numpy(),
            "prior_floor": self.settings.prior_floor,
            "current_indices": self.current_indices_numpy(),
            "best_indices": self.best_indices_numpy(),
            "current_energy": self.stats.current_energy,
            "best_energy": self.stats.best_energy,
            "initial_energy": self.stats.initial_energy,
            "step": self.step_count,
            "total_steps": self.steps,
            "learning_rate": self.learning_rate,
            "optimizer_type": "Adam",
            "optimizer_state": self.optimizer.state_dict(),
            "tau": self.settings.tau,
            "min_tau": self.settings.min_tau,
            "cooling_steps": self.settings.cooling_steps,
            "coverage_tether": self.settings.coverage_tether,
            "coverage_tether_steps": self.settings.coverage_tether_steps,
            "palette": [list(entry) for entry in PALETTE_RGB_255],
            "palette_hash": palette_hash(),
            "palette_version": PALETTE_VERSION,
            "gamut_map_version": GAMUT_MAP_VERSION,
            "settings": self.settings.as_dict(),
            "seed": self.seed,
            "generator_state": self.generator.get_state(),
        }
        if self.parameterization == "coverage":
            state["residual"] = self.residual.detach().cpu().numpy()
            state["best_logits"] = self._best_logits.detach().cpu().numpy()
            state["resets"] = int(self._reset_count.item())
        else:
            state["latent"] = self.latent.detach().cpu().numpy()
        state.update(extra)
        return state


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def validate_state(
    state: dict,
    *,
    source_hash: str | None = None,
    shape: tuple[int, int] | None = None,
    settings: dict | None = None,
) -> None:
    """Reject a resume state that would silently optimise a different problem."""
    if int(state.get("version", -1)) != STATE_VERSION:
        raise ValueError(f"state version {state.get('version')} is not {STATE_VERSION}")
    if state.get("parameterization_version") != PARAMETERIZATION_VERSION:
        raise ValueError(
            "state parameterization version "
            f"{state.get('parameterization_version')!r} is not "
            f"{PARAMETERIZATION_VERSION!r}"
        )
    if state.get("gamut_map_version") != GAMUT_MAP_VERSION:
        raise ValueError(
            f"state gamut map {state.get('gamut_map_version')!r} is not "
            f"{GAMUT_MAP_VERSION!r}"
        )
    if state.get("palette_hash") != palette_hash():
        raise ValueError("state palette does not match this build's palette")
    if source_hash is not None and state.get("source_hash") != source_hash:
        raise ValueError("state source hash does not match the source image")
    if shape is not None and tuple(state.get("shape", ())) != tuple(shape):
        raise ValueError("state shape does not match the fitted image")
    if settings is not None:
        stored = state.get("settings", {})
        mismatched = {
            key: (stored.get(key), value)
            for key, value in settings.items()
            if stored.get(key) != value
        }
        if mismatched:
            raise ValueError(f"state settings do not match: {mismatched}")


# ---------------------------------------------------------------------------
# Snapshots and previews
# ---------------------------------------------------------------------------
@dataclass
class Snapshot:
    """An immutable, CPU-side view of the optimizer for the UI thread."""

    indices: np.ndarray
    preview: np.ndarray
    reconstruction: np.ndarray
    step: int
    current_energy: float
    best_energy: float
    initial_energy: float
    tau: float
    learning_rate: float
    changed: int
    tether: float
    finished: bool


def make_snapshot(optimizer: GradientOptimizer, finished: bool = False) -> Snapshot:
    """Sample the optimizer state into CPU arrays. Runs on the worker thread."""
    optimizer.sync_stats()
    stats = optimizer.stats
    indices = optimizer.current_indices_numpy()
    with torch.no_grad():
        reconstruction = (
            optimizer.energy.reconstruction_srgb(
                torch.from_numpy(indices.astype(np.int64)).to(optimizer.device)
            )
            .permute(1, 2, 0)
            .clamp_(0.0, 1.0)
        )
        reconstruction = (reconstruction * 255.0 + 0.5).to(torch.uint8).cpu().numpy()
    return Snapshot(
        indices=indices,
        preview=dither_preview(indices),
        reconstruction=reconstruction,
        step=stats.step,
        current_energy=stats.current_energy,
        best_energy=stats.best_energy,
        initial_energy=stats.initial_energy,
        tau=stats.tau,
        learning_rate=stats.learning_rate,
        changed=stats.changed,
        tether=stats.tether,
        finished=finished,
    )


class SnapshotBroker:
    """A one-slot mailbox between the optimizer thread and the UI thread.

    `put` never blocks: the optimizer must never wait on the UI. A frame the UI
    has not taken is simply overwritten by the next one. Waiting happens only on
    the consumer side, where `take` parks on a condition variable and releases
    the GIL.
    """

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._latest: Snapshot | None = None
        self._closed = False

    def put(self, snapshot: Snapshot) -> None:
        with self._condition:
            if self._closed:
                return
            self._latest = snapshot
            self._condition.notify_all()

    def take(self, timeout: float | None = None) -> Snapshot | None:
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
    optimizer: GradientOptimizer,
    out_path: Path,
    state_path: Path,
    source_meta: dict | None = None,
) -> None:
    """Atomically write the palette-exact PNG and the resume state.

    The device copy is forced first so a deferred accelerator error surfaces
    here, while the blue-noise start is still available as a fallback.
    """
    try:
        _synchronize(optimizer.device)
        indices = optimizer.best_indices_numpy()
        write_palette_png(indices, out_path)
        save_state(state_path, optimizer.state(**(source_meta or {})))
        print(f"Output: {out_path}")
    except Exception as error:  # a dead CUDA context must not lose the run
        print(f"final device copy failed ({error}); saving blue-noise start")
        fallback_indices = (
            optimizer.start_indices.detach().cpu().numpy().astype(np.uint8)
        )
        write_palette_png(fallback_indices, out_path)
        fallback = optimizer.state(**(source_meta or {}))
        fallback["emergency_snapshot"] = True
        fallback["best_indices"] = fallback_indices.copy()
        save_state(state_path, fallback)


# ---------------------------------------------------------------------------
# Batch and interactive execution
# ---------------------------------------------------------------------------
def run_batch(
    optimizer: GradientOptimizer,
    out_path: Path,
    state_path: Path,
    *,
    autosave_seconds: float = DEFAULT_AUTOSAVE_SECONDS,
    source_meta: dict | None = None,
) -> None:
    """Run the gradient optimization to completion without opening a window."""
    progress = tqdm(
        total=optimizer.steps if optimizer.steps > 0 else None,
        initial=optimizer.step_count,
        desc="gradient",
        unit="step",
        disable=None,
    )
    last_autosave = time.perf_counter()
    try:
        while not optimizer.finished():
            optimizer.step()
            progress.update(1)
            # Reporting costs a device sync, so only refresh at the autosave
            # boundary rather than on every step (matching the annealer).
            now = time.perf_counter()
            autosave_due = (
                autosave_seconds > 0 and now - last_autosave >= autosave_seconds
            )
            if autosave_due:
                optimizer.sync_stats()
                progress.set_postfix_str(
                    f"step {optimizer.step_count} "
                    f"tau {optimizer.stats.tau:.3f} "
                    f"E {optimizer.stats.current_energy:.4f} "
                    f"best {optimizer.stats.best_energy:.4f}",
                    refresh=False,
                )
                save_artifacts(optimizer, out_path, state_path, source_meta)
                last_autosave = now
    finally:
        progress.close()
        save_artifacts(optimizer, out_path, state_path, source_meta)


def run_interactive(
    optimizer: GradientOptimizer,
    source_preview: np.ndarray,
    out_path: Path,
    state_path: Path,
    *,
    fps: int = DEFAULT_FPS,
    autosave_seconds: float = DEFAULT_AUTOSAVE_SECONDS,
    source_meta: dict | None = None,
) -> None:
    """Drive the optimizer on a worker thread and a pygame four-way window."""
    import pygame

    pygame.init()
    image_h, image_w = source_preview.shape[:2]
    pygame.display.set_caption("gradient")
    window_w, window_h = (1280, int(round(1280 * image_h / image_w)))
    screen = pygame.display.set_mode((window_w, window_h), pygame.RESIZABLE)

    split = (image_w // 2, image_h // 2)
    cursor = (window_w / 2.0, window_h / 2.0)
    blue_noise_preview = dither_preview(
        optimizer.start_indices.detach().cpu().numpy().astype(np.uint8)
    )

    broker = SnapshotBroker()
    stop = threading.Event()
    done = threading.Event()
    worker_error: list[BaseException] = []
    present_interval = 1.0 / min(fps, MAX_FPS)

    progress = tqdm(
        total=optimizer.steps if optimizer.steps > 0 else None,
        initial=optimizer.step_count,
        desc="gradient",
        unit="step",
        disable=None,
    )

    def optimise() -> None:
        last_publish = 0.0
        last_autosave = time.perf_counter()
        try:
            while not stop.is_set() and not optimizer.finished():
                optimizer.step()
                now = time.perf_counter()
                if now - last_publish >= present_interval:
                    broker.put(make_snapshot(optimizer))
                    last_publish = now
                if autosave_seconds > 0 and now - last_autosave >= autosave_seconds:
                    save_artifacts(optimizer, out_path, state_path, source_meta)
                    last_autosave = now
            broker.put(make_snapshot(optimizer, finished=True))
        except BaseException as error:  # surface to the UI thread
            worker_error.append(error)
        finally:
            broker.close()
            done.set()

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
            f"gradient step {snapshot.step} "
            f"tau {snapshot.tau:.3f} "
            f"E {snapshot.current_energy:.4f} "
            f"best {snapshot.best_energy:.4f} "
            f"changed {snapshot.changed}"
        )
        pygame.display.flip()
        progress.n = snapshot.step
        progress.set_postfix_str(
            f"step {snapshot.step} "
            f"tau {snapshot.tau:.3f} "
            f"E {snapshot.current_energy:.4f} "
            f"best {snapshot.best_energy:.4f} "
            f"changed {snapshot.changed}",
            refresh=False,
        )

    worker = threading.Thread(target=optimise, name="gradient-optimiser", daemon=True)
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
        save_artifacts(optimizer, out_path, state_path, source_meta)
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
    """Parse command-line options for per-image gradient optimization."""
    parser = argparse.ArgumentParser(
        description="image-specific gradient six-colour e-ink dither"
    )
    parser.add_argument("input", nargs="?", help="source image (fresh run)")
    parser.add_argument(
        "--out",
        default="",
        help="palette-exact PNG, or a directory to write <stem>.gradient.png into "
        "(default: beside the source as <stem>.gradient.png)",
    )
    parser.add_argument("--resume", default="", help="resume a validated state")
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="0 runs until interrupted (default: 5000 fresh, stored value on resume)",
    )
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument(
        "--parameterization",
        choices=("coverage", "threshold"),
        default=None,
        help="coverage: trainable residual ink logits; threshold: fixed-coverage "
        "scalar threshold (default: coverage)",
    )
    parser.add_argument("--prior-floor", type=float, default=None)
    parser.add_argument("--initial-margin", type=float, default=None)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--min-tau", type=float, default=None)
    parser.add_argument(
        "--cooling-steps",
        type=int,
        default=None,
        help="length of the relaxation cooling schedule (default: matches steps)",
    )
    parser.add_argument("--coverage-tether", type=float, default=None)
    parser.add_argument("--coverage-tether-steps", type=int, default=None)
    parser.add_argument("--gradient-clip", type=float, default=None)
    parser.add_argument(
        "--reset-threshold",
        type=float,
        default=None,
        help="reset residual logits to the best when current energy exceeds "
        "best by this factor (default: 1.5; 0 disables)",
    )
    parser.add_argument(
        "--noise-tau",
        type=float,
        default=None,
        help="Langevin noise temperature: Gaussian noise of std sqrt(2*lr*tau) "
        "is added to the residual logits each step to escape local minima "
        "(default: 0.3; 0 disables)",
    )
    parser.add_argument(
        "--noise-cooling-steps",
        type=int,
        default=None,
        help="length of the Langevin noise cooling schedule (default: matches "
        "steps; noise decays to zero over this many steps)",
    )
    parser.add_argument(
        "--kernel-sizes",
        type=_parse_int_list,
        default=None,
        help="comma-separated odd reconstruction kernels (default: 3,7,15)",
    )
    parser.add_argument(
        "--scale-weights",
        type=_parse_float_list,
        default=None,
        help="comma-separated reconstruction-scale weights (default: 0.25,0.35,0.40)",
    )
    parser.add_argument("--luma-weight", type=float, default=None)
    parser.add_argument("--chroma-weight", type=float, default=None)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS, help="preview cap (<= 5)")
    parser.add_argument(
        "--batch",
        action="store_true",
        help="run headless with no preview window; --steps 0 still runs until interrupted",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="auto (CUDA when present, else CPU), cpu, cuda or mps",
    )
    parser.add_argument(
        "--autosave-seconds", type=float, default=DEFAULT_AUTOSAVE_SECONDS
    )
    parser.add_argument("--seed", type=int, default=None)
    return parser


def _output_path(out_arg: str, source: Path) -> Path:
    """Resolve `--out` into the palette-exact PNG's path."""
    if not out_arg:
        return source.with_name(source.stem + ".gradient.png")
    out = Path(out_arg)
    if out.is_dir() or out_arg.endswith(("/", "\\")):
        return out / f"{source.stem}.gradient.png"
    return out


def _resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    """Source, output PNG and state paths, deriving them from a resume state."""
    if args.resume:
        state = load_state(args.resume)
        source = Path(args.input) if args.input else Path(state["source_path"])
        out = _output_path(args.out, source)
        state_path = Path(args.resume)
        return source, out, state_path
    if not args.input:
        raise SystemExit("input is required unless --resume is given")
    source = Path(args.input)
    out = _output_path(args.out, source)
    state_path = Path(str(out) + ".gradient.pt")
    return source, out, state_path


def resolve_settings(
    args: argparse.Namespace, resume_state: dict | None
) -> tuple[GradientSettings, int, float]:
    """Merge CLI overrides over a resume state over the built-in defaults."""
    stored = (resume_state or {}).get("settings", {}) if resume_state else {}

    def pick(explicit, key, fallback):
        if explicit is not None:
            return explicit
        if key in stored:
            value = stored[key]
            return tuple(value) if isinstance(value, list) else value
        return fallback

    settings = GradientSettings(
        kernel_sizes=pick(args.kernel_sizes, "kernel_sizes", DEFAULT_KERNEL_SIZES),
        scale_weights=pick(args.scale_weights, "scale_weights", DEFAULT_SCALE_WEIGHTS),
        luma_weight=float(pick(args.luma_weight, "luma_weight", DEFAULT_LUMA_WEIGHT)),
        chroma_weight=float(
            pick(args.chroma_weight, "chroma_weight", DEFAULT_CHROMA_WEIGHT)
        ),
        parameterization=str(
            pick(args.parameterization, "parameterization", "coverage")
        ),
        prior_floor=float(pick(args.prior_floor, "prior_floor", DEFAULT_PRIOR_FLOOR)),
        initial_margin=float(
            pick(args.initial_margin, "initial_margin", DEFAULT_INITIAL_MARGIN)
        ),
        tau=float(pick(args.tau, "tau", DEFAULT_TAU)),
        min_tau=float(pick(args.min_tau, "min_tau", DEFAULT_MIN_TAU)),
        cooling_steps=int(pick(args.cooling_steps, "cooling_steps", 0)),
        coverage_tether=float(
            pick(args.coverage_tether, "coverage_tether", DEFAULT_COVERAGE_TETHER)
        ),
        coverage_tether_steps=int(
            pick(args.coverage_tether_steps, "coverage_tether_steps", 0)
        ),
        gradient_clip=pick(args.gradient_clip, "gradient_clip", None),
        reset_threshold=float(
            pick(args.reset_threshold, "reset_threshold", DEFAULT_RESET_THRESHOLD)
        ),
        noise_tau=float(pick(args.noise_tau, "noise_tau", DEFAULT_NOISE_TAU)),
        noise_cooling_steps=int(
            pick(args.noise_cooling_steps, "noise_cooling_steps", 0)
        ),
    )
    seed = int(
        args.seed
        if args.seed is not None
        else (resume_state or {}).get("seed", 0)
    )
    learning_rate = float(
        args.learning_rate
        if args.learning_rate is not None
        else (resume_state or {}).get("learning_rate", DEFAULT_LEARNING_RATE)
    )
    return settings, seed, learning_rate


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
            raise SystemExit("a CUDA device is required; this tool does not run on the CPU")
        device = torch.device(args.device)
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise SystemExit(f"CUDA device {device.index} is unavailable")
    else:
        device = torch.device("cpu")
        print("Warning: running on CPU")

    source_path, out_path, state_path = _resolve_paths(args)
    resume_state = load_state(args.resume) if args.resume else None
    settings, seed, learning_rate = resolve_settings(args, resume_state)
    # Resolve the total step count and materialize the default cooling
    # schedules BEFORE snapshotting the settings, so the persisted settings
    # describe the schedules actually used (and a resume validates against
    # them). Previously the snapshot was taken with cooling_steps=0 while the
    # optimizer ran with cooling over `steps`.
    steps = (
        args.steps
        if args.steps is not None
        else int((resume_state or {}).get("total_steps", DEFAULT_STEPS))
    )
    if settings.cooling_steps <= 0:
        settings.cooling_steps = steps if steps > 0 else DEFAULT_STEPS
    if settings.noise_cooling_steps <= 0 and settings.noise_tau > 0.0:
        settings.noise_cooling_steps = steps if steps > 0 else DEFAULT_STEPS
    settings_dict = settings.as_dict()
    source_hash = sha256_file(source_path)
    try:
        target_linear, source_preview = prepare_target(source_path, device)
        energy = GradientEnergy(
            target_linear,
            kernel_sizes=settings.kernel_sizes,
            scale_weights=settings.scale_weights,
            luma_weight=settings.luma_weight,
            chroma_weight=settings.chroma_weight,
        )
        print(f"{source_path}: initial_indices")
        start_indices = anneal.initial_indices(target_linear)
        coverage = coverage_weights(target_linear)

        if resume_state is not None:
            validate_state(
                resume_state,
                source_hash=source_hash,
                shape=(energy.height, energy.width),
                settings=settings_dict,
            )
        else:
            # A fresh run must start from exactly the coverage blue-noise start.
            assert torch.equal(
                start_indices,
                anneal.initial_indices(target_linear),
            )

        optimizer = GradientOptimizer(
            energy,
            settings,
            start_indices=start_indices,
            coverage=coverage,
            seed=seed,
            steps=steps,
            learning_rate=learning_rate,
        )
        if resume_state is not None:
            optimizer.restore(resume_state)

        source_meta = {
            "source_path": str(source_path),
            "source_hash": source_hash,
            "shape": (energy.height, energy.width),
            "settings": settings_dict,
        }
        if args.batch:
            run_batch(
                optimizer,
                out_path,
                state_path,
                autosave_seconds=args.autosave_seconds,
                source_meta=source_meta,
            )
        else:
            run_interactive(
                optimizer,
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
