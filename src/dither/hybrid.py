"""Gradient-nominated, exact-delta-accepted dithering to the six-ink palette.

This is a sibling of `anneal.py` and `gradient.py` that combines the two
approaches. The straight-through gradient of the reconstruction loss is used
only to *nominate* a candidate ink for each pixel; the actual acceptance is
decided by the annealer's exact discrete energy delta (`tiled_delta`), so a
flip is applied only when it provably does not increase the objective.

Why this fixes the gradient optimizer's weakness: the straight-through gradient
represents only the first-order term of the quadratic loss change and omits the
positive curvature cost, so it can point at an ink whose exact flip is harmful.
Here the gradient is demoted to a proposal heuristic and the exact delta is the
gatekeeper, restoring the curvature term and guaranteeing monotonic hard-energy
improvement within a sweep (up to float drift, bounded by a per-sweep recompute).

The optimizer state lives on the accelerator: the index map, the incremental
reconstruction residual, the best state, and the counters are all device
resident. The CPU only decodes the source, reports, and persists state.

Usage:
    uv run python -m dither.hybrid input.jpg \
        --out runs/hybrid/input.png --sweeps 100 --device cuda
    uv run python -m dither.hybrid --resume runs/hybrid/input.png.hybrid.pt
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .anneal import (
    DEFAULT_AUTOSAVE_SECONDS,
    DEFAULT_CHROMA_WEIGHT,
    DEFAULT_KERNEL_SIZES,
    DEFAULT_LUMA_WEIGHT,
    DEFAULT_SCALE_WEIGHTS,
    GAMUT_MAP_VERSION,
    PALETTE_VERSION,
    ReconstructionEnergy,
    initial_indices,
    load_state,
    palette_hash,
    prepare_target,
    save_state,
    sha256_file,
    write_palette_png,
)
from .gradient import GradientEnergy, run_batch, save_artifacts
from .palette import NUM_COLOURS, PALETTE_RGB_255

# Bump when the reconstruction maths or the optimizer state changes: a state
# saved by an older objective is not a valid resume.
STATE_VERSION = 2

DEFAULT_SWEEPS = 100


@dataclass
class HybridSettings:
    """Every value that changes the objective."""

    kernel_sizes: tuple[int, ...] = DEFAULT_KERNEL_SIZES
    scale_weights: tuple[float, ...] = DEFAULT_SCALE_WEIGHTS
    luma_weight: float = DEFAULT_LUMA_WEIGHT
    chroma_weight: float = DEFAULT_CHROMA_WEIGHT

    def as_dict(self) -> dict:
        return {
            "kernel_sizes": list(self.kernel_sizes),
            "scale_weights": list(self.scale_weights),
            "luma_weight": self.luma_weight,
            "chroma_weight": self.chroma_weight,
        }


@dataclass
class HybridStats:
    """Running counters reported in the title bar and on exit."""

    step: int = 0
    sweep: int = 0
    current_energy: float = 0.0
    best_energy: float = float("inf")
    initial_energy: float = 0.0
    proposed: int = 0
    accepted: int = 0
    changed: int = 0
    tau: float = 0.0
    history: list[float] = field(default_factory=list)


class HybridOptimizer:
    """Gradient-nominated, exact-delta-accepted refinement of an index map.

    One sweep is: compute the straight-through gradient of the reconstruction
    loss with respect to the assignment probabilities at the current hard
    state, then walk every lattice phase. For each phase the gradient nominates
    the ink whose probability increase most reduces the loss (excluding the
    current ink), and the annealer's exact `tiled_delta` decides whether that
    flip is accepted. Because a phase's pixels have disjoint reconstruction
    supports, the accepted deltas add exactly and the sweep is monotonic.

    The public interface mirrors `GradientOptimizer` (`step`, `sync_stats`,
    `stats`, `best_indices_numpy`, `state`, `restore`, `finished`,
    `start_indices`, `device`) so the gradient module's batch runner and
    artifact saver can drive it unchanged.
    """

    def __init__(
        self,
        energy: ReconstructionEnergy,
        settings: HybridSettings,
        *,
        indices: torch.Tensor,
        start_indices: torch.Tensor | None = None,
        seed: int = 0,
        sweeps: int = DEFAULT_SWEEPS,
    ) -> None:
        self.energy = energy
        self.settings = settings
        self.device = energy.device
        self.seed = int(seed)
        self.sweeps = int(sweeps)
        # Alias so the gradient module's generic `run_batch` drives this
        # optimizer unchanged (it reads `steps` for the progress bar).
        self.steps = self.sweeps
        # The differentiable twin of the exact energy, used only to produce the
        # nomination gradient. Both share the same objective (verified by the
        # gradient module's loss-parity tests).
        self.grad_energy = GradientEnergy(
            energy.target_linear,
            kernel_sizes=settings.kernel_sizes,
            scale_weights=settings.scale_weights,
            luma_weight=settings.luma_weight,
            chroma_weight=settings.chroma_weight,
        )

        self.indices = indices.to(self.device, torch.int32).clone()
        self.reconstruction_residual = energy.initial_residual(self.indices)
        self.start_indices = (
            start_indices.to(self.device, torch.int32).clone()
            if start_indices is not None
            else self.indices.clone()
        )

        self.stats = HybridStats()
        self.stats.initial_energy = float(
            energy.energy_tensor(self.reconstruction_residual, residual=True)
        )
        self.stats.current_energy = self.stats.initial_energy
        self.stats.best_energy = self.stats.initial_energy
        self.best_indices = self.indices.clone()
        self._best_indices = self.best_indices
        self._current_energy = torch.tensor(
            self.stats.initial_energy, device=self.device, dtype=self.energy.dtype
        )
        self._best_energy = self._current_energy.clone()
        self._initial_energy = self._current_energy.clone()
        # Device-resident counters so the hot loop never reads a scalar back.
        self._proposed = torch.zeros((), device=self.device, dtype=torch.int64)
        self._accepted = torch.zeros((), device=self.device, dtype=torch.int64)

        self.phase_count = len(self.energy.phases())
        self.step_count = 0
        self._phase_order = self._make_phase_order(0)

    # -- phase ordering ----------------------------------------------------
    def _make_phase_order(self, sweep: int) -> list[tuple[int, int]]:
        """A deterministically shuffled phase order for one sweep."""
        order_generator = torch.Generator(device=self.device)
        order_generator.manual_seed(self.seed * 100003 + sweep)
        ordering = torch.randperm(
            self.phase_count, generator=order_generator, device=self.device
        )
        phases = self.energy.phases()
        return [phases[int(index)] for index in ordering]

    # -- nomination gradient ----------------------------------------------
    def _nomination_gradient(self) -> torch.Tensor:
        """`dL/dp` at the current hard assignment, as `(H, W, NUM_COLOURS)`.

        The assignment is a one-hot leaf, so the gradient is the exact
        first-order coefficient of the quadratic loss change for each ink. The
        ink with the most negative gradient is the one whose probability
        increase most reduces the loss; the exact delta then supplies the
        omitted curvature term before anything is accepted.

        This must run OUTSIDE `torch.no_grad()` so the autograd graph is built;
        the returned gradient is detached for use in the (no-grad) phase loop.
        """
        assignment = F.one_hot(self.indices.long(), NUM_COLOURS).to(self.energy.dtype)
        assignment.requires_grad_(True)
        loss = self.grad_energy.forward(assignment)
        grad = torch.autograd.grad(loss, assignment)[0]
        return grad.detach()

    # -- one sweep ---------------------------------------------------------
    def run_sweep(self) -> None:
        """Nominate inks from the gradient and accept only exact-improving flips."""
        grad = self._nomination_gradient()
        with torch.no_grad():
            for a, b in self._phase_order:
                rows, cols = self.energy.phase_coords(a, b)
                if rows.numel() == 0 or cols.numel() == 0:
                    continue
                shape = (rows.numel(), cols.numel())
                current = self.indices[rows[:, None], cols[None, :]]
                g = grad[rows[:, None], cols[None, :]]
                # Never nominate the current ink: mask it out of the argmin.
                g_masked = g.scatter(
                    -1, current.unsqueeze(-1), torch.full_like(g, float("inf"))
                )
                candidate = g_masked.argmin(-1)
                # Exact discrete deltas for the nominated inks, against the
                # frozen reconstruction. A phase's pixels have disjoint
                # supports, so the accepted deltas add exactly.
                delta = self.energy.tiled_delta(
                    self.indices,
                    a,
                    b,
                    candidate,
                    self.reconstruction_residual,
                    residual=True,
                )
                accepted = delta <= 0.0
                self.energy.apply_phase(
                    self.reconstruction_residual,
                    self.indices,
                    rows,
                    cols,
                    candidate.reshape(-1),
                    accepted,
                    (a, b),
                )
                self._proposed += shape[0] * shape[1]
                self._accepted += accepted.sum()
                energy_tensor = self._current_energy + delta[accepted].sum()
                improved = energy_tensor < self._best_energy
                self._best_energy = torch.where(
                    improved, energy_tensor, self._best_energy
                )
                self._best_indices.copy_(
                    torch.where(improved, self.indices, self._best_indices)
                )
                self._current_energy = energy_tensor
        self._finish_sweep()

    def _finish_sweep(self) -> None:
        """Close the sweep: recompute the objective and shuffle the next order.

        Recomputing once per sweep bounds floating-point drift in the phase-wise
        delta accumulation, matching the annealer.
        """
        self._current_energy = self.energy.energy_tensor(
            self.reconstruction_residual, residual=True
        )
        improved = self._current_energy < self._best_energy
        self._best_energy = torch.where(
            improved, self._current_energy, self._best_energy
        )
        self._best_indices.copy_(
            torch.where(improved, self.indices, self._best_indices)
        )
        self.stats.sweep += 1
        self.stats.current_energy = float(self._current_energy)
        self.stats.history.append(self.stats.current_energy)
        self._phase_order = self._make_phase_order(self.stats.sweep)

    # -- gradient-compatible interface ------------------------------------
    def step(self) -> dict:
        """Run one sweep; returns per-step stats (device-free)."""
        self.run_sweep()
        self.step_count += 1
        return {"sweep": self.stats.sweep}

    def finished(self) -> bool:
        """Finite runs stop at `--sweeps`; zero runs until interrupted."""
        return self.sweeps > 0 and self.stats.sweep >= self.sweeps

    def sync_stats(self) -> None:
        """Copy device-side scalars into the Python-visible `stats`."""
        current, best, initial, proposed, accepted = torch.stack(
            (
                self._current_energy,
                self._best_energy,
                self._initial_energy,
                self._proposed.to(self.energy.dtype),
                self._accepted.to(self.energy.dtype),
            )
        ).cpu().tolist()
        self.stats.current_energy = float(current)
        self.stats.best_energy = float(best)
        self.stats.initial_energy = float(initial)
        self.stats.proposed = int(proposed)
        self.stats.accepted = int(accepted)
        self.stats.step = self.step_count
        self.stats.changed = int(
            (self._best_indices != self.start_indices).sum().item()
        )

    def best_indices_numpy(self) -> "np.ndarray":
        """The best-so-far index map as a `(H, W)` uint8 array."""
        return self._best_indices.detach().cpu().numpy().astype(np.uint8)

    def current_indices_numpy(self) -> "np.ndarray":
        """The current index map as a `(H, W)` uint8 array."""
        return self.indices.detach().cpu().numpy().astype(np.uint8)

    # -- resume ------------------------------------------------------------
    def restore(self, state: dict) -> None:
        """Adopt a validated resume state: indices, counters and order."""
        self.indices = torch.from_numpy(state["indices"].astype(np.int32)).to(
            self.device
        )
        self.best_indices = torch.from_numpy(
            state.get("best_indices", state["indices"]).astype(np.int32)
        ).to(self.device)
        self._best_indices = self.best_indices
        self.reconstruction_residual = self.energy.initial_residual(self.indices)
        self.stats.sweep = int(state.get("sweep", 0))
        self.step_count = self.stats.sweep
        self.stats.proposed = int(state.get("proposed", 0))
        self.stats.accepted = int(state.get("accepted", 0))
        self.stats.current_energy = float(
            state.get(
                "current_energy",
                self.energy.energy_tensor(
                    self.reconstruction_residual, residual=True
                ),
            )
        )
        self.stats.best_energy = float(
            state.get("best_energy", self.stats.current_energy)
        )
        self.stats.initial_energy = float(
            state.get("initial_energy", self.stats.initial_energy)
        )
        self._current_energy = torch.tensor(
            self.stats.current_energy, device=self.device, dtype=self.energy.dtype
        )
        self._best_energy = torch.tensor(
            self.stats.best_energy, device=self.device, dtype=self.energy.dtype
        )
        self._proposed = torch.tensor(
            self.stats.proposed, device=self.device, dtype=torch.int64
        )
        self._accepted = torch.tensor(
            self.stats.accepted, device=self.device, dtype=torch.int64
        )
        self._phase_order = self._make_phase_order(self.stats.sweep)
        self.sync_stats()

    def state(self, **extra) -> dict:
        """Build a resume dictionary from the current session."""
        self.sync_stats()
        state = {
            "version": STATE_VERSION,
            "indices": self.indices.detach().cpu().numpy().astype(np.uint8),
            "best_indices": self._best_indices.detach().cpu().numpy().astype(np.uint8),
            "current_energy": self.stats.current_energy,
            "best_energy": self.stats.best_energy,
            "initial_energy": self.stats.initial_energy,
            "sweep": self.stats.sweep,
            "proposed": self.stats.proposed,
            "accepted": self.stats.accepted,
            "total_sweeps": self.sweeps,
            "palette": [list(entry) for entry in PALETTE_RGB_255],
            "palette_hash": palette_hash(),
            "palette_version": PALETTE_VERSION,
            "gamut_map_version": GAMUT_MAP_VERSION,
            "settings": self.settings.as_dict(),
            "seed": self.seed,
        }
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
# CLI
# ---------------------------------------------------------------------------
def _parse_int_list(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split(",") if part.strip())


def _parse_float_list(text: str) -> tuple[float, ...]:
    return tuple(float(part) for part in text.split(",") if part.strip())


def build_parser() -> argparse.ArgumentParser:
    """The command-line interface for the hybrid optimizer."""
    parser = argparse.ArgumentParser(
        description="gradient-nominated, exact-delta-accepted six-colour dither"
    )
    parser.add_argument("input", nargs="?", help="source image (fresh run)")
    parser.add_argument(
        "--out",
        default="",
        help="palette-exact PNG, or a directory to write <stem>.hybrid.png into "
        "(default: beside the source as <stem>.hybrid.png)",
    )
    parser.add_argument("--resume", default="", help="resume a validated state")
    parser.add_argument(
        "--sweeps",
        type=int,
        default=None,
        help="0 runs until interrupted (default: 100 fresh, stored value on resume)",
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
    parser.add_argument(
        "--batch",
        action="store_true",
        help="run headless with no preview window; --sweeps 0 still runs until interrupted",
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
        return source.with_name(source.stem + ".hybrid.png")
    out = Path(out_arg)
    if out.is_dir() or out_arg.endswith(("/", "\\")):
        return out / f"{source.stem}.hybrid.png"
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
    state_path = Path(str(out) + ".hybrid.pt")
    return source, out, state_path


def resolve_settings(
    args: argparse.Namespace, resume_state: dict | None
) -> tuple[HybridSettings, int]:
    """Merge CLI overrides over a resume state over the built-in defaults."""
    stored = (resume_state or {}).get("settings", {}) if resume_state else {}

    def pick(explicit, key, fallback):
        if explicit is not None:
            return explicit
        if key in stored:
            value = stored[key]
            return tuple(value) if isinstance(value, list) else value
        return fallback

    settings = HybridSettings(
        kernel_sizes=pick(args.kernel_sizes, "kernel_sizes", DEFAULT_KERNEL_SIZES),
        scale_weights=pick(args.scale_weights, "scale_weights", DEFAULT_SCALE_WEIGHTS),
        luma_weight=float(pick(args.luma_weight, "luma_weight", DEFAULT_LUMA_WEIGHT)),
        chroma_weight=float(
            pick(args.chroma_weight, "chroma_weight", DEFAULT_CHROMA_WEIGHT)
        ),
    )
    seed = int(
        args.seed
        if args.seed is not None
        else (resume_state or {}).get("seed", 0)
    )
    return settings, seed


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point: validate the device, build the optimizer, run batch."""
    args = build_parser().parse_args(argv)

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
    settings, seed = resolve_settings(args, resume_state)
    settings_dict = settings.as_dict()
    source_hash = sha256_file(source_path)
    try:
        target_linear, source_preview = prepare_target(source_path, device)
        energy = ReconstructionEnergy(
            target_linear,
            kernel_sizes=settings.kernel_sizes,
            scale_weights=settings.scale_weights,
            luma_weight=settings.luma_weight,
            chroma_weight=settings.chroma_weight,
        )
        print(f"{source_path}: initial_indices")
        start_indices = initial_indices(target_linear)
        if resume_state is not None:
            validate_state(
                resume_state,
                source_hash=source_hash,
                shape=(energy.height, energy.width),
                settings=settings_dict,
            )
            indices = torch.from_numpy(resume_state["indices"].astype(np.int32)).to(
                device
            )
        else:
            indices = start_indices

        sweeps = (
            args.sweeps
            if args.sweeps is not None
            else int((resume_state or {}).get("total_sweeps", DEFAULT_SWEEPS))
        )
        optimizer = HybridOptimizer(
            energy,
            settings,
            indices=indices,
            start_indices=start_indices,
            seed=seed,
            sweeps=sweeps,
        )
        if resume_state is not None:
            optimizer.restore(resume_state)

        source_meta = {
            "source_path": str(source_path),
            "source_hash": source_hash,
            "shape": (energy.height, energy.width),
            "settings": settings_dict,
        }
        # The hybrid currently runs headless; the gradient module's batch
        # runner and artifact saver drive it (the interface matches).
        run_batch(
            optimizer,
            out_path,
            state_path,
            autosave_seconds=args.autosave_seconds,
            source_meta=source_meta,
        )
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())