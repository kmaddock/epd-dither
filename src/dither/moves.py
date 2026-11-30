"""Compatibility shim over the grouped-move implementation.

The grouped move sets used to live here as a standalone optimizer, so the
comparison would not disturb `anneal.py`. They are now part of the shipped
optimizer -- `anneal.Annealer` with `AnnealSettings.move_set` -- and the exact
geometry moved to `dither.grouped`.

This module is kept so the experiment tools and any saved scripts keep working,
and so there is exactly one implementation: `MoveAnnealer` is a thin adapter over
`anneal.Annealer`, not a second code path. Tests and benchmarks that go through
it are therefore exercising the shipping code.
"""

from __future__ import annotations

import torch

from . import grouped
from .anneal import Annealer, AnnealSettings, ReconstructionEnergy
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

# The move set names, re-exported so callers do not need to know which module
# they came from.
PAIR_SWAP = grouped.PAIR_SWAP
PAIR_RANDOM = grouped.PAIR_RANDOM
QUAD_TRANSPOSE = grouped.QUAD_TRANSPOSE
QUAD_SWAP = grouped.QUAD_SWAP
QUAD_RANDOM = grouped.QUAD_RANDOM
QUAD_ORIENTED_RANDOM = grouped.QUAD_ORIENTED_RANDOM

VARIANT_NAMES = MOVE_SETS


class MoveAnnealer(Annealer):
    """`anneal.Annealer` over a chosen move set, for the experiment tools.

    A thin adapter: it builds the `AnnealSettings` the shipping optimizer wants
    and otherwise adds nothing to the loop, so a measurement taken through this
    class is a measurement of the shipped code path.
    """

    def __init__(
        self,
        energy: ReconstructionEnergy,
        variant: str = SINGLE,
        *,
        indices: torch.Tensor,
        seed: int = 0,
        sweeps: int = 100,
        greedy: bool = True,
        importance_sample: bool = False,
        min_ink_probability: float | None = None,
        temperature: float | None = None,
        min_temperature_ratio: float | None = None,
    ) -> None:
        settings = AnnealSettings(
            kernel_sizes=tuple(energy.kernel_sizes),
            scale_weights=tuple(energy.scale_weights),
            luma_weight=float(energy.channel_weights[0, 0]),
            chroma_weight=float(energy.channel_weights[0, 1]),
            greedy=bool(greedy),
            importance_sample=bool(importance_sample),
            move_set=variant,
        )
        if min_ink_probability is not None:
            settings.min_ink_probability = float(min_ink_probability)
        if energy.bilateral:
            # The energy object already carries the guidance, so the settings
            # must agree with it or `validate_state` would disagree with the
            # objective actually being optimized.
            settings.bilateral = True
            settings.range_sigma = float(energy.range_sigma)
        super().__init__(
            energy,
            settings,
            indices=indices,
            seed=seed,
            sweeps=sweeps,
            temperature=temperature,
            min_temperature_ratio=(
                min_temperature_ratio
                if min_temperature_ratio is not None
                else 0.001
            ),
        )
        self.variant = variant

    @property
    def groups_moved(self) -> int:
        """Groups proposed, in the grouped path's own units."""
        if not self.grouped:
            return self.stats.proposals
        return self.stats.proposals // len(self.members)

    @property
    def accepted_groups(self) -> int:
        """Moves taken, which for the grouped path is counted per group."""
        return int(self.stats.accepted_downhill)

    @property
    def accepted_pixels(self) -> int:
        """Accepted moves, in the same units as the reporting counters."""
        return int(self.stats.accepted_downhill)

    def full_energy(self) -> float:
        """The objective from scratch at the current state (the honest number)."""
        return self.energy.full_energy(self.indices)

    def best_energy_exact(self) -> float:
        """The objective from scratch at the stored best state."""
        return self.energy.full_energy(self._best_indices)


def run_variant(
    energy: ReconstructionEnergy,
    indices: torch.Tensor,
    variant: str,
    sweeps: int,
    **kwargs,
) -> MoveAnnealer:
    """Build an annealer over `variant` and run it to completion."""
    annealer = MoveAnnealer(energy, variant, indices=indices, sweeps=sweeps, **kwargs)
    while not annealer.finished():
        annealer.run_sweep()
    return annealer


__all__ = [
    "LAYOUTS",
    "MOVE_SETS",
    "MoveAnnealer",
    "PAIR_RANDOM",
    "PAIR_SWAP",
    "QUAD_ORIENTED_RANDOM",
    "QUAD_RANDOM",
    "QUAD_SWAP",
    "QUAD_TRANSPOSE",
    "SINGLE",
    "VARIANT_NAMES",
    "apply_group",
    "candidate_layouts",
    "joint_group_delta",
    "move_rule",
    "phase_grid",
    "pitch_for",
    "propose_group",
    "run_variant",
]
