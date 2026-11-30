"""Tests for the grouped-pixel move sets of the annealing ditherer.

The move sets are part of the shipped optimizer: `anneal.Annealer` with
`AnnealSettings.move_set`. These tests pin the two properties that make the
grouped path trustworthy -- that a grouped move is scored *exactly*, and that the
one-pixel move set is unchanged -- plus the behaviour that motivates the feature
in the first place: a grouped move set escapes the discrete local minimum where
single-pixel greedy descent freezes.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from dither import anneal, grouped
from dither.palette import NUM_COLOURS


@pytest.fixture()
def tmp_path():
    """A workspace-local temp dir; the system temp base is not writable here."""
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
        yield Path(directory)


def _target(height: int, width: int, seed: int = 0) -> torch.Tensor:
    """A smooth linear-light target, as the gamut-mapped source would be."""
    generator = torch.Generator().manual_seed(seed)
    raw = torch.rand((3, height, width), generator=generator)
    smooth = F.avg_pool2d(raw, 5, stride=1, padding=2)
    for _ in range(3):
        smooth = 0.5 * smooth + 0.5 * F.avg_pool2d(smooth, 5, stride=1, padding=2)
    return smooth.clamp(0.0, 1.0)


def _indices(height: int, width: int, seed: int = 1) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(NUM_COLOURS, (height, width), generator=generator).long()


def _energy(
    height: int = 21, width: int = 23, kernels=(3,), weights=None
) -> anneal.ReconstructionEnergy:
    if weights is None:
        weights = tuple(1.0 for _ in kernels)
    return anneal.ReconstructionEnergy(
        _target(height, width), kernel_sizes=kernels, scale_weights=weights
    )


def _annealer(
    energy: anneal.ReconstructionEnergy,
    indices: torch.Tensor,
    move_set: str,
    *,
    sweeps: int = 1,
    seed: int = 0,
    greedy: bool = True,
) -> anneal.Annealer:
    settings = anneal.AnnealSettings(
        kernel_sizes=tuple(energy.kernel_sizes),
        scale_weights=tuple(energy.scale_weights),
        greedy=greedy,
        move_set=move_set,
    )
    return anneal.Annealer(
        energy, settings, indices=indices, seed=seed, sweeps=sweeps
    )


def _with_pixels(
    indices: torch.Tensor, coords: list[tuple[int, int]], inks: list[int]
) -> torch.Tensor:
    out = indices.clone()
    for (row, col), ink in zip(coords, inks):
        out[row, col] = ink
    return out


def _member_grid(
    indices: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    layout: tuple[tuple[int, int], ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`(k, G)` member coordinates and the current inks under them."""
    groups = rows.numel() * cols.numel()
    member_rows = (
        torch.stack([rows + r for r, _ in layout], dim=0)[:, :, None]
        .expand(len(layout), rows.numel(), cols.numel())
        .reshape(len(layout), groups)
    )
    member_cols = (
        torch.stack([cols + c for _, c in layout], dim=0)[:, None, :]
        .expand(len(layout), rows.numel(), cols.numel())
        .reshape(len(layout), groups)
    )
    return member_rows, member_cols, indices[member_rows, member_cols]


# ---------------------------------------------------------------------------
# Layout and lattice geometry
# ---------------------------------------------------------------------------
def test_move_rules_are_consistent():
    """Every advertised move set resolves, and only `single` is one pixel."""
    for name in grouped.MOVE_SETS:
        layout, rule, _ = grouped.move_rule(name)
        assert layout in grouped.LAYOUTS
        assert rule in ("none", "transpose", "permute", "random")
    assert grouped.move_rule(grouped.SINGLE)[0] == "single"
    with pytest.raises(ValueError, match="unknown move set"):
        grouped.move_rule("nope")


@pytest.mark.parametrize("move_set", grouped.MOVE_SETS)
def test_pitch_keeps_groups_disjoint(move_set):
    """A group's kernel footprint must stay inside its own tile.

    Disjointness is what makes the per-group exact deltas add, so the phase
    total can be summed instead of recomputing the objective.
    """
    energy = _energy(41, 43, kernels=(3, 7, 15))
    pitch = grouped.pitch_for(energy, move_set)
    for layout in grouped.candidate_layouts(move_set):
        assert pitch >= energy.window + grouped.max_extent(layout)


def test_single_move_set_keeps_the_baseline_lattice():
    """`single` must not pay the grouped lattice's extra pitch."""
    energy = _energy(41, 43, kernels=(3, 7, 15))
    assert grouped.pitch_for(energy, grouped.SINGLE) == energy.window


@pytest.mark.parametrize("kernel_sizes", [(3,), (3, 7, 15)])
def test_phase_grid_reproduces_phase_coords(kernel_sizes):
    """At the baseline pitch the grid must equal `energy.phase_coords`."""
    energy = _energy(41, 43, kernels=kernel_sizes)
    for a, b in [(0, 0), (1, 2), (5, 7)]:
        expected_rows, expected_cols = energy.phase_coords(a, b)
        rows, cols = grouped.phase_grid(energy, energy.window, a, b, 0, 0)
        assert torch.equal(rows, expected_rows)
        assert torch.equal(cols, expected_cols)


# ---------------------------------------------------------------------------
# Exact joint delta
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("move_set", grouped.MOVE_SETS)
@pytest.mark.parametrize("kernel_sizes", [(3,), (3, 7, 15)])
def test_joint_delta_matches_brute_force_including_borders(move_set, kernel_sizes):
    """The joint delta must equal the true change in the objective.

    Border origins are included deliberately: the objective zero-pads its blur,
    so a kernel is truncated at the frame edge and the interaction between two
    pixels depends on where they are, not just how far apart. An offset-only
    interaction table would be wrong here.
    """
    energy = _energy(31, 33, kernels=kernel_sizes)
    indices = _indices(31, 33)
    padded = energy.pad_residual(energy.initial_residual(indices))
    base = energy.full_energy(indices)
    generator = torch.Generator().manual_seed(5)

    for layout in grouped.candidate_layouts(move_set):
        pitch = energy.window + grouped.max_extent(layout)
        for row0, col0 in [(6, 6), (0, 0), (28, 30), (0, 30), (28, 0)]:
            coords = [(row0 + r, col0 + c) for r, c in layout]
            if any(r >= 31 or c >= 33 for r, c in coords):
                continue
            proposed = torch.randint(
                NUM_COLOURS, (len(layout), 1, 1),
                generator=generator, dtype=torch.int32,
            )
            joint = energy.full_energy(
                _with_pixels(indices, coords, [int(p) for p in proposed.reshape(-1)])
            ) - base
            got = grouped.joint_group_delta(
                energy,
                indices,
                torch.tensor([row0]),
                torch.tensor([col0]),
                pitch,
                proposed,
                padded,
                layout,
            )
            assert got.item() == pytest.approx(joint, abs=1e-3), (move_set, row0, col0)


@pytest.mark.parametrize("move_set", grouped.MOVE_SETS)
def test_joint_delta_is_additive_across_disjoint_groups(move_set):
    """Groups a pitch apart must score as the sum of their own deltas."""
    energy = _energy(51, 53, kernels=(3, 7, 15))
    indices = _indices(51, 53)
    layout = grouped.candidate_layouts(move_set)[0]
    pitch = grouped.pitch_for(energy, move_set)
    padded = energy.pad_residual(energy.initial_residual(indices))
    base = energy.full_energy(indices)
    generator = torch.Generator().manual_seed(9)
    rows = torch.tensor([5, 5 + pitch])
    cols = torch.tensor([5, 5 + pitch])
    proposed = torch.randint(
        NUM_COLOURS, (len(layout), 2, 2), generator=generator, dtype=torch.int32
    )
    deltas = grouped.joint_group_delta(
        energy, indices, rows, cols, pitch, proposed, padded, layout
    )
    coords = [
        (int(r) + dr, int(c) + dc)
        for r in rows for c in cols for dr, dc in layout
    ]
    inks = [
        int(proposed[m, i, j])
        for i in range(2) for j in range(2) for m in range(len(layout))
    ]
    joint = energy.full_energy(_with_pixels(indices, coords, inks)) - base
    assert deltas.sum().item() == pytest.approx(joint, abs=1e-3)


def test_joint_delta_is_zero_for_an_unchanged_group():
    """A group proposing the inks already in place must have no effect."""
    energy = _energy(31, 33, kernels=(3, 7, 15))
    indices = _indices(31, 33)
    padded = energy.pad_residual(energy.initial_residual(indices))
    layout = grouped.LAYOUTS["quad"]
    pitch = grouped.pitch_for(energy, grouped.QUAD_SWAP)
    rows = torch.tensor([6])
    cols = torch.tensor([6])
    current = torch.stack([indices[rows + r, cols + c] for r, c in layout]).reshape(
        len(layout), 1, 1
    )
    delta = grouped.joint_group_delta(
        energy, indices, rows, cols, pitch, current, padded, layout
    )
    assert delta.item() == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("move_set", grouped.MOVE_SETS)
def test_apply_group_matches_a_from_scratch_residual(move_set):
    """The incremental residual must equal the objective re-solved from scratch.

    If the scatter were off by a radius, or clipped at the wrong frame bound,
    the maintained reconstruction would drift from the truth and every later
    delta would be scored against a stale state.
    """
    energy = _energy(41, 43, kernels=(3, 7, 15))
    indices = _indices(41, 43)
    layout = grouped.candidate_layouts(move_set)[0]
    pitch = grouped.pitch_for(energy, move_set)
    generator = torch.Generator().manual_seed(3)

    for a, b in [(0, 0), (1, 1), (8, 3)]:
        rows, cols = energy.grouped_phase_coords(pitch, a, b, layout)
        if rows.numel() == 0 or cols.numel() == 0:
            continue
        groups = rows.numel() * cols.numel()
        _, _, current = _member_grid(indices, rows, cols, layout)
        if grouped.move_rule(move_set)[1] == "none":
            alternate = torch.randint(
                1, NUM_COLOURS, current.shape,
                generator=generator, dtype=torch.int32,
            )
            proposed = (current + alternate) % NUM_COLOURS
        else:
            proposed = grouped.propose_group(
                current, move_set, torch.Generator().manual_seed(4)
            )
        target_indices = indices.clone()
        padded = energy.pad_residual(energy.initial_residual(target_indices))
        grouped.apply_group(
            energy, padded, target_indices, rows, cols, pitch, proposed,
            torch.ones(groups, dtype=torch.bool), layout,
        )
        fresh = energy.pad_residual(energy.initial_residual(target_indices))
        worst = max(
            (padded[i] - fresh[i]).abs().max().item() for i in range(len(padded))
        )
        assert worst < 1e-5, (move_set, a, b)


# ---------------------------------------------------------------------------
# Proposals
# ---------------------------------------------------------------------------
def test_transpose_swaps_exactly_two_members():
    """A transpose is the literal adjacent-pair swap: exactly two pixels change."""
    energy = _energy(31, 33, kernels=(3, 7, 15))
    indices = _indices(31, 33)
    move_set = grouped.QUAD_TRANSPOSE
    layout = grouped.LAYOUTS["quad"]
    pitch = grouped.pitch_for(energy, move_set)
    rows, cols = energy.grouped_phase_coords(pitch, 0, 0, layout)
    groups = rows.numel() * cols.numel()
    _, _, current = _member_grid(indices, rows, cols, layout)
    proposed = grouped.propose_group(
        current, move_set, torch.Generator().manual_seed(7)
    )
    changed = (proposed != current).sum(dim=0)
    assert int(changed.max()) <= 2
    assert int(changed.sum()) > 0
    for group in range(groups):
        assert sorted(proposed[:, group].tolist()) == sorted(current[:, group].tolist())


def test_random_rule_always_changes_every_member():
    """The `random` rule must never propose the ink already in place."""
    energy = _energy(31, 33, kernels=(3, 7, 15))
    indices = _indices(31, 33)
    move_set = grouped.QUAD_RANDOM
    layout = grouped.LAYOUTS["quad"]
    pitch = grouped.pitch_for(energy, move_set)
    rows, cols = energy.grouped_phase_coords(pitch, 0, 0, layout)
    _, _, current = _member_grid(indices, rows, cols, layout)
    proposed = grouped.propose_group(
        current, move_set, torch.Generator().manual_seed(7)
    )
    assert torch.equal(
        proposed != current, torch.ones_like(proposed, dtype=torch.bool)
    )


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------
def test_single_move_set_reproduces_the_default_annealer():
    """With `move_set=single` the optimizer must be bit-identical to before.

    The grouped work added a branch to `run_phase`, so this pins that the
    default path did not move.
    """
    energy = _energy(31, 33, kernels=(3, 7, 15))
    indices = _indices(31, 33)
    baseline = _annealer(energy, indices, grouped.SINGLE, sweeps=3, seed=5)
    reference = anneal.Annealer(
        energy,
        anneal.AnnealSettings(kernel_sizes=(3, 7, 15), greedy=True),
        indices=indices,
        seed=5,
        sweeps=3,
    )
    assert baseline.phase_count == reference.phase_count
    assert baseline.phase_count == energy.window**2
    for _ in range(3):
        baseline.run_sweep()
        reference.run_sweep()
        assert baseline.stats.current_energy == pytest.approx(
            reference.stats.current_energy, rel=1e-9
        )
    assert torch.equal(baseline.indices, reference.indices)


@pytest.mark.parametrize("move_set", grouped.MOVE_SETS)
def test_incremental_energy_stays_exact_through_a_sweep(move_set):
    """The running energy must track the true objective phase by phase."""
    energy = _energy(31, 33, kernels=(3, 7, 15))
    indices = _indices(31, 33)
    annealer = _annealer(energy, indices, move_set, sweeps=1, seed=2)
    for _ in range(annealer.phase_count):
        annealer.run_phase()
        if annealer.stats.sweep >= 1:
            break
        exact = energy.full_energy(annealer.indices)
        assert float(annealer._current_energy) == pytest.approx(exact, rel=1e-4), (
            move_set,
            annealer.stats.phase_index,
        )


@pytest.mark.parametrize("move_set", grouped.MOVE_SETS)
def test_grouped_variants_never_raise_the_energy(move_set):
    """Greedy grouped moves must be monotone, like the baseline."""
    energy = _energy(31, 33, kernels=(3, 7, 15))
    indices = _indices(31, 33)
    start = energy.full_energy(indices)
    annealer = _annealer(energy, indices, move_set, sweeps=3, seed=4)
    while not annealer.finished():
        annealer.run_sweep()
    assert energy.full_energy(annealer.indices) <= start + 1e-4


def test_transpose_swap_preserves_the_ink_histogram():
    """A transpose permutes inks, so the global histogram is invariant."""
    energy = _energy(31, 33, kernels=(3, 7, 15))
    indices = _indices(31, 33)
    before = torch.bincount(indices.reshape(-1), minlength=NUM_COLOURS)
    annealer = _annealer(energy, indices, grouped.QUAD_TRANSPOSE, sweeps=3, seed=6)
    while not annealer.finished():
        annealer.run_sweep()
    after = torch.bincount(annealer.indices.reshape(-1), minlength=NUM_COLOURS)
    assert torch.equal(before, after)


def test_random_move_set_can_change_the_histogram():
    """The random rule is not histogram preserving, by construction."""
    energy = _energy(31, 33, kernels=(3, 7, 15))
    indices = _indices(31, 33)
    before = torch.bincount(indices.reshape(-1), minlength=NUM_COLOURS)
    annealer = _annealer(energy, indices, grouped.QUAD_RANDOM, sweeps=3, seed=6)
    while not annealer.finished():
        annealer.run_sweep()
    after = torch.bincount(annealer.indices.reshape(-1), minlength=NUM_COLOURS)
    assert not torch.equal(before, after)


def test_joint_moves_reach_where_single_moves_cannot():
    """The mechanism the feature exists for, measured directly.

    Greedy single-pixel coordinate descent can only take a move that is downhill
    on its own. A group is scored jointly, so it can be downhill as a whole even
    when no member is downhill alone -- which is how a grouped move set gets past
    the discrete local minimum a single-pixel move set freezes at.

    This is asserted as a mechanism rather than as an energy win, because whether
    grouped descent reaches a *lower* energy is target dependent: on a smooth
    synthetic target it does not, while on a real photograph it does.
    """
    energy = _energy(51, 53, kernels=(3, 7, 15))
    indices = _indices(51, 53)
    padded = energy.pad_residual(energy.initial_residual(indices))
    layout = grouped.LAYOUTS["quad"]
    pitch = grouped.pitch_for(energy, grouped.QUAD_TRANSPOSE)
    generator = torch.Generator().manual_seed(11)

    joint_only = 0
    total = 0
    for a, b in energy.phases():
        rows, cols = energy.grouped_phase_coords(pitch, a, b, layout)
        if rows.numel() == 0 or cols.numel() == 0:
            continue
        groups = rows.numel() * cols.numel()
        member_rows, member_cols, current = _member_grid(indices, rows, cols, layout)
        proposed = grouped.propose_group(current, grouped.QUAD_TRANSPOSE, generator)
        joint = grouped.joint_group_delta(
            energy,
            indices,
            rows,
            cols,
            pitch,
            proposed.reshape(len(layout), rows.numel(), cols.numel()),
            padded,
            layout,
        )
        # The same moves scored independently, as the single-pixel path would.
        singles = torch.zeros(groups)
        for member in range(len(layout)):
            singles += energy.delta_for_changes(
                indices,
                member_rows[member],
                member_cols[member],
                proposed[member],
                energy.initial_residual(indices),
                residual=True,
            )
        total += groups
        joint_only += int(((joint < 0) & (singles >= 0)).sum())

    assert total > 0
    # A substantial fraction, not a handful of ties: this is the common case.
    assert joint_only > total * 0.1


def test_metropolis_move_set_accepts_uphill_moves():
    """With a high temperature the grouped move set accepts uphill moves."""
    energy = _energy(31, 33, kernels=(3, 7, 15))
    indices = _indices(31, 33)
    settings = anneal.AnnealSettings(
        kernel_sizes=(3, 7, 15),
        greedy=False,
        move_set=grouped.QUAD_RANDOM,
    )
    annealer = anneal.Annealer(
        energy, settings, indices=indices, seed=8, sweeps=1, temperature=1e3
    )
    while not annealer.finished():
        annealer.run_sweep()
    assert annealer.stats.accepted_uphill > 0


def test_oriented_move_set_uses_more_than_one_orientation():
    """An oriented move set must actually vary its group orientation."""
    energy = _energy(31, 33, kernels=(3, 7, 15))
    indices = _indices(31, 33)
    annealer = _annealer(
        energy, indices, grouped.QUAD_ORIENTED_RANDOM, sweeps=2, seed=3
    )
    seen = set()
    for _ in range(annealer.phase_count * 2):
        annealer.run_phase()
        seen.add(annealer.members)
    assert len(seen) > 1


def test_phase_count_follows_the_lattice():
    """A grouped move set needs a wider lattice, so its phase count differs."""
    energy = _energy(41, 43, kernels=(3, 7, 15))
    indices = _indices(41, 43)
    single = _annealer(energy, indices, grouped.SINGLE, sweeps=1)
    quad = _annealer(energy, indices, grouped.QUAD_SWAP, sweeps=1)
    assert single.phase_count == energy.window**2
    assert quad.phase_count == (energy.window + 1) ** 2


# ---------------------------------------------------------------------------
# CLI and resume
# ---------------------------------------------------------------------------
def test_move_set_cli_flag_parses():
    parser = anneal.build_parser()
    args = parser.parse_args(["in.png", "--move-set", grouped.QUAD_TRANSPOSE])
    assert args.move_set == grouped.QUAD_TRANSPOSE
    assert parser.parse_args(["in.png"]).move_set is None


def test_move_set_resolves_from_cli_and_state():
    parser = anneal.build_parser()
    args = parser.parse_args(["in.png", "--move-set", grouped.PAIR_SWAP])
    settings, _, _, _ = anneal.resolve_settings(args, None)
    assert settings.move_set == grouped.PAIR_SWAP

    # The state supplies the value when the flag is absent.
    resumed = anneal.build_parser().parse_args(["in.png"])
    settings, _, _, _ = anneal.resolve_settings(
        resumed, {"settings": {"move_set": grouped.QUAD_RANDOM}}
    )
    assert settings.move_set == grouped.QUAD_RANDOM


def test_move_set_is_part_of_the_objective_for_resume():
    """A state saved for one move set must not silently resume a different one.

    The move set changes the phase lattice, and so the schedule, so a mismatch
    is a different optimisation rather than a continuation.
    """
    settings = anneal.AnnealSettings(move_set=grouped.QUAD_SWAP).as_dict()
    assert settings["move_set"] == grouped.QUAD_SWAP
    state = {
        "version": anneal.STATE_VERSION,
        "gamut_map_version": anneal.GAMUT_MAP_VERSION,
        "palette_hash": anneal.palette_hash(),
        "settings": settings,
    }
    with pytest.raises(ValueError, match="state settings do not match"):
        anneal.validate_state(
            state, settings=anneal.AnnealSettings(move_set=grouped.SINGLE).as_dict()
        )
    anneal.validate_state(state, settings=settings)


def test_state_round_trips_a_grouped_move_set():
    """A grouped run must serialize its phase order on its own lattice."""
    energy = _energy(31, 33, kernels=(3, 7, 15))
    indices = _indices(31, 33)
    annealer = _annealer(energy, indices, grouped.QUAD_SWAP, sweeps=2, seed=1)
    annealer.run_sweep()
    state = annealer.state(
        source_path="in.png",
        source_hash="deadbeef",
        shape=(31, 33),
        settings=annealer.settings.as_dict(),
    )
    assert len(state["phase_order"]) == annealer.phase_count
    assert int(state["phase_order"].max()) == annealer.pitch**2 - 1


def test_baseline_state_still_validates_against_defaults():
    """A state saved before `move_set` existed must resume as `single`."""
    stored = {
        key: value
        for key, value in anneal.AnnealSettings().as_dict().items()
        if key != "move_set"
    }
    state = {
        "version": anneal.STATE_VERSION,
        "gamut_map_version": anneal.GAMUT_MAP_VERSION,
        "palette_hash": anneal.palette_hash(),
        "settings": stored,
    }
    anneal.validate_state(state, settings=anneal.AnnealSettings().as_dict())
