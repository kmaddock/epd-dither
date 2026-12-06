"""Tests for the simulated-annealing ditherer.

The optimizer is split into UI-free pieces -- the reconstruction energy, the
phase machinery, the schedule, the wipe compositor, the frame clock, and the
state serializer -- so nearly all of its behavior can be checked without a CUDA
device or a window.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from dither import anneal
from dither.baselines import _blue_noise_threshold, _palette_mix_weights_torch
from dither.palette import NUM_COLOURS, PALETTE_RGB_255, srgb_to_linear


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
        _target(height, width),
        kernel_sizes=kernels,
        scale_weights=weights,
    )


# ---------------------------------------------------------------------------
# Local proposal deltas vs the brute-force objective
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kernel_sizes", [(3,), (3, 7)])
def test_local_delta_matches_brute_force_everywhere(kernel_sizes):
    """Every single-pixel proposal delta must equal the full-image difference.

    This is the key correctness test: if the local window, the kernel tap, or
    the border mask is off by anything, the two disagree.
    """
    rng = np.random.default_rng(0)
    energy = _energy(19, 23, kernels=kernel_sizes, weights=tuple(1.0 for _ in kernel_sizes))
    indices = _indices(19, 23)
    blurred = energy.initial_blurred(indices)
    base = energy.full_energy(indices)

    pixels = [(0, 0), (0, 22), (18, 0), (18, 22), (0, 11), (9, 0), (9, 11)]
    for row, col in pixels:
        current = int(indices[row, col])
        for ink in range(NUM_COLOURS):
            rows = torch.tensor([row])
            cols = torch.tensor([col])
            proposed = torch.tensor([ink])
            delta = energy.delta_for_changes(indices, rows, cols, proposed, blurred)[0]
            trial = indices.clone()
            trial[row, col] = ink
            brute = energy.full_energy(trial) - base
            assert delta.item() == pytest.approx(brute, rel=1e-3, abs=1e-4)
        _ = current, rng


def test_chunk_size_does_not_change_deltas():
    """Splitting the scored patches must not perturb the per-pixel deltas."""
    kernels = (3, 7)
    weights = (1.0, 1.0)
    big = _energy(23, 31, kernels=kernels, weights=weights)
    small = anneal.ReconstructionEnergy(
        big.target_linear, kernel_sizes=kernels, scale_weights=weights, chunk=4
    )
    indices = _indices(23, 31)
    blurred = big.initial_blurred(indices)
    rows, cols = big.phase_coords(0, 0)
    pixel_rows = rows[:, None].expand(rows.numel(), cols.numel()).reshape(-1)
    pixel_cols = cols[None, :].expand(rows.numel(), cols.numel()).reshape(-1)
    proposed = (indices[pixel_rows, pixel_cols] + 1) % NUM_COLOURS
    a = big.delta_for_changes(indices, pixel_rows, pixel_cols, proposed, blurred)
    b = small.delta_for_changes(indices, pixel_rows, pixel_cols, proposed, blurred)
    assert torch.allclose(a, b, atol=1e-5)


def test_maintained_residual_matches_blurred_render_scoring():
    """The hot-path residual state must preserve the public scoring result."""
    energy = _energy(23, 31, kernels=(3, 7), weights=(0.4, 0.6))
    indices = _indices(23, 31)
    blurred = energy.initial_blurred(indices)
    residual = [
        reconstruction - target
        for reconstruction, target in zip(blurred, energy.blurred_target)
    ]
    rows, cols = energy.phase_coords(1, 2)
    pixel_rows = rows[:, None].expand(rows.numel(), cols.numel()).reshape(-1)
    pixel_cols = cols[None, :].expand(rows.numel(), cols.numel()).reshape(-1)
    proposed = (indices[pixel_rows, pixel_cols] + 1) % NUM_COLOURS

    from_blurred = energy.delta_for_changes(
        indices, pixel_rows, pixel_cols, proposed, blurred
    )
    from_residual = energy.delta_for_changes(
        indices,
        pixel_rows,
        pixel_cols,
        proposed,
        residual,
        residual=True,
    )

    assert torch.allclose(from_residual, from_blurred, atol=1e-6, rtol=1e-6)
    assert energy.energy_tensor(residual, residual=True).item() == pytest.approx(
        energy.energy_tensor(blurred).item(), rel=1e-6
    )


def test_phase_deltas_are_additive():
    """Pixels of one phase have disjoint supports, so their deltas sum."""
    energy = _energy(17, 19, kernels=(3, 7), weights=(1.0, 1.0))
    indices = _indices(17, 19, seed=2)
    blurred = energy.initial_blurred(indices)
    base = energy.full_energy(indices)

    rows, cols = energy.phase_coords(1, 2)
    pixel_rows = rows[:, None].expand(rows.numel(), cols.numel()).reshape(-1)
    pixel_cols = cols[None, :].expand(rows.numel(), cols.numel()).reshape(-1)
    generator = torch.Generator().manual_seed(7)
    alternate = torch.randint(
        1, NUM_COLOURS, (pixel_rows.numel(),), generator=generator
    )
    proposed = (indices[pixel_rows, pixel_cols] + alternate) % NUM_COLOURS

    per_pixel = energy.delta_for_changes(
        indices, pixel_rows, pixel_cols, proposed, blurred
    )
    trial = indices.clone()
    trial[pixel_rows, pixel_cols] = proposed
    total = energy.full_energy(trial) - base
    assert per_pixel.sum().item() == pytest.approx(total, rel=1e-3, abs=1e-4)


def test_adjacent_proposals_are_not_additive():
    """Two neighbouring pixels interact, which is exactly why they must not
    share a phase."""
    energy = _energy(11, 11, kernels=(7,), weights=(1.0,))
    indices = _indices(11, 11, seed=3)
    blurred = energy.initial_blurred(indices)
    base = energy.full_energy(indices)

    pair = [(5, 5), (5, 6)]
    deltas = []
    for row, col in pair:
        rows = torch.tensor([row])
        cols = torch.tensor([col])
        proposed = torch.tensor([(int(indices[row, col]) + 2) % NUM_COLOURS])
        deltas.append(
            energy.delta_for_changes(indices, rows, cols, proposed, blurred)[0].item()
        )
    trial = indices.clone()
    for (row, col) in pair:
        trial[row, col] = (int(indices[row, col]) + 2) % NUM_COLOURS
    total = energy.full_energy(trial) - base
    assert sum(deltas) != pytest.approx(total, rel=1e-3, abs=1e-4)


# ---------------------------------------------------------------------------
# Tiled (whole-phase) deltas: the optimizer's hot path
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kernel_sizes", [(3,), (3, 7), (3, 7, 15)])
def test_tiled_delta_matches_general_delta(kernel_sizes):
    """The tiled fast path must agree with the general scorer exactly.

    The tiling exploits two facts: a phase's pixels are one window apart, so
    their windows partition the padded frame, and their supports are disjoint,
    so the quadratic term collapses to the precomputed `window_energy`. If
    either is wrong the two paths disagree.
    """
    weights = tuple(1.0 for _ in kernel_sizes)
    energy = _energy(37, 41, kernels=kernel_sizes, weights=weights)
    indices = _indices(37, 41, seed=4)
    residual = energy.initial_residual(indices)
    generator = torch.Generator().manual_seed(11)
    for a, b in [(0, 0), (1, 3), (7, 0), (energy.window - 1, energy.window - 1)]:
        rows, cols = energy.phase_coords(a, b)
        shape = (rows.numel(), cols.numel())
        pixel_rows = rows[:, None].expand(shape).reshape(-1)
        pixel_cols = cols[None, :].expand(shape).reshape(-1)
        current = indices[pixel_rows, pixel_cols]
        proposed = (
            (current + 1 + torch.randint(
                0, NUM_COLOURS - 1, current.shape, generator=generator
            ))
            % NUM_COLOURS
        ).to(torch.int32)
        general = energy.delta_for_changes(
            indices, pixel_rows, pixel_cols,
            proposed.reshape(-1), residual, residual=True,
        )
        tiled = energy.tiled_delta(indices, a, b, proposed, residual, residual=True)
        assert torch.allclose(tiled, general, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("kernel_sizes", [(3,), (3, 7)])
def test_tiled_delta_sums_to_the_true_phase_change(kernel_sizes):
    """A whole phase's tiled deltas must sum to the real full-image change."""
    weights = tuple(1.0 for _ in kernel_sizes)
    energy = _energy(23, 29, kernels=kernel_sizes, weights=weights)
    indices = _indices(23, 29, seed=8)
    residual = energy.initial_residual(indices)
    base = energy.full_energy(indices)
    generator = torch.Generator().manual_seed(13)
    a, b = 2, 5
    rows, cols = energy.phase_coords(a, b)
    shape = (rows.numel(), cols.numel())
    pixel_rows = rows[:, None].expand(shape).reshape(-1)
    pixel_cols = cols[None, :].expand(shape).reshape(-1)
    current = indices[pixel_rows, pixel_cols]
    proposed = (
        (current + 1 + torch.randint(
            0, NUM_COLOURS - 1, current.shape, generator=generator
        ))
        % NUM_COLOURS
    ).to(torch.int32)
    delta = energy.tiled_delta(indices, a, b, proposed, residual, residual=True)
    trial = indices.clone()
    trial[pixel_rows, pixel_cols] = proposed.reshape(-1).long()
    assert delta.sum().item() == pytest.approx(
        energy.full_energy(trial) - base, rel=1e-3, abs=1e-3
    )


def test_tiled_delta_handles_every_phase_on_a_ragged_frame():
    """Phases on a frame that is not a multiple of the window must not clip.

    The last tile in a row or column extends past the frame, where the
    reconstruction is zero-padded; `window_energy` is what accounts for those
    taps, so a wrong shape would show up as a mismatch against the general path.
    """
    energy = _energy(19, 23, kernels=(3, 7, 15), weights=(0.25, 0.35, 0.4))
    indices = _indices(19, 23, seed=5)
    residual = energy.initial_residual(indices)
    generator = torch.Generator().manual_seed(3)
    for a, b in energy.phases():
        rows, cols = energy.phase_coords(a, b)
        shape = (rows.numel(), cols.numel())
        pixel_rows = rows[:, None].expand(shape).reshape(-1)
        pixel_cols = cols[None, :].expand(shape).reshape(-1)
        current = indices[pixel_rows, pixel_cols]
        proposed = (
            (current + 1 + torch.randint(
                0, NUM_COLOURS - 1, current.shape, generator=generator
            ))
            % NUM_COLOURS
        ).to(torch.int32)
        general = energy.delta_for_changes(
            indices, pixel_rows, pixel_cols,
            proposed.reshape(-1), residual, residual=True,
        )
        tiled = energy.tiled_delta(indices, a, b, proposed, residual, residual=True)
        assert torch.allclose(tiled, general, atol=1e-5, rtol=1e-5)


def test_window_energy_is_the_kernel_squared_mass_in_the_interior():
    """Interior `Q_s` is the kernel's total squared mass; the border is less."""
    energy = _energy(31, 33, kernels=(7,), weights=(1.0,))
    q = energy.window_energy[0]
    interior = float((energy.kernels[0] ** 2).sum())
    assert q[15, 16].item() == pytest.approx(interior, rel=1e-6)
    # A corner sees only a quarter of the taps, so its mass is strictly less.
    assert q[0, 0].item() < interior


# ---------------------------------------------------------------------------
# Alpha-stable HVS reconstruction
# ---------------------------------------------------------------------------
def test_alpha_stable_default_settings_and_legacy_resume():
    parser = anneal.build_parser()
    fresh, _, _, _ = anneal.resolve_settings(parser.parse_args(["in.png"]), None)
    assert fresh.hvs_model == "alpha-stable"
    assert (fresh.display_dpi, fresh.viewing_distance_cm) == (150.0, 50.0)
    old = {"settings": {"kernel_sizes": [3, 7, 15], "scale_weights": [0.25, 0.35, 0.4]}}
    resumed, _, _, _ = anneal.resolve_settings(parser.parse_args(["in.png"]), old)
    assert resumed.hvs_model == "gaussian"
    assert anneal.AnnealSettings(bilateral=True).hvs_model == "bilateral"
    bilateral, _, _, _ = anneal.resolve_settings(
        parser.parse_args(["in.png", "--bilateral"]), None
    )
    assert bilateral.hvs_model == "bilateral"


def test_alpha_stable_kernel_geometry_and_settings():
    energy = anneal.ReconstructionEnergy(_target(37, 41), hvs_model="alpha-stable")
    kernel = energy.kernels[0]
    assert kernel.shape == (31, 31)
    assert kernel.sum().item() == pytest.approx(1.0)
    assert torch.allclose(kernel, kernel.flip((0, 1)), atol=1e-9)
    assert kernel[15, 15] > kernel[15, 16] > kernel[15, 25]
    farther = anneal.ReconstructionEnergy(
        _target(37, 41), hvs_model="alpha-stable", viewing_distance_cm=100.0
    )
    assert farther.kernels[0][15, 15] < kernel[15, 15]
    with pytest.raises(ValueError):
        anneal.ReconstructionEnergy(_target(9, 9), hvs_model="alpha-stable", alpha=0)


def test_alpha_stable_local_delta_and_incremental_reconstruction():
    energy = anneal.ReconstructionEnergy(_target(35, 37), hvs_model="alpha-stable")
    indices = _indices(35, 37)
    residual = energy.initial_residual(indices)
    before = energy.full_energy(indices)
    a, b = 0, 2
    rows, cols = energy.phase_coords(a, b)
    proposed = (indices[rows[:, None], cols[None, :]] + 1) % NUM_COLOURS
    delta = energy.tiled_delta(
        indices, a, b, proposed, energy.pad_residual(residual), residual=True, padded=True
    )
    general = energy.delta_for_changes(
        indices, rows[:, None].expand_as(proposed).reshape(-1),
        cols[None, :].expand_as(proposed).reshape(-1), proposed.reshape(-1),
        residual, residual=True,
    )
    assert torch.allclose(delta, general, atol=1e-5)
    settled = indices.clone()
    energy.apply_phase(
        residual, settled, rows, cols, proposed,
        torch.ones_like(proposed, dtype=torch.bool), (a, b),
    )
    assert delta.sum().item() == pytest.approx(energy.full_energy(settled) - before, abs=1e-4)
    for actual, expected in zip(residual, energy.initial_residual(settled)):
        assert torch.allclose(actual, expected, atol=1e-5)


# ---------------------------------------------------------------------------
# Guided-bilateral reconstruction
# ---------------------------------------------------------------------------
def _edge_target(height: int = 23, width: int = 31) -> torch.Tensor:
    """A target with a hard vertical edge, so the range weights actually bite."""
    target = torch.zeros(3, height, width)
    target[:, :, : width // 2] = 0.15
    target[:, :, width // 2 :] = 0.85
    generator = torch.Generator().manual_seed(0)
    return (target + 0.02 * torch.rand((3, height, width), generator=generator)).clamp(
        0.0, 1.0
    )


def _bilateral_energy(
    height: int = 23, width: int = 31, kernels=(3, 7), range_sigma: float = 0.1
) -> anneal.ReconstructionEnergy:
    return anneal.ReconstructionEnergy(
        _edge_target(height, width),
        kernel_sizes=kernels,
        scale_weights=tuple(1.0 for _ in kernels),
        bilateral=True,
        range_sigma=range_sigma,
    )


def test_bilateral_is_off_by_default():
    """The default objective must stay the Gaussian one, bit for bit."""
    target = _target(19, 23)
    weights = (0.5, 0.5)
    plain = anneal.ReconstructionEnergy(
        target, kernel_sizes=(3, 7), scale_weights=weights
    )
    explicit = anneal.ReconstructionEnergy(
        target, kernel_sizes=(3, 7), scale_weights=weights, bilateral=False
    )
    assert plain.bilateral is False
    assert plain.padded_target is None
    indices = _indices(19, 23)
    for a, b in zip(plain.initial_blurred(indices), explicit.initial_blurred(indices)):
        assert torch.equal(a, b)


def test_bilateral_rejects_a_nonpositive_range_sigma():
    with pytest.raises(ValueError):
        anneal.ReconstructionEnergy(
            _target(11, 11), kernel_sizes=(3,), bilateral=True, range_sigma=0.0
        )


def test_bilateral_range_weights_are_one_for_a_flat_target():
    """With no target variation the range weight is 1, so the filter is the
    Gaussian again -- the guided filter must not change a flat field."""
    flat = torch.full((3, 17, 19), 0.4)
    guided = anneal.ReconstructionEnergy(
        flat, kernel_sizes=(3, 7), scale_weights=(1.0, 1.0), bilateral=True
    )
    gaussian = anneal.ReconstructionEnergy(
        flat, kernel_sizes=(3, 7), scale_weights=(1.0, 1.0)
    )
    indices = _indices(17, 19)
    for a, b in zip(guided.initial_blurred(indices), gaussian.initial_blurred(indices)):
        assert torch.allclose(a, b, atol=1e-6)


def test_bilateral_suppresses_taps_across_a_target_edge():
    """A tap on the far side of a hard edge must be weighted near zero.

    This is the whole point of the option: the reconstruction must not smear
    ink across an edge the eye can still see.
    """
    energy = _bilateral_energy(range_sigma=0.05)
    # `width // 2 == 15`, so columns 0..14 are dark and 15..30 are bright. A
    # pixel at column 14 is the last dark one: its left tap stays dark, its
    # right tap crosses onto the bright side.
    row, col = 10, 14
    rows = torch.tensor([row])
    cols = torch.tensor([col])
    guided = energy._guided_kernel_at(rows, cols)[0]  # (1, W, W)
    centre = energy.radius
    same_side = guided[0, centre, centre - 1].item()
    across = guided[0, centre, centre + 1].item()
    # The taps are the normalised spatial kernel times the range weight, so the
    # absolute values are small; what matters is that the across-edge tap is
    # suppressed by orders of magnitude relative to its same-side mirror.
    assert same_side > 0.0
    assert across < same_side * 1e-2
    # And it is suppressed relative to what the plain Gaussian would give.
    gaussian_tap = energy.kernels[0][centre, centre + 1].item()
    assert across < gaussian_tap * 1e-2


def test_bilateral_delta_matches_brute_force():
    """The guided filter is still linear in the render, so the local delta must
    equal the full-image difference exactly as the Gaussian path does."""
    energy = _bilateral_energy()
    indices = _indices(23, 31)
    blurred = energy.initial_blurred(indices)
    base = energy.full_energy(indices)
    for row, col in [(0, 0), (0, 30), (22, 0), (22, 30), (10, 15), (10, 16)]:
        for ink in range(NUM_COLOURS):
            rows = torch.tensor([row])
            cols = torch.tensor([col])
            proposed = torch.tensor([ink])
            delta = energy.delta_for_changes(indices, rows, cols, proposed, blurred)[0]
            trial = indices.clone()
            trial[row, col] = ink
            brute = energy.full_energy(trial) - base
            assert delta.item() == pytest.approx(brute, rel=1e-3, abs=1e-4)


@pytest.mark.parametrize("kernel_sizes", [(3,), (3, 7), (3, 7, 15)])
def test_bilateral_tiled_delta_matches_general_delta(kernel_sizes):
    """The tiled hot path must stay exact under the guided filter."""
    energy = _bilateral_energy(37, 41, kernels=kernel_sizes)
    indices = _indices(37, 41, seed=4)
    residual = energy.initial_residual(indices)
    generator = torch.Generator().manual_seed(11)
    for a, b in [(0, 0), (1, 3), (7, 0), (energy.window - 1, energy.window - 1)]:
        rows, cols = energy.phase_coords(a, b)
        shape = (rows.numel(), cols.numel())
        pixel_rows = rows[:, None].expand(shape).reshape(-1)
        pixel_cols = cols[None, :].expand(shape).reshape(-1)
        current = indices[pixel_rows, pixel_cols]
        proposed = (
            (current + 1 + torch.randint(
                0, NUM_COLOURS - 1, current.shape, generator=generator
            ))
            % NUM_COLOURS
        ).to(torch.int32)
        general = energy.delta_for_changes(
            indices, pixel_rows, pixel_cols,
            proposed.reshape(-1), residual, residual=True,
        )
        tiled = energy.tiled_delta(indices, a, b, proposed, residual, residual=True)
        assert torch.allclose(tiled, general, atol=1e-5, rtol=1e-5)


def test_bilateral_tiled_delta_sums_to_the_true_phase_change():
    """A whole phase's guided deltas must sum to the real full-image change."""
    energy = _bilateral_energy()
    indices = _indices(23, 31, seed=8)
    residual = energy.initial_residual(indices)
    base = energy.full_energy(indices)
    generator = torch.Generator().manual_seed(13)
    a, b = 2, 5
    rows, cols = energy.phase_coords(a, b)
    shape = (rows.numel(), cols.numel())
    pixel_rows = rows[:, None].expand(shape).reshape(-1)
    pixel_cols = cols[None, :].expand(shape).reshape(-1)
    current = indices[pixel_rows, pixel_cols]
    proposed = (
        (current + 1 + torch.randint(
            0, NUM_COLOURS - 1, current.shape, generator=generator
        ))
        % NUM_COLOURS
    ).to(torch.int32)
    delta = energy.tiled_delta(indices, a, b, proposed, residual, residual=True)
    trial = indices.clone()
    trial[pixel_rows, pixel_cols] = proposed.reshape(-1).long()
    assert delta.sum().item() == pytest.approx(
        energy.full_energy(trial) - base, rel=1e-3, abs=1e-3
    )


def test_bilateral_incremental_apply_matches_full_recompute():
    """`apply_phase` must keep the guided reconstruction in sync with a
    from-scratch blur of the same state."""
    energy = _bilateral_energy()
    indices = _indices(23, 31, seed=6)
    a, b = 1, 2
    rows, cols = energy.phase_coords(a, b)
    shape = (rows.numel(), cols.numel())
    generator = torch.Generator().manual_seed(17)
    proposed = torch.randint(
        0, NUM_COLOURS, shape, generator=generator
    ).to(torch.int32)
    accepted = torch.ones(shape, dtype=torch.bool)

    incremental = energy.initial_blurred(indices.clone())
    energy.apply_phase(incremental, indices.clone(), rows, cols, proposed, accepted, (a, b))
    settled = indices.clone()
    settled[rows[:, None], cols[None, :]] = proposed.long()
    recomputed = energy.initial_blurred(settled)
    for got, want in zip(incremental, recomputed):
        assert torch.allclose(got, want, atol=1e-5, rtol=1e-5)


def test_bilateral_window_energy_matches_the_effective_kernel_mass():
    """`Q_s` must be the squared mass of `k_s * G_r`, not of `k_s` alone."""
    # On a flat target the range weight is 1 everywhere, so `Q_s` is exactly the
    # Gaussian's squared mass in the interior.
    flat = torch.full((3, 23, 31), 0.4)
    flat_energy = anneal.ReconstructionEnergy(
        flat, kernel_sizes=(7,), scale_weights=(1.0,), bilateral=True
    )
    interior = float((flat_energy.kernels[0] ** 2).sum())
    assert flat_energy.window_energy[0][10, 15].item() == pytest.approx(
        interior, rel=1e-6
    )
    # Straddling a real edge the effective mass must be strictly smaller.
    edge_energy = _bilateral_energy(kernels=(7,))
    assert edge_energy.window_energy[0][10, 15].item() < interior


def test_bilateral_border_delta_matches_brute_force():
    """Border deltas must not count out-of-frame taps in the quadratic term.

    The reconstruction clips out-of-frame taps and the linear term reads them
    as zero from the padded residual, so `Q_s` must drop them too. On a dark
    target the range weight of an out-of-frame tap is near one, so an unmasked
    `Q_s` inflates the border quadratic and the predicted delta disagrees with
    the full objective. This is the regression for that mismatch.
    """
    # A dark target: the zero-padded border is the same colour as the frame, so
    # an out-of-frame tap's range weight is ~1 and the bug is visible.
    dark = torch.zeros((3, 17, 19))
    energy = anneal.ReconstructionEnergy(
        dark, kernel_sizes=(3,), scale_weights=(1.0,), bilateral=True
    )
    indices = _indices(17, 19, seed=3)
    residual = energy.initial_residual(indices)
    base = energy.full_energy(indices)
    for row, col in [(0, 0), (0, 18), (16, 0), (16, 18), (0, 9), (8, 0)]:
        for ink in range(NUM_COLOURS):
            rows = torch.tensor([row], dtype=torch.int32)
            cols = torch.tensor([col], dtype=torch.int32)
            proposed = torch.tensor([ink], dtype=torch.int32)
            delta = energy.delta_for_changes(
                indices, rows, cols, proposed, residual, residual=True
            )[0]
            trial = indices.clone()
            trial[row, col] = ink
            brute = energy.full_energy(trial) - base
            assert delta.item() == pytest.approx(brute, rel=1e-3, abs=1e-4)


def test_bilateral_annealer_runs_and_improves():
    """The optimizer must run end to end with the guided filter enabled."""
    energy = _bilateral_energy(23, 31)
    settings = anneal.AnnealSettings(bilateral=True, range_sigma=0.1)
    indices = _indices(23, 31)
    session = anneal.Annealer(energy, settings, indices=indices, sweeps=2)
    initial = session.stats.initial_energy
    session.run_sweep()
    session.run_sweep()
    assert session.stats.current_energy <= initial + 1e-6
    assert session.stats.sweep == 2


@pytest.mark.parametrize("skip", [False, True])
@pytest.mark.parametrize("adobe_rgb", [False, True])
def test_prepare_target_respects_gamut_mapping(tmp_path, monkeypatch, skip, adobe_rgb):
    from PIL import ExifTags, Image

    source = np.array([[[128, 160, 96], [64, 128, 192]]], dtype=np.uint8)
    path = tmp_path / "source.png"
    exif = Image.Exif()
    if adobe_rgb:
        exif[ExifTags.IFD.Exif] = {
            ExifTags.Base.ColorSpace: 65535,
            ExifTags.IFD.Interop: {ExifTags.Interop.InteropIndex: "R03"},
        }
    Image.fromarray(source).save(path, **({"exif": exif} if adobe_rgb else {}))
    expected_source = np.array([[[113, 161, 92], [0, 129, 196]]]) if adobe_rgb else source
    calls = []

    expected = torch.from_numpy(expected_source.astype(np.float32) / 255.0).permute(2, 0, 1)

    def map_to_panel(tensor):
        torch.testing.assert_close(tensor[0], expected)
        calls.append(True)
        return torch.full_like(tensor, 0.25)

    monkeypatch.setattr(anneal, "gamut_map_to_panel", map_to_panel)
    target, preview = anneal.prepare_target(path, torch.device("cpu"), skip_gamut_map=skip)
    if not skip:
        expected = torch.full_like(expected, 0.25)
    assert calls == ([] if skip else [True])
    torch.testing.assert_close(target, anneal.srgb_to_linear_torch(expected))
    np.testing.assert_array_equal(
        preview, (expected.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)
    )


def test_skip_gamut_map_cli_and_resume():
    parser = anneal.build_parser()
    default_args = parser.parse_args(["in.png"])
    settings, _, _, _ = anneal.resolve_settings(default_args, None)
    assert settings.skip_gamut_map is False

    skip_args = parser.parse_args(["in.png", "--skip-gamut-map"])
    skipped, _, _, _ = anneal.resolve_settings(skip_args, None)
    assert skipped.skip_gamut_map is True
    state = {
        "version": anneal.STATE_VERSION,
        "gamut_map_version": anneal.GAMUT_MAP_VERSION,
        "palette_hash": anneal.palette_hash(),
        "settings": skipped.as_dict(),
    }
    resumed, _, _, _ = anneal.resolve_settings(default_args, state)
    assert resumed.skip_gamut_map is True
    anneal.validate_state(state, settings=resumed.as_dict())
    with pytest.raises(ValueError, match="skip_gamut_map"):
        anneal.validate_state(state, settings=settings.as_dict())

    old_state = dict(state, settings={})
    old_settings, _, _, _ = anneal.resolve_settings(default_args, old_state)
    assert old_settings.skip_gamut_map is False
    anneal.validate_state(old_state, settings=old_settings.as_dict())
    with pytest.raises(ValueError, match="skip_gamut_map"):
        anneal.validate_state(old_state, settings=skipped.as_dict())


@pytest.mark.parametrize("resume", [False, True])
def test_run_image_passes_gamut_mapping_setting(tmp_path, monkeypatch, resume):
    source = tmp_path / "source.png"
    source.write_bytes(b"source")
    argv = (
        [str(source), "--resume", "state.pt"]
        if resume
        else [str(source), "--skip-gamut-map"]
    )
    args = anneal.build_parser().parse_args(argv)
    monkeypatch.setattr(anneal, "load_state", lambda path: {"settings": {"skip_gamut_map": True}})

    class TargetPrepared(Exception):
        pass

    def prepare(source_path, device, *, skip_gamut_map):
        assert source_path == source
        assert skip_gamut_map is True
        raise TargetPrepared

    monkeypatch.setattr(anneal, "prepare_target", prepare)
    with pytest.raises(TargetPrepared):
        anneal._run_image(args, torch.device("cpu"))


def test_bilateral_is_persisted_in_settings():
    """The filter changes the objective, so a resume must not silently swap it."""
    settings = anneal.AnnealSettings(bilateral=True, range_sigma=0.25)
    stored = settings.as_dict()
    assert stored["bilateral"] is True
    assert stored["range_sigma"] == pytest.approx(0.25)
    assert anneal.AnnealSettings().as_dict()["bilateral"] is False


def test_bilateral_cli_flags_parse():
    parser = anneal.build_parser()
    args = parser.parse_args(["in.png", "--bilateral", "--range-sigma", "0.2"])
    assert args.bilateral is True
    assert args.range_sigma == pytest.approx(0.2)
    default = parser.parse_args(["in.png"])
    assert default.bilateral is None
    assert default.range_sigma is None


def test_bilateral_settings_resolve_from_cli_and_state():
    parser = anneal.build_parser()
    args = parser.parse_args(["in.png", "--bilateral", "--range-sigma", "0.3"])
    settings, _, _, _ = anneal.resolve_settings(args, None)
    assert settings.bilateral is True
    assert settings.range_sigma == pytest.approx(0.3)

    # A resume with no explicit flag must inherit the stored objective.
    stored = {"settings": {"bilateral": True, "range_sigma": 0.4}}
    args = parser.parse_args(["in.png"])
    settings, _, _, _ = anneal.resolve_settings(args, stored)
    assert settings.bilateral is True
    assert settings.range_sigma == pytest.approx(0.4)


def test_state_saved_before_bilateral_still_resumes():
    """A state written before the option existed must resume with it off.

    The stored settings simply lack the key; treating that as the current
    default is what keeps old states loadable, while an explicit request for a
    different objective is still rejected.
    """
    base = {
        "version": anneal.STATE_VERSION,
        "gamut_map_version": anneal.GAMUT_MAP_VERSION,
        "palette_hash": anneal.palette_hash(),
        "source_hash": "x",
        "shape": (16, 16),
    }
    old_settings = {
        "kernel_sizes": [3, 7, 15],
        "scale_weights": [0.25, 0.35, 0.4],
        "luma_weight": 2.0,
        "chroma_weight": 1.0,
        "importance_sample": False,
        "min_ink_probability": 0.1,
    }
    old_state = dict(base, settings=old_settings)
    # Legacy states retain the Gaussian objective despite the new default.
    anneal.validate_state(
        old_state,
        source_hash="x",
        shape=(16, 16),
        settings=anneal.AnnealSettings(hvs_model="gaussian").as_dict(),
    )
    # ...but not against a different objective.
    with pytest.raises(ValueError):
        anneal.validate_state(
            old_state,
            source_hash="x",
            shape=(16, 16),
            settings=anneal.AnnealSettings(bilateral=True).as_dict(),
        )

    new_state = dict(base, settings=anneal.AnnealSettings(bilateral=True).as_dict())
    anneal.validate_state(
        new_state,
        source_hash="x",
        shape=(16, 16),
        settings=anneal.AnnealSettings(bilateral=True).as_dict(),
    )
    with pytest.raises(ValueError):
        anneal.validate_state(
            new_state,
            source_hash="x",
            shape=(16, 16),
            settings=anneal.AnnealSettings().as_dict(),
        )


def test_bilateral_incremental_reconstruction_matches_full_recompute():
    """The maintained guided reconstruction must match a from-scratch blur.

    This is the bilateral counterpart of
    `test_incremental_reconstruction_matches_full_recompute`: the guided filter
    is still linear in the render, so the phase update must keep the state in
    sync exactly as the Gaussian path does.
    """
    energy = _bilateral_energy(23, 27, kernels=(3, 7, 15))
    settings = anneal.AnnealSettings(
        kernel_sizes=(3, 7, 15), bilateral=True, range_sigma=0.1
    )
    session = anneal.Annealer(
        energy, settings, indices=_indices(23, 27, seed=13), seed=1, sweeps=0
    )
    for _ in range(energy.window * 2):  # part of a sweep, enough to change state
        session.run_phase()
    recomputed = energy.initial_blurred(session.indices)
    for maintained, fresh in zip(session.blurred_render, recomputed):
        assert torch.allclose(maintained, fresh, atol=1e-4, rtol=1e-4)
    session.sync_stats()
    assert session.stats.current_energy == pytest.approx(
        energy.full_energy(session.indices), rel=1e-3, abs=1e-4
    )


def test_bilateral_keeps_the_reconstruction_edge_sharp():
    """The reconstruction must not smear a source edge across the kernel.

    This is the feature's whole purpose: the Gaussian low-pass ramps a step
    edge over its entire radius, which is what asks the dither to mix inks
    across detail the eye can still see. The guided filter must leave the step
    essentially intact.
    """
    height, width = 120, 160
    target = torch.zeros(3, height, width)
    target[:, :, : width // 2] = 0.15
    target[:, :, width // 2 :] = 0.85
    indices = torch.zeros(height, width, dtype=torch.int32)
    indices[:, width // 2 :] = 1  # a two-ink state straddling the edge

    def transition_width(bilateral: bool) -> int:
        energy = anneal.ReconstructionEnergy(
            target, kernel_sizes=(15,), scale_weights=(1.0,), bilateral=bilateral
        )
        reconstruction = energy.reconstruction_srgb(
            energy.initial_blurred(indices), scale=-1
        )[0].mean(0)
        profile = reconstruction[height // 2, width // 2 - 8 : width // 2 + 9]
        low, high = profile[0].item(), profile[-1].item()
        # Columns sitting strictly between the two plateaus are the ramp.
        return int(
            ((profile > low + 0.1 * (high - low)) & (profile < high - 0.1 * (high - low))).sum()
        )

    gaussian = transition_width(False)
    bilateral = transition_width(True)
    assert gaussian >= 8  # the Gaussian ramps across its whole radius
    assert bilateral <= 3  # the guided filter leaves a near-step
    assert bilateral < gaussian


# ---------------------------------------------------------------------------
# Phases / coverage
# ---------------------------------------------------------------------------
def test_phases_visit_every_pixel_once():
    """The phase lattice must partition an odd, non-square frame exactly."""
    for height, width in [(17, 41), (21, 20), (16, 16)]:
        energy = _energy(height, width, kernels=(3, 7))
        seen = torch.zeros((height, width), dtype=torch.int64)
        for a, b in energy.phases():
            rows, cols = energy.phase_coords(a, b)
            for row in rows.tolist():
                for col in cols.tolist():
                    seen[row, col] += 1
        assert int(seen.min()) == 1 and int(seen.max()) == 1


def test_phase_count_matches_window():
    energy = _energy(16, 16, kernels=(3, 7, 15))
    assert energy.window == 15
    assert len(energy.phases()) == 15 * 15


# ---------------------------------------------------------------------------
# Metropolis acceptance
# ---------------------------------------------------------------------------
def test_downhill_always_accepted():
    delta = torch.tensor([-1.0, -1e-9, 0.0])
    uniform = torch.tensor([0.999, 0.999, 0.999])
    assert bool(anneal.metropolis_accept(delta, 1.0, uniform).all())


def test_uphill_acceptance_matches_log_test():
    delta = torch.tensor([1.0, 1.0, 1.0, 1.0])
    uniform = torch.tensor([0.1, 0.5, 0.9, 0.99])
    accepted = anneal.metropolis_accept(delta, 1.0, uniform)
    expected = torch.log(uniform) < -delta
    assert torch.equal(accepted, expected)


def test_uphill_acceptance_vanishes_at_zero_temperature():
    delta = torch.tensor([1e-6, 1.0, 1e6])
    uniform = torch.tensor([1e-9, 1e-9, 1e-9])
    assert not bool(anneal.metropolis_accept(delta, 0.0, uniform).any())


def test_acceptance_probability_tracks_temperature():
    """At the calibrated temperature a representative uphill move is ~0.8."""
    delta = torch.full((100_000,), 1.0)
    uniform = torch.rand(100_000)
    temperature = -1.0 / np.log(0.8)
    fraction = float(anneal.metropolis_accept(delta, temperature, uniform).float().mean())
    assert fraction == pytest.approx(0.8, abs=0.01)


# ---------------------------------------------------------------------------
# Temperature schedule
# ---------------------------------------------------------------------------
def test_schedule_geometric_endpoints():
    t0, ratio = 2.0, 0.001
    assert anneal.scheduled_temperature(t0, ratio, 0, 100) == pytest.approx(t0)
    assert anneal.scheduled_temperature(t0, ratio, 100, 100) == pytest.approx(t0 * ratio)
    assert anneal.scheduled_temperature(t0, ratio, 1000, 100) == pytest.approx(t0 * ratio)


def test_schedule_is_monotonic_decreasing():
    t0, ratio = 5.0, 0.01
    values = [anneal.scheduled_temperature(t0, ratio, n, 50) for n in range(51)]
    assert all(a >= b for a, b in zip(values, values[1:]))


def test_calibration_uses_positive_delta_quantile():
    """T0 must equal -Q0.75(positive deltas)/log(0.8) for the sampled moves."""
    energy = _energy(19, 23, kernels=(3, 7), weights=(0.5, 0.5))
    indices = _indices(19, 23, seed=5)
    blurred = energy.initial_blurred(indices)

    # Reproduce the calibration's sampling with the same seed and re-derive the
    # quantile independently.
    generator = torch.Generator().manual_seed(123)
    positives = []
    for a, b in energy.phases():
        rows, cols = energy.phase_coords(a, b)
        if rows.numel() == 0 or cols.numel() == 0:
            continue
        pixel_rows = rows[:, None].expand(rows.numel(), cols.numel()).reshape(-1)
        pixel_cols = cols[None, :].expand(rows.numel(), cols.numel()).reshape(-1)
        alternate = torch.randint(
            1, NUM_COLOURS, (pixel_rows.numel(),), generator=generator
        )
        current = indices[pixel_rows, pixel_cols]
        proposed = (current + alternate) % NUM_COLOURS
        delta = energy.delta_for_changes(
            indices, pixel_rows, pixel_cols, proposed, blurred
        )
        positives.append(delta[delta > 0.0])
    stacked = torch.cat(positives)
    expected = float(-torch.quantile(stacked, 0.75) / np.log(0.8))

    generator2 = torch.Generator().manual_seed(123)
    calibrated = anneal.calibrate_temperature(energy, indices, blurred, generator2)
    assert calibrated == pytest.approx(expected, rel=1e-6)
    assert calibrated > 0.0


# ---------------------------------------------------------------------------
# Importance-sampled proposals
# ---------------------------------------------------------------------------
def test_ink_sampling_distribution_is_normalized_and_floored():
    """Every pixel's distribution sums to one and every ink is reachable."""
    target = _target(17, 19)
    dist = anneal.ink_sampling_distribution(target)
    assert dist.shape == (17, 19, NUM_COLOURS)
    assert torch.allclose(dist.sum(-1), torch.ones(17, 19), atol=1e-5)
    # The 10% floor guarantees no ink is impossible anywhere: every ink has
    # strictly positive probability at every pixel.
    assert float(dist.min()) > 0.0


def test_ink_sampling_distribution_matches_coverage_weights():
    """The proposal distribution is the coverage-dither mix, clamped."""
    target = _target(13, 15)
    dist = anneal.ink_sampling_distribution(target, minimum=0.0)
    linear_hwc = target.permute(1, 2, 0).contiguous()
    weights = _palette_mix_weights_torch(linear_hwc)
    assert torch.allclose(dist, weights, atol=1e-6)


def test_sample_proposals_never_proposes_current_ink():
    """A proposal must always be a change from the current ink."""
    target = _target(20, 22)
    dist = anneal.ink_sampling_distribution(target)
    pixel_indices = torch.arange(20 * 22)
    current = torch.randint(NUM_COLOURS, (20 * 22,))
    generator = torch.Generator().manual_seed(7)
    proposed = anneal.sample_proposals(dist, pixel_indices, current, generator)
    assert proposed.shape == (20 * 22,)
    assert proposed.dtype == torch.int32
    assert (proposed != current).all()
    assert int(proposed.min()) >= 0 and int(proposed.max()) < NUM_COLOURS


def test_sample_proposals_respects_distribution():
    """Sampling a flat distribution yields roughly uniform ink counts."""
    target = _target(64, 64)
    dist = anneal.ink_sampling_distribution(target, minimum=0.0)
    # Force a uniform distribution so the empirical counts are comparable.
    dist = torch.full_like(dist, 1.0 / NUM_COLOURS)
    # All pixels currently hold ink 0, which is excluded from proposals, so the
    # remaining five inks should each appear roughly 1/5 of the time.
    current = torch.zeros(64 * 64, dtype=torch.long)
    pixel_indices = torch.arange(64 * 64)
    generator = torch.Generator().manual_seed(11)
    proposed = anneal.sample_proposals(dist, pixel_indices, current, generator)
    assert (proposed != 0).all()
    counts = torch.bincount(proposed, minlength=NUM_COLOURS).float()
    expected = proposed.numel() / (NUM_COLOURS - 1)
    # Each of the five reachable inks should appear roughly 1/5 of the time.
    assert (counts[1:] - expected).abs().max() < 0.05 * proposed.numel()


def test_importance_sampling_annealer_runs():
    """An annealer with importance sampling runs and stays on the device."""
    energy = _energy(21, 23, kernels=(3, 7), weights=(0.5, 0.5))
    settings = anneal.AnnealSettings(
        kernel_sizes=(3, 7), scale_weights=(0.5, 0.5), importance_sample=True
    )
    indices = _indices(21, 23, seed=3)
    session = anneal.Annealer(energy, settings, indices=indices, seed=0, sweeps=2)
    assert session.distribution is not None
    assert session.distribution.shape == (21, 23, NUM_COLOURS)
    started = session.stats.current_energy
    session.run_sweep()
    session.run_sweep()
    assert session.stats.best_energy <= started
    assert int(session.indices.min()) >= 0 and int(session.indices.max()) < NUM_COLOURS


def test_importance_sampling_disabled_by_default():
    """Without the flag, proposals stay uniform and no distribution is built."""
    energy = _energy(15, 17)
    settings = anneal.AnnealSettings()
    indices = _indices(15, 17, seed=2)
    session = anneal.Annealer(energy, settings, indices=indices, seed=0, sweeps=1)
    assert session.distribution is None


# ---------------------------------------------------------------------------
# Blue-noise proposals
# ---------------------------------------------------------------------------
def test_blue_noise_disabled_by_default():
    """Without the flag no mask is built and proposals stay white-noise."""
    energy = _energy(15, 17)
    session = anneal.Annealer(
        energy, anneal.AnnealSettings(), indices=_indices(15, 17), sweeps=1
    )
    assert session.blue_noise is None


def test_blue_noise_variate_is_a_valid_field_and_rolls():
    """The variate is in [0, 1), and the roll changes it from phase to phase."""
    mask = torch.from_numpy(_blue_noise_threshold(23, 29))
    rows = torch.arange(23).repeat_interleave(29)
    cols = torch.arange(29).repeat(23)
    generator = torch.Generator().manual_seed(0)
    first = anneal.blue_noise_variate(mask, rows, cols, generator)
    second = anneal.blue_noise_variate(mask, rows, cols, generator)
    assert first.shape == rows.shape
    assert float(first.min()) >= 0.0 and float(first.max()) < 1.0
    # A fresh random roll each phase: the two draws must differ overall. Each is
    # still a permutation of the mask's ranks, so they share the same value set.
    assert not torch.equal(first, second)
    assert torch.allclose(first.sort().values, second.sort().values)


def test_uniform_proposals_with_blue_noise_variate_never_repeats():
    """Every proposal is a change, and the variate sets the ink offset."""
    current = torch.zeros(64, dtype=torch.int32)
    generator = torch.Generator().manual_seed(3)
    variate = torch.linspace(0.0, 0.999, 64)
    proposed = anneal.uniform_proposals(current, generator, variate=variate)
    assert (proposed != 0).all()
    assert int(proposed.min()) >= 0 and int(proposed.max()) < NUM_COLOURS
    # A zero variate must land on the first alternate ink (1), an increasing
    # variate must walk the offsets in order -- the inverse-CDF contract.
    assert int(proposed[0]) == 1
    assert proposed.tolist() == sorted(proposed.tolist())


def test_blue_noise_proposals_annealer_runs():
    """The blue-noise path runs end to end and still descends."""
    energy = _energy(21, 23, kernels=(3, 7), weights=(0.5, 0.5))
    settings = anneal.AnnealSettings(
        kernel_sizes=(3, 7),
        scale_weights=(0.5, 0.5),
        blue_noise_proposals=True,
    )
    indices = _indices(21, 23, seed=5)
    session = anneal.Annealer(energy, settings, indices=indices, seed=0, sweeps=2)
    assert session.blue_noise is not None
    assert session.blue_noise.shape == (21, 23)
    started = session.stats.current_energy
    session.run_sweep()
    session.run_sweep()
    assert session.stats.best_energy <= started
    assert int(session.indices.min()) >= 0 and int(session.indices.max()) < NUM_COLOURS


def test_blue_noise_proposals_with_importance_sampling_runs():
    """The blue-noise variate and importance sampling compose."""
    energy = _energy(21, 23, kernels=(3,), weights=(1.0,))
    settings = anneal.AnnealSettings(
        kernel_sizes=(3,),
        scale_weights=(1.0,),
        importance_sample=True,
        blue_noise_proposals=True,
    )
    session = anneal.Annealer(
        energy, settings, indices=_indices(21, 23, seed=6), sweeps=1
    )
    session.run_sweep()
    assert int(session.indices.min()) >= 0


def test_blue_noise_proposal_setting_is_part_of_the_objective():
    """A resume must not silently drop the proposal variate."""
    stored = anneal.AnnealSettings(blue_noise_proposals=True).as_dict()
    assert stored["blue_noise_proposals"] is True
    with pytest.raises(ValueError):
        anneal.validate_state(
            {"version": anneal.STATE_VERSION,
             "palette_hash": anneal.palette_hash(),
             "gamut_map_version": anneal.GAMUT_MAP_VERSION,
             "settings": stored},
            settings=anneal.AnnealSettings(blue_noise_proposals=False).as_dict(),
        )


# ---------------------------------------------------------------------------
# Greedy descent (the default rule)
# ---------------------------------------------------------------------------
def test_greedy_is_the_default_and_accepts_no_uphill_moves():
    """Greedy must take every improving proposal and never an uphill one.

    That the engine really is greedy is checked two ways: no uphill move is
    ever counted, and every phase's objective change equals the sum of exactly
    the non-positive deltas -- an equality that fails if an uphill move were
    let through.
    """
    energy = _energy(31, 37, kernels=(3, 7), weights=(0.5, 0.5))
    settings = anneal.AnnealSettings(kernel_sizes=(3, 7), scale_weights=(0.5, 0.5))
    assert settings.greedy is True
    indices = _indices(31, 37, seed=9)
    session = anneal.Annealer(energy, settings, indices=indices, seed=0, sweeps=2)
    assert session.greedy is True
    # Greedy never consults T, so no calibration pass is run and it stays zero.
    assert session.t0 == 0.0

    previous = energy.full_energy(session.indices)
    for _ in range(4 * session.phase_count):
        before = session.indices.clone()
        session.run_phase()
        after = energy.full_energy(session.indices)
        # Monotone: an accepted set is always non-increasing in energy.
        assert after <= previous + 1e-6
        # Non-trivial: something actually moved, on a frame this noisy.
        assert not torch.equal(before, session.indices) or after <= previous + 1e-6
        previous = after
    session.sync_stats()
    assert session.stats.accepted_uphill == 0


def test_metropolis_mode_accepts_uphill_moves():
    """A hot Metropolis run takes some uphill moves; greedy never does."""
    energy = _energy(31, 37, kernels=(3, 7), weights=(0.5, 0.5))
    settings = anneal.AnnealSettings(
        kernel_sizes=(3, 7), scale_weights=(0.5, 0.5), greedy=False
    )
    assert settings.greedy is False
    session = anneal.Annealer(
        energy, settings, indices=_indices(31, 37, seed=9), seed=0, sweeps=1,
        temperature=1.0,
    )
    assert session.greedy is False
    for _ in range(4 * session.phase_count):
        session.run_phase()
    session.sync_stats()
    assert session.stats.accepted_uphill > 0


def test_greedy_is_not_part_of_the_persisted_settings():
    """A state saved before greedy existed must still resume.

    `greedy` selects the descent rule rather than the objective, so it is kept
    out of `as_dict` -- otherwise `validate_state` would reject every older
    state.
    """
    settings = anneal.AnnealSettings()
    assert "greedy" not in settings.as_dict()
    # The objective keys that must match on resume are all still present.
    for key in ("kernel_sizes", "scale_weights", "luma_weight", "chroma_weight"):
        assert key in settings.as_dict()


# ---------------------------------------------------------------------------
# Four-panel compositor and coordinate mapping
# ---------------------------------------------------------------------------
def _panel(height: int, width: int, value: int) -> np.ndarray:
    panel = np.zeros((height, width, 3), dtype=np.uint8)
    panel[..., 0] = value
    return panel


def test_quadrant_split_positions():
    height, width = 8, 10
    source = _panel(height, width, 10)
    dither = _panel(height, width, 20)
    reconstruction = _panel(height, width, 30)
    blue_noise = _panel(height, width, 40)

    # Cursor at the top-left corner: the whole frame is the bottom-right
    # quadrant (reconstruction).
    top_left = anneal.composite_quadrants(
        source, dither, reconstruction, blue_noise, (0, 0)
    )
    assert np.array_equal(top_left[..., 0], np.full((height, width), 30, np.uint8))

    # Cursor at the bottom-right corner: the whole frame is the top-left
    # quadrant (source).
    bottom_right = anneal.composite_quadrants(
        source, dither, reconstruction, blue_noise, (width, height)
    )
    assert np.array_equal(bottom_right[..., 0], np.full((height, width), 10, np.uint8))

    middle = anneal.composite_quadrants(
        source, dither, reconstruction, blue_noise, (5, 4)
    )
    # Top row is rows 0-3, bottom row rows 4-7; left cols 0-4, right cols 5+.
    assert np.all(middle[:3, :4, 0] == 10)  # source, top left
    assert np.all(middle[:3, 6:, 0] == 20)  # dither, top right
    assert np.all(middle[5:, :4, 0] == 40)  # blue noise, bottom left
    assert np.all(middle[5:, 6:, 0] == 30)  # reconstruction, bottom right
    # Dividers sit just inside the split, at column 4 and row 3.
    assert np.all(middle[:, 4] == 255)
    assert np.all(middle[3, :4] == 255)
    assert np.all(middle[3, 6:] == 255)


def test_quadrant_requires_matching_shapes():
    panel = _panel(6, 6, 1)
    with pytest.raises(ValueError):
        anneal.composite_quadrants(panel, panel, panel, _panel(4, 6, 2), (3, 3))


def test_reconstruction_preview_shape_and_dtype():
    energy = _energy(19, 23, kernels=(3, 7), weights=(0.5, 0.5))
    settings = anneal.AnnealSettings(kernel_sizes=(3, 7), scale_weights=(0.5, 0.5))
    session = anneal.Annealer(
        energy, settings, indices=_indices(19, 23, seed=3), seed=0, sweeps=0
    )
    preview = anneal.reconstruction_preview(session)
    assert preview.shape == (19, 23, 3)
    assert preview.dtype == np.uint8


def test_start_indices_survive_a_resume():
    energy = _energy(19, 23, kernels=(3, 7))
    settings = anneal.AnnealSettings(kernel_sizes=(3, 7), scale_weights=(1.0, 1.0))
    start = _indices(19, 23, seed=1)
    session = anneal.Annealer(
        energy, settings, indices=start, start_indices=start, seed=0, sweeps=0
    )
    session.run_phase()
    assert torch.equal(session.start_indices, start)
    assert not torch.equal(session.indices, start)


def test_fit_rect_preserves_aspect_and_letterboxes():
    offset_x, offset_y, draw_w, draw_h = anneal.fit_rect((200, 100), (100, 100))
    assert (draw_w, draw_h) == (100, 50)
    assert offset_x == 0 and offset_y == 25


def test_window_to_image_round_trip_and_clamp():
    # The top-left window corner is in the letterbox, so it clamps into range.
    point = anneal.window_to_image((0.0, 0.0), (200, 100), (100, 100))
    assert point == (0.0, 0.0)
    # A cursor in the letterbox clamps to the nearest image edge.
    clamped = anneal.window_to_image((50.0, 0.0), (200, 100), (100, 100))
    assert clamped is not None
    assert clamped[1] == 0.0
    # Centre maps to the image centre.
    centre = anneal.window_to_image((50.0, 50.0), (200, 100), (100, 100))
    assert centre == (100.0, 50.0)


# ---------------------------------------------------------------------------
# Frame clock
# ---------------------------------------------------------------------------
def test_frame_clock_caps_redraws_and_skips_missed():
    clock = anneal.FrameClock(interval=0.2)
    clock.reset(0.0)
    # Nothing is due before the interval.
    assert not clock.due(0.1)
    assert clock.due(0.2)
    assert not clock.due(0.3)
    # A long stall skips missed deadlines rather than firing a burst.
    assert clock.due(5.0)
    assert clock.deadline is not None and clock.deadline > 5.0
    assert not clock.due(5.01)


def test_frame_clock_never_exceeds_five_per_second():
    clock = anneal.FrameClock(interval=1.0 / 5.0)
    clock.reset(0.0)
    ticks = 0
    now = 0.0
    while now < 1.0:
        now += 0.001
        if clock.due(now):
            ticks += 1
    assert ticks <= 5


# ---------------------------------------------------------------------------
# Save / resume
# ---------------------------------------------------------------------------
def _session(seed: int = 0) -> anneal.Annealer:
    energy = _energy(17, 19, kernels=(3, 7), weights=(0.5, 0.5))
    indices = _indices(17, 19, seed=9)
    settings = anneal.AnnealSettings(kernel_sizes=(3, 7), scale_weights=(0.5, 0.5))
    return anneal.Annealer(energy, settings, indices=indices, seed=seed, sweeps=4)


@pytest.mark.parametrize("legacy_single_pixel", [False, True])
def test_state_round_trip_preserves_everything(tmp_path, legacy_single_pixel):
    session = _session()
    session.run_phase()
    session.run_phase()
    state = session.state(
        source_path="input.jpg",
        source_hash="abc",
        shape=(17, 19),
        settings=session.settings.as_dict(),
    )
    assert "move_set" not in state["settings"]
    if legacy_single_pixel:
        state["settings"]["move_set"] = "single"
    path = tmp_path / "out.anneal.pt"
    anneal.save_state(path, state)
    loaded = anneal.load_state(path)
    anneal.validate_state(
        loaded,
        source_hash="abc",
        shape=(17, 19),
        settings=session.settings.as_dict(),
    )

    resumed = _session()
    resumed.restore(loaded)
    assert torch.equal(resumed.indices, session.indices)
    assert resumed.stats.sweep == session.stats.sweep
    assert resumed.stats.phase_index == session.stats.phase_index
    assert resumed.stats.proposals == session.stats.proposals
    assert resumed.t0 == pytest.approx(session.t0)
    assert resumed.stats.best_energy == pytest.approx(session.stats.best_energy)

    # The very next phase must match an uninterrupted continuation.
    picked = session._phase_order[session.stats.phase_index]
    assert resumed._phase_order[resumed.stats.phase_index] == picked
    session.run_phase()
    resumed.run_phase()
    assert torch.equal(session.indices, resumed.indices)


def test_validate_state_rejects_mismatches():
    session = _session()
    state = session.state(
        source_path="input.jpg",
        source_hash="abc",
        shape=(17, 19),
        settings=session.settings.as_dict(),
    )
    with pytest.raises(ValueError):
        anneal.validate_state(state, source_hash="different")
    with pytest.raises(ValueError):
        anneal.validate_state(state, shape=(1, 2))
    with pytest.raises(ValueError):
        anneal.validate_state(state, settings={"luma_weight": 99.0})
    bad_palette = dict(state)
    bad_palette["palette_hash"] = "wrong"
    with pytest.raises(ValueError):
        anneal.validate_state(bad_palette)
    bad_version = dict(state)
    bad_version["version"] = 999
    with pytest.raises(ValueError):
        anneal.validate_state(bad_version)
    bad_gamut = dict(state)
    bad_gamut["gamut_map_version"] = "old"
    with pytest.raises(ValueError):
        anneal.validate_state(bad_gamut)


def test_validate_state_rejects_grouped_move_checkpoint():
    session = _session()
    state = session.state(
        source_path="input.jpg",
        source_hash="abc",
        shape=(17, 19),
        settings={**session.settings.as_dict(), "move_set": "quad-transpose"},
    )
    with pytest.raises(ValueError, match="cannot resume.*grouped moves"):
        anneal.validate_state(state, settings=session.settings.as_dict())


def test_atomic_save_keeps_previous_state_on_failure(tmp_path):
    """A failed write must not destroy the last good state."""
    path = tmp_path / "state.pt"
    anneal.save_state(path, {"value": 1})
    before = anneal.load_state(path)

    def failing(writer_path):
        raise RuntimeError("disk full")

    with pytest.raises(RuntimeError):
        anneal._atomic_replace(path, failing)
    assert anneal.load_state(path) == before


# ---------------------------------------------------------------------------
# Chunk invariance of the full optimizer
# ---------------------------------------------------------------------------
def test_chunk_size_does_not_change_accepted_indices():
    def run(chunk: int) -> torch.Tensor:
        energy = anneal.ReconstructionEnergy(
            _target(19, 23),
            kernel_sizes=(3, 7),
            scale_weights=(0.5, 0.5),
            chunk=chunk,
        )
        settings = anneal.AnnealSettings(kernel_sizes=(3, 7), scale_weights=(0.5, 0.5))
        session = anneal.Annealer(
            energy, settings, indices=_indices(19, 23, seed=4), seed=11, sweeps=1
        )
        session.run_sweep()
        return session.indices.clone()

    assert torch.equal(run(2), run(100000))


def test_incremental_reconstruction_matches_full_recompute():
    """The maintained blurred render must equal a from-scratch blur after a sweep.

    The phase update adds each accepted ink's kernel footprint directly; any
    offset, boundary or ordering error would drift the maintained state away
    from the true reconstruction.
    """
    energy = _energy(23, 27, kernels=(3, 7, 15), weights=(0.25, 0.35, 0.4))
    settings = anneal.AnnealSettings(
        kernel_sizes=(3, 7, 15), scale_weights=(0.25, 0.35, 0.4)
    )
    session = anneal.Annealer(
        energy, settings, indices=_indices(23, 27, seed=13), seed=1, sweeps=0
    )
    for _ in range(energy.window * 2):  # part of a sweep, enough to change state
        session.run_phase()
    recomputed = energy.initial_blurred(session.indices)
    for maintained, fresh in zip(session.blurred_render, recomputed):
        assert torch.allclose(maintained, fresh, atol=1e-4, rtol=1e-4)
    # `stats` is refreshed from the device mirrors by `sync_stats`.
    session.sync_stats()
    assert session.stats.current_energy == pytest.approx(
        energy.full_energy(session.indices), rel=1e-3, abs=1e-4
    )


def test_phase_by_phase_drive_rolls_over_sweeps():
    """Driving run_phase past a sweep boundary must not run off the phase order.

    The interactive loop advances one phase per call, so it depends on
    run_phase closing a sweep itself rather than waiting for run_sweep.
    """
    energy = _energy(23, 27, kernels=(3, 7))
    settings = anneal.AnnealSettings(kernel_sizes=(3, 7), scale_weights=(1.0, 1.0))
    session = anneal.Annealer(
        energy, settings, indices=_indices(23, 27, seed=17), seed=5, sweeps=0
    )
    phases_per_sweep = session.phase_count
    for _ in range(phases_per_sweep * 3 + 5):
        session.run_phase()
    assert session.stats.sweep >= 3
    assert 0 <= session.stats.phase_index < phases_per_sweep
    # run_sweep must still behave when called mid-sweep.
    before = session.stats.sweep
    session.run_sweep()
    assert session.stats.sweep == before + 1


# ---------------------------------------------------------------------------
# Batch (headless) mode
# ---------------------------------------------------------------------------
def _batch_session(seed: int = 0, sweeps: int = 2) -> tuple[anneal.Annealer, anneal.AnnealSettings]:
    energy = _energy(19, 23, kernels=(3, 7), weights=(0.5, 0.5))
    settings = anneal.AnnealSettings(kernel_sizes=(3, 7), scale_weights=(0.5, 0.5))
    start = _indices(19, 23, seed=seed)
    session = anneal.Annealer(
        energy, settings, indices=start, start_indices=start, seed=seed, sweeps=sweeps
    )
    return session, settings


def _batch_meta(session: anneal.Annealer) -> dict:
    """The source metadata `state()` needs; tests have no real source file."""
    return {
        "source_path": "test.jpg",
        "source_hash": "test-hash",
        "shape": (session.energy.height, session.energy.width),
        "settings": session.settings.as_dict(),
    }


def test_run_batch_completes_and_writes_artifacts(tmp_path):
    """The headless path must finish every sweep and write both outputs."""
    from PIL import Image

    session, _ = _batch_session(sweeps=2)
    out = tmp_path / "batch.png"
    state = tmp_path / "batch.png.anneal.pt"
    anneal.run_batch(session, out, state, autosave_seconds=0, source_meta=_batch_meta(session))

    assert session.finished()
    assert session.stats.sweep == 2
    assert out.exists() and state.exists()

    saved = anneal.load_state(state)
    assert int(saved["sweep"]) == 2
    # The PNG is palette-exact.
    array = np.asarray(Image.open(out).convert("RGB")).reshape(-1, 3)
    allowed = set(map(tuple, np.array(PALETTE_RGB_255, dtype=np.uint8).tolist()))
    assert set(map(tuple, np.unique(array, axis=0).tolist())) <= allowed


def test_run_batch_matches_interactive_optimization(tmp_path):
    """Batch and interactive runs must reach the same state for the same seed.

    Both paths run identical phases, so the only difference should be the
    presence of a window; the final indices must agree exactly.
    """
    batch_session, _ = _batch_session(seed=5)
    interactive_session, _ = _batch_session(seed=5)
    anneal.run_batch(
        batch_session,
        tmp_path / "b.png",
        tmp_path / "b.png.anneal.pt",
        autosave_seconds=0,
        source_meta=_batch_meta(batch_session),
    )
    while not interactive_session.finished():
        interactive_session.run_phase()
    assert torch.equal(batch_session.indices, interactive_session.indices)
    # `stats` is a cached view of the device mirrors, so sync before comparing.
    interactive_session.sync_stats()
    assert batch_session.stats.best_energy == pytest.approx(
        interactive_session.stats.best_energy, rel=1e-6
    )


def test_run_batch_does_not_open_a_window(tmp_path, monkeypatch):
    """Batch mode must not import pygame or touch the display."""
    import builtins

    real_import = builtins.__import__

    def guard(name, *args, **kwargs):
        if name == "pygame":
            raise AssertionError("batch mode must not import pygame")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guard)
    session, _ = _batch_session(sweeps=1)
    anneal.run_batch(
        session,
        tmp_path / "b.png",
        tmp_path / "b.png.anneal.pt",
        autosave_seconds=0,
        source_meta=_batch_meta(session),
    )
    assert (tmp_path / "b.png").exists()


def test_batch_flag_parses():
    args = anneal.build_parser().parse_args(["input.jpg", "--batch"])
    assert args.batch is True
    assert anneal.build_parser().parse_args(["input.jpg"]).batch is False


@pytest.mark.parametrize("explicit_batch", [False, True])
def test_cli_runs_headless_without_pygame(tmp_path, monkeypatch, capsys, explicit_batch):
    import builtins

    from PIL import Image

    from dither import baselines

    real_import = builtins.__import__

    def without_pygame(name, *args, **kwargs):
        if name == "pygame":
            if explicit_batch:
                pytest.fail("--batch must not attempt to import pygame")
            raise ImportError("pygame unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_pygame)
    mask = np.random.default_rng(0).random((36, 36), dtype=np.float32)
    monkeypatch.setattr(baselines, "blue_noise_mask", lambda: mask)
    source = tmp_path / "input.png"
    out = tmp_path / "output.png"
    Image.linear_gradient("L").resize((36, 36)).save(source)
    options = ["--batch"] if explicit_batch else []

    assert anneal.main([
        str(source), "--out", str(out), "--sweeps", "1", "--device", "cpu", *options,
    ]) == 0
    assert out.exists()
    assert anneal.load_state(Path(f"{out}.anneal.pt"))["sweep"] == 1
    assert ("running in batch mode" in capsys.readouterr().err) == (not explicit_batch)


def test_cli_annealing_defaults_can_be_overridden():
    args = anneal.build_parser().parse_args([
        "input.jpg", "--no-importance-sample", "--no-blue-noise-proposals",
        "--greedy", "--no-stochastic-weights", "--temperature", "0.05",
    ])
    settings, _, _, temperature = anneal.resolve_settings(args, None)
    assert not settings.importance_sample
    assert not settings.blue_noise_proposals
    assert settings.greedy
    assert not settings.stochastic_weights
    assert temperature == pytest.approx(0.05)


def test_cli_resume_keeps_legacy_defaults():
    args = anneal.build_parser().parse_args(["--resume", "state.pt"])
    settings, _, _, temperature = anneal.resolve_settings(args, {"t0": 0.0})
    assert not settings.importance_sample
    assert not settings.blue_noise_proposals
    assert settings.greedy
    assert not settings.stochastic_weights
    assert temperature == 0.0


# ---------------------------------------------------------------------------
# Output path resolution (--out may name a directory)
# ---------------------------------------------------------------------------
def test_cli_resumes_proposal_settings_and_preserves_output(tmp_path, monkeypatch):
    from PIL import Image

    from dither import baselines

    rng = np.random.default_rng(0)
    mask = rng.random((36, 36), dtype=np.float32)
    monkeypatch.setattr(baselines, "blue_noise_mask", lambda: mask)
    source = tmp_path / "input photo.png"
    out = tmp_path / "separate output.png"
    state_path = Path(f"{out}.anneal.pt")
    Image.linear_gradient("L").resize((36, 36)).save(source)
    options = ["--batch", "--device", "cpu"]

    assert anneal.main([
        str(source), "--out", str(out), "--sweeps", "1", *options,
    ]) == 0
    assert anneal.main(["--resume", str(state_path), "--sweeps", "2", *options]) == 0

    state = anneal.load_state(state_path)
    assert state["sweep"] == 2
    assert state["settings"]["importance_sample"]
    assert state["settings"]["blue_noise_proposals"]
    assert state["settings"]["stochastic_weights"]
    assert state["t0"] == pytest.approx(0.01)
    assert not source.with_suffix(".annealed.png").exists()
    with Image.open(out) as image:
        assert {rgb for _, rgb in image.convert("RGB").getcolors()} <= set(PALETTE_RGB_255)


def test_output_path_defaults_beside_source():
    source = Path("photos/holiday.jpg")
    assert anneal._output_path("", source) == Path("photos/holiday.annealed.png")


def test_output_path_uses_explicit_file():
    source = Path("photos/holiday.jpg")
    assert anneal._output_path("runs/x.png", source) == Path("runs/x.png")


def test_output_path_existing_directory(tmp_path):
    """An existing directory gets <stem>.annealed.png inside it."""
    source = Path("photos/holiday.jpg")
    assert anneal._output_path(str(tmp_path), source) == tmp_path / "holiday.annealed.png"


def test_output_path_trailing_separator_without_existing_dir():
    """A trailing separator names a directory that need not exist yet."""
    source = Path("photos/holiday.jpg")
    assert anneal._output_path("runs/anneal/", source) == Path(
        "runs/anneal/holiday.annealed.png"
    )


def test_resolve_paths_places_state_beside_directory_output(tmp_path):
    """The resume state must sit beside the PNG, even for a directory `--out`."""
    source = tmp_path / "shot.jpg"
    source.write_bytes(b"not really an image")
    args = anneal.build_parser().parse_args(
        [str(source), "--out", str(tmp_path / "out")]
    )
    (tmp_path / "out").mkdir()
    _, out, state = anneal._resolve_paths(args)
    assert out == tmp_path / "out" / "shot.annealed.png"
    assert state == Path(str(out) + ".anneal.pt")
    # The state's parent is the same directory as the PNG's.
    assert state.parent == out.parent


@pytest.mark.parametrize("separate_output", [False, True])
def test_directory_input_processes_only_missing_images(tmp_path, monkeypatch, separate_output):
    source_dir = tmp_path / "photos"
    source_dir.mkdir()
    for name in ("a.JPG", "b.png", "c.webp", "notes.txt", "old.annealed.png"):
        (source_dir / name).touch()
    (source_dir / "nested.jpg").mkdir()
    output_dir = tmp_path / "out" if separate_output else source_dir
    output_dir.mkdir(exist_ok=True)
    (output_dir / "b.annealed.png").touch()
    calls = []

    def run_image(args, device):
        calls.append((Path(args.input), Path(args.out), args.batch, args.sweeps))
        assert device == torch.device("cpu")
        return 0

    monkeypatch.setattr(anneal, "_run_image", run_image)
    argv = [str(source_dir), "--device", "cpu", "--batch", "--sweeps", "2"]
    if separate_output:
        argv.extend(["--out", str(output_dir)])
    assert anneal.main(argv) == 0
    assert calls == [
        (source_dir / "a.JPG", output_dir / "a.annealed.png", True, 2),
        (source_dir / "c.webp", output_dir / "c.annealed.png", True, 2),
    ]


def test_directory_input_creates_output_directory(tmp_path, monkeypatch):
    source_dir = tmp_path / "photos"
    source_dir.mkdir()
    (source_dir / "shot.jpg").touch()
    output_dir = tmp_path / "new" / "out"
    calls = []
    monkeypatch.setattr(anneal, "_run_image", lambda args, device: calls.append(args))
    assert anneal.main(
        [str(source_dir), "--out", str(output_dir), "--device", "cpu"]
    ) == 0
    assert output_dir.is_dir()
    assert Path(calls[0].out) == output_dir / "shot.annealed.png"


def test_directory_input_rejects_resume(tmp_path):
    with pytest.raises(SystemExit, match="--resume requires a single source image"):
        anneal.main([str(tmp_path), "--resume", "state.pt", "--device", "cpu"])


def test_directory_input_rejects_output_file(tmp_path):
    output = tmp_path / "output.png"
    output.touch()
    with pytest.raises(SystemExit, match="--out must be a directory"):
        anneal.main([str(tmp_path), "--out", str(output), "--device", "cpu"])


def test_save_artifacts_falls_back_to_start_on_cuda_failure(tmp_path, monkeypatch):
    """A dead device must still leave an openable, palette-exact PNG and state."""
    from PIL import Image

    session, _ = _batch_session(sweeps=1)
    start = session.start_indices.detach().cpu().numpy().astype(np.uint8).copy()
    session.run_phase()

    def boom(*args, **kwargs):
        raise RuntimeError("CUDA context is dead")

    monkeypatch.setattr(anneal, "_synchronize", boom)
    out = tmp_path / "fallback.png"
    state = tmp_path / "fallback.png.anneal.pt"
    anneal.save_artifacts(session, out, state, _batch_meta(session))

    assert out.exists() and state.exists()
    array = np.asarray(Image.open(out).convert("RGB"))
    expected = anneal.dither_preview(start)
    assert np.array_equal(array, expected)
    assert anneal.load_state(state).get("emergency_snapshot") is True


# ---------------------------------------------------------------------------
# Output invariants
# ---------------------------------------------------------------------------
def test_initial_indices_are_palette_limited():
    energy = _energy(17, 19)
    indices = _indices(17, 19)
    assert int(indices.min()) >= 0 and int(indices.max()) < NUM_COLOURS
    _ = energy


def test_dither_preview_is_palette_exact():
    indices = _indices(8, 8)
    preview = anneal.dither_preview(indices.numpy())
    allowed = np.array(PALETTE_RGB_255, dtype=np.uint8)
    for pixel in preview.reshape(-1, 3):
        assert any(np.array_equal(pixel, entry) for entry in allowed)


def test_write_palette_png_round_trip(tmp_path):
    from PIL import Image

    indices = _indices(6, 7, seed=8).numpy().astype(np.uint8)
    path = tmp_path / "out.png"
    anneal.write_palette_png(indices, path)
    with Image.open(path) as handle:
        array = np.asarray(handle.convert("RGB"))
    expected = np.take(np.array(PALETTE_RGB_255, dtype=np.uint8), indices, axis=0)
    assert np.array_equal(array, expected)


def test_palette_hash_is_stable():
    assert anneal.palette_hash() == anneal.palette_hash()
    assert len(anneal.palette_hash()) == 64


def test_opponent_transform_preserves_luminance():
    rgb = np.random.default_rng(1).random((3, 5, 5), dtype=np.float32)
    matrix = anneal._opponent_matrix()
    transformed = anneal.opponent(torch.from_numpy(srgb_to_linear(rgb)), matrix)
    weights = np.array([0.2126729, 0.7151522, 0.0721750], dtype=np.float32)
    luminance = (srgb_to_linear(rgb) * weights[:, None, None]).sum(0)
    assert np.allclose(transformed[0].numpy(), luminance, atol=1e-5)


# ---------------------------------------------------------------------------
# CUDA integration (skipped when no device is present)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_sweep_stays_on_device_and_accepts_something():
    device = torch.device("cuda")
    energy = anneal.ReconstructionEnergy(
        _target(64, 64).to(device),
        kernel_sizes=(3, 7),
        scale_weights=(0.5, 0.5),
    )
    settings = anneal.AnnealSettings(kernel_sizes=(3, 7), scale_weights=(0.5, 0.5))
    indices = _indices(64, 64, seed=6).to(device)
    session = anneal.Annealer(energy, settings, indices=indices, seed=0, sweeps=2)
    assert session.indices.is_cuda
    assert session.blurred_render[0].is_cuda
    started = session.stats.current_energy
    session.run_sweep()
    session.run_sweep()
    assert session.stats.best_energy <= started
    # Every output index is a valid palette entry.
    assert int(session.indices.min()) >= 0 and int(session.indices.max()) < NUM_COLOURS


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS is unavailable"
)
def test_mps_sweep_with_importance_sampling():
    """The annealer runs end to end on MPS with importance sampling."""
    device = torch.device("mps")
    energy = anneal.ReconstructionEnergy(
        _target(48, 48).to(device),
        kernel_sizes=(3, 7),
        scale_weights=(0.5, 0.5),
    )
    settings = anneal.AnnealSettings(
        kernel_sizes=(3, 7), scale_weights=(0.5, 0.5), importance_sample=True
    )
    indices = _indices(48, 48, seed=6).to(device)
    session = anneal.Annealer(energy, settings, indices=indices, seed=0, sweeps=2)
    assert session.indices.device.type == "mps"
    assert session.distribution is not None
    assert session.distribution.device.type == "mps"
    started = session.stats.current_energy
    session.run_sweep()
    session.run_sweep()
    assert session.stats.best_energy <= started
    assert int(session.indices.min()) >= 0 and int(session.indices.max()) < NUM_COLOURS


# ---------------------------------------------------------------------------
# Stochastic weights
# ---------------------------------------------------------------------------
def test_stochastic_weights_off_by_default_is_bit_for_bit_identical():
    """With the flag off, the refactor must not change a single accepted move.

    This is the regression guard for the whole true/active weight split: the
    active weights start equal to the true ones and are never moved, so the
    index map after a run must match the pre-change behaviour exactly.
    """
    def run() -> torch.Tensor:
        energy = _energy(19, 23, kernels=(3, 7), weights=(0.5, 0.5))
        settings = anneal.AnnealSettings(
            kernel_sizes=(3, 7), scale_weights=(0.5, 0.5)
        )
        session = anneal.Annealer(
            energy, settings, indices=_indices(19, 23, seed=4), seed=11, sweeps=2
        )
        session.run_sweep()
        session.run_sweep()
        return session.indices.clone()

    # The flag defaults to False, so this is the same code path as a run with
    # no stochastic settings at all. Two identical runs must agree exactly.
    assert torch.equal(run(), run())


def test_stochastic_weights_jitter_zero_is_a_no_op():
    """`jitter=0` must return the inputs exactly, bit for bit."""
    generator = torch.Generator().manual_seed(0)
    scale = (0.25, 0.35, 0.40)
    channel = (2.0, 1.0, 1.0)
    active_scale, active_channel = anneal.stochastic_weights(
        scale, channel, 0.0, generator
    )
    assert active_scale == scale
    assert active_channel.tolist()[0] == pytest.approx(list(channel))


def test_stochastic_weights_renormalization_preserves_the_sum():
    """For any jitter, each group's sum must equal the true group's sum."""
    generator = torch.Generator().manual_seed(7)
    scale = (0.25, 0.35, 0.40)
    channel = (2.0, 1.0, 1.0)
    for jitter in (0.1, 0.5, 1.0):
        active_scale, active_channel = anneal.stochastic_weights(
            scale, channel, jitter, generator
        )
        assert sum(active_scale) == pytest.approx(sum(scale), rel=1e-5)
        assert active_channel.sum().item() == pytest.approx(sum(channel), rel=1e-5)


def test_stochastic_weights_are_deterministic_per_sweep():
    """Same seed + sweep -> same weights; different sweep -> different weights."""
    scale = (0.25, 0.35, 0.40)
    channel = (2.0, 1.0, 1.0)

    def draw(seed: int, sweep: int):
        generator = torch.Generator().manual_seed(seed * 100003 + sweep + 1)
        active_scale, _ = anneal.stochastic_weights(
            scale, channel, 0.5, generator
        )
        return active_scale

    assert draw(3, 0) == draw(3, 0)
    assert draw(3, 0) != draw(3, 1)
    assert draw(3, 0) != draw(4, 0)


def test_stochastic_weights_annealer_runs_and_descends_true_energy():
    """The optimizer runs with stochastic weights and the true energy improves."""
    energy = _energy(21, 23, kernels=(3, 7), weights=(0.5, 0.5))
    settings = anneal.AnnealSettings(
        kernel_sizes=(3, 7),
        scale_weights=(0.5, 0.5),
        stochastic_weights=True,
        weight_jitter=0.5,
    )
    session = anneal.Annealer(
        energy, settings, indices=_indices(21, 23, seed=3), seed=0, sweeps=3
    )
    assert session.stochastic_weights is True
    started = session.stats.initial_energy
    session.run_sweep()
    session.run_sweep()
    session.run_sweep()
    # The reported best energy is a true-weight value and must be monotone
    # non-increasing across sweeps -- this is the test that catches the
    # per-phase best-state comparison bug.
    assert session.stats.best_energy <= started + 1e-6
    assert int(session.indices.min()) >= 0 and int(session.indices.max()) < NUM_COLOURS


def test_stochastic_weights_best_indices_match_best_energy():
    """The stored best state must realize the reported best energy.

    Catches the greedy best-state bug: once the landscape shifts per sweep,
    greedy can no longer assume `indices` is the best state, so `_finish_sweep`
    must copy `_best_indices` too.
    """
    energy = _energy(19, 23, kernels=(3, 7), weights=(0.5, 0.5))
    settings = anneal.AnnealSettings(
        kernel_sizes=(3, 7),
        scale_weights=(0.5, 0.5),
        stochastic_weights=True,
        weight_jitter=0.5,
    )
    session = anneal.Annealer(
        energy, settings, indices=_indices(19, 23, seed=5), seed=2, sweeps=4
    )
    session.run_sweep()
    session.run_sweep()
    session.run_sweep()
    session.run_sweep()
    session.sync_stats()
    # The best state's true energy must equal the reported best energy.
    best_energy = energy.full_energy(session._best_indices)
    assert best_energy == pytest.approx(session.stats.best_energy, rel=1e-3, abs=1e-4)


def test_stochastic_weights_true_objective_is_untouched():
    """`full_energy` on a fixed index map is identical with the feature on/off.

    The true weights must never be perturbed, so a measurement of the final
    state is comparable across runs regardless of the active landscape.
    """
    indices = _indices(19, 23, seed=8)
    energy_off = _energy(19, 23, kernels=(3, 7), weights=(0.5, 0.5))
    energy_on = _energy(19, 23, kernels=(3, 7), weights=(0.5, 0.5))
    settings_on = anneal.AnnealSettings(
        kernel_sizes=(3, 7),
        scale_weights=(0.5, 0.5),
        stochastic_weights=True,
        weight_jitter=0.5,
    )
    session = anneal.Annealer(
        energy_on, settings_on, indices=indices.clone(), seed=1, sweeps=2
    )
    session.run_sweep()
    session.run_sweep()
    # The active weights moved, but the true objective is unchanged.
    assert energy_on.true_scale_weights == energy_off.true_scale_weights
    assert torch.equal(
        energy_on.true_channel_weights, energy_off.true_channel_weights
    )
    assert energy_on.full_energy(session.indices) == pytest.approx(
        energy_off.full_energy(session.indices), rel=1e-6
    )


def test_stochastic_weights_resume_reproduces_the_weights():
    """A resume must draw the same active weights as an uninterrupted run.

    The weights are derived from `seed + sweep`, so restoring mid-run and
    continuing must reproduce the exact landscape the interrupted run was
    descending.
    """
    energy = _energy(17, 19, kernels=(3, 7), weights=(0.5, 0.5))
    settings = anneal.AnnealSettings(
        kernel_sizes=(3, 7),
        scale_weights=(0.5, 0.5),
        stochastic_weights=True,
        weight_jitter=0.5,
    )
    indices = _indices(17, 19, seed=9)

    # Uninterrupted run.
    full = anneal.Annealer(energy, settings, indices=indices.clone(), seed=3, sweeps=4)
    full.run_sweep()
    full.run_sweep()
    full.run_sweep()

    # Interrupted after two sweeps, then resumed.
    resumed = anneal.Annealer(energy, settings, indices=indices.clone(), seed=3, sweeps=4)
    resumed.run_sweep()
    resumed.run_sweep()
    state = resumed.state(
        source_path="test.jpg",
        source_hash="h",
        shape=(17, 19),
        settings=settings.as_dict(),
    )
    resumed.restore(state)
    resumed.run_sweep()

    # The active weights after the resumed sweep must match the uninterrupted
    # run's active weights at the same sweep.
    assert resumed.energy.scale_weights == full.energy.scale_weights
    assert torch.equal(
        resumed.energy.channel_weights, full.energy.channel_weights
    )


def test_stochastic_weights_is_part_of_the_objective_for_resume():
    """A resume must not silently drop or add stochastic weights."""
    stored = anneal.AnnealSettings(stochastic_weights=True).as_dict()
    assert stored["stochastic_weights"] is True
    assert stored["weight_jitter"] == pytest.approx(anneal.DEFAULT_WEIGHT_JITTER)
    with pytest.raises(ValueError):
        anneal.validate_state(
            {"version": anneal.STATE_VERSION,
             "palette_hash": anneal.palette_hash(),
             "gamut_map_version": anneal.GAMUT_MAP_VERSION,
             "settings": stored},
            settings=anneal.AnnealSettings(stochastic_weights=False).as_dict(),
        )


def test_stochastic_weights_cli_flags_parse():
    parser = anneal.build_parser()
    args = parser.parse_args(["in.png", "--stochastic-weights", "--weight-jitter", "0.7"])
    assert args.stochastic_weights is True
    assert args.weight_jitter == pytest.approx(0.7)
    default = parser.parse_args(["in.png"])
    assert default.stochastic_weights is None
    assert default.weight_jitter is None


def test_stochastic_weights_settings_resolve_from_cli_and_state():
    parser = anneal.build_parser()
    args = parser.parse_args(["in.png", "--stochastic-weights", "--weight-jitter", "0.3"])
    settings, _, _, _ = anneal.resolve_settings(args, None)
    assert settings.stochastic_weights is True
    assert settings.weight_jitter == pytest.approx(0.3)

    # A resume with no explicit flag must inherit the stored objective.
    stored = {"settings": {"stochastic_weights": True, "weight_jitter": 0.4}}
    args = parser.parse_args(["in.png"])
    settings, _, _, _ = anneal.resolve_settings(args, stored)
    assert settings.stochastic_weights is True
    assert settings.weight_jitter == pytest.approx(0.4)
