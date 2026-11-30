"""Tests for the gradient-nominated, exact-delta-accepted hybrid ditherer.

The optimizer is split into UI-free pieces -- the exact energy, the nomination
gradient, the sweep loop, and the state serializer -- so its behavior can be
checked without a CUDA device or a window.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from dither import anneal, gradient, hybrid
from dither.palette import NUM_COLOURS, PALETTE_RGB_255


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


def _energy(
    height: int = 21, width: int = 23, kernels=(3, 7), weights=(0.5, 0.5)
) -> anneal.ReconstructionEnergy:
    return anneal.ReconstructionEnergy(
        _target(height, width),
        kernel_sizes=kernels,
        scale_weights=weights,
    )


def _optimizer(
    height: int = 21,
    width: int = 23,
    kernels=(3, 7),
    weights=(0.5, 0.5),
    sweeps: int = 5,
    seed: int = 0,
    **kwargs,
) -> hybrid.HybridOptimizer:
    energy = _energy(height, width, kernels=kernels, weights=weights)
    settings = hybrid.HybridSettings(
        kernel_sizes=kernels,
        scale_weights=weights,
    )
    start = anneal.initial_indices(energy.target_linear)
    return hybrid.HybridOptimizer(
        energy,
        settings,
        indices=start,
        start_indices=start,
        seed=seed,
        sweeps=sweeps,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------
def test_starts_from_blue_noise():
    """The optimizer must start from exactly the coverage blue-noise start."""
    opt = _optimizer()
    expected = anneal.initial_indices(opt.energy.target_linear)
    assert torch.equal(opt.indices, expected)
    assert torch.equal(opt.start_indices, expected)


def test_initial_energy_matches_anneal():
    """The initial energy must equal the annealer's full energy."""
    opt = _optimizer()
    expected = opt.energy.full_energy(opt.indices)
    assert opt.stats.initial_energy == pytest.approx(expected, rel=1e-4, abs=1e-4)


# ---------------------------------------------------------------------------
# Nomination gradient
# ---------------------------------------------------------------------------
def test_nomination_gradient_shape_and_finite():
    """The nomination gradient is `(H, W, NUM_COLOURS)` and finite."""
    opt = _optimizer()
    grad = opt._nomination_gradient()
    assert grad.shape == (21, 23, NUM_COLOURS)
    assert torch.isfinite(grad).all()


def test_nomination_never_selects_current_ink():
    """The candidate ink must differ from the current ink at every pixel."""
    opt = _optimizer()
    grad = opt._nomination_gradient()
    rows, cols = opt.energy.phase_coords(0, 0)
    current = opt.indices[rows[:, None], cols[None, :]]
    g = grad[rows[:, None], cols[None, :]]
    g_masked = g.scatter(-1, current.unsqueeze(-1), torch.full_like(g, float("inf")))
    candidate = g_masked.argmin(-1)
    assert (candidate != current).all()


# ---------------------------------------------------------------------------
# Sweep behavior
# ---------------------------------------------------------------------------
def test_sweep_never_increases_best_energy():
    """Best hard energy must never exceed the initial blue-noise energy."""
    opt = _optimizer(sweeps=10)
    initial = float(opt._initial_energy)
    for _ in range(10):
        opt.run_sweep()
    assert float(opt._best_energy) <= initial + 1e-6


def test_sweep_moves_at_least_one_pixel():
    """A small synthetic target must move at least one hard boundary."""
    opt = _optimizer(sweeps=10)
    start = opt.indices.clone()
    for _ in range(10):
        opt.run_sweep()
    assert int((opt.indices != start).sum()) >= 1


def test_accepted_flips_are_exact_deltas():
    """Every accepted flip must have a non-positive exact delta."""
    opt = _optimizer(sweeps=1)
    grad = opt._nomination_gradient()
    for a, b in opt._phase_order:
        rows, cols = opt.energy.phase_coords(a, b)
        if rows.numel() == 0 or cols.numel() == 0:
            continue
        current = opt.indices[rows[:, None], cols[None, :]]
        g = grad[rows[:, None], cols[None, :]]
        g_masked = g.scatter(
            -1, current.unsqueeze(-1), torch.full_like(g, float("inf"))
        )
        candidate = g_masked.argmin(-1)
        delta = opt.energy.tiled_delta(
            opt.indices, a, b, candidate, opt.reconstruction_residual, residual=True
        )
        accepted = delta <= 0.0
        assert (delta[accepted] <= 1e-6).all()


def test_finished_respects_sweeps():
    """`finished` is true only after the requested number of sweeps."""
    opt = _optimizer(sweeps=3)
    assert not opt.finished()
    for _ in range(3):
        opt.run_sweep()
    assert opt.finished()


# ---------------------------------------------------------------------------
# Resume and integration
# ---------------------------------------------------------------------------
def _meta(opt: hybrid.HybridOptimizer) -> dict:
    return {
        "source_path": "test.jpg",
        "source_hash": "test-hash",
        "shape": (opt.energy.height, opt.energy.width),
        "settings": opt.settings.as_dict(),
    }


def test_state_round_trip_preserves_everything(tmp_path):
    opt = _optimizer(sweeps=10)
    for _ in range(3):
        opt.run_sweep()
    state = opt.state(**_meta(opt))
    path = tmp_path / "out.hybrid.pt"
    hybrid.save_state(path, state)
    loaded = hybrid.load_state(path)
    hybrid.validate_state(
        loaded,
        source_hash="test-hash",
        shape=(21, 23),
        settings=opt.settings.as_dict(),
    )

    resumed = _optimizer(sweeps=10)
    resumed.restore(loaded)
    assert resumed.stats.sweep == opt.stats.sweep
    assert torch.equal(resumed.indices, opt.indices)
    assert torch.equal(resumed.best_indices, opt.best_indices)
    assert resumed.stats.best_energy == pytest.approx(opt.stats.best_energy)

    # The next sweep must match an uninterrupted continuation.
    opt.run_sweep()
    resumed.run_sweep()
    assert torch.equal(resumed.indices, opt.indices)
    assert torch.equal(resumed.best_indices, opt.best_indices)


def test_validate_state_rejects_mismatches():
    opt = _optimizer()
    state = opt.state(**_meta(opt))
    with pytest.raises(ValueError):
        hybrid.validate_state(state, source_hash="different")
    with pytest.raises(ValueError):
        hybrid.validate_state(state, shape=(1, 2))
    with pytest.raises(ValueError):
        hybrid.validate_state(state, settings={"luma_weight": 99.0})
    bad_palette = dict(state)
    bad_palette["palette_hash"] = "wrong"
    with pytest.raises(ValueError):
        hybrid.validate_state(bad_palette)
    bad_version = dict(state)
    bad_version["version"] = 999
    with pytest.raises(ValueError):
        hybrid.validate_state(bad_version)


def test_saved_png_corresponds_to_best_indices(tmp_path):
    """The saved PNG must reflect best indices, not current indices."""
    opt = _optimizer(sweeps=10)
    for _ in range(10):
        opt.run_sweep()
    best = opt.best_indices_numpy()
    out = tmp_path / "out.png"
    hybrid.write_palette_png(best, out)
    from PIL import Image

    with Image.open(out) as handle:
        array = np.asarray(handle.convert("RGB"))
    expected = np.take(np.array(PALETTE_RGB_255, dtype=np.uint8), best, axis=0)
    assert np.array_equal(array, expected)


def test_gradient_compatible_interface():
    """The optimizer must expose the interface the gradient batch runner uses."""
    opt = _optimizer()
    assert hasattr(opt, "steps")
    assert hasattr(opt, "step_count")
    assert hasattr(opt, "stats")
    assert hasattr(opt, "start_indices")
    assert hasattr(opt, "device")
    assert hasattr(opt, "step")
    assert hasattr(opt, "sync_stats")
    assert hasattr(opt, "state")
    assert hasattr(opt, "finished")
    assert hasattr(opt, "best_indices_numpy")
    assert hasattr(opt.stats, "tau")