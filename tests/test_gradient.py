"""Tests for the image-specific gradient ditherer.

The optimizer is split into UI-free pieces -- the differentiable energy, the
initialization, the straight-through assignment, the optimizer state machine,
and the state serializer -- so nearly all of its behavior can be checked
without a CUDA device or a window.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from dither import anneal, gradient
from dither.baselines import _blue_noise_threshold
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
    height: int = 21, width: int = 23, kernels=(3,), weights=None
) -> gradient.GradientEnergy:
    if weights is None:
        weights = tuple(1.0 for _ in kernels)
    return gradient.GradientEnergy(
        _target(height, width),
        kernel_sizes=kernels,
        scale_weights=weights,
    )


def _coverage(target: torch.Tensor) -> torch.Tensor:
    return gradient.coverage_weights(target)


def _start_indices(target: torch.Tensor) -> torch.Tensor:
    return anneal.initial_indices(target)


def _optimizer(
    height: int = 21,
    width: int = 23,
    kernels=(3,),
    weights=None,
    parameterization: str = "coverage",
    steps: int = 5,
    seed: int = 0,
    **kwargs,
) -> gradient.GradientOptimizer:
    energy = _energy(height, width, kernels=kernels, weights=weights)
    target = energy.target_linear
    settings = gradient.GradientSettings(
        kernel_sizes=kernels,
        scale_weights=weights or tuple(1.0 for _ in kernels),
        parameterization=parameterization,
        **kwargs,
    )
    return gradient.GradientOptimizer(
        energy,
        settings,
        start_indices=_start_indices(target),
        coverage=_coverage(target),
        seed=seed,
        steps=steps,
    )


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------
def test_coverage_weights_normalized_and_finite():
    target = _target(17, 19)
    coverage = _coverage(target)
    assert coverage.shape == (17, 19, NUM_COLOURS)
    assert torch.isfinite(coverage).all()
    assert torch.allclose(coverage.sum(-1), torch.ones(17, 19), atol=1e-5)
    assert (coverage >= 0.0).all()


def test_prior_has_nonzero_probability_for_every_ink():
    target = _target(17, 19)
    coverage = _coverage(target)
    prior = gradient.build_prior(coverage, 0.01)
    assert torch.isfinite(prior).all()
    assert torch.allclose(prior.sum(-1), torch.ones(17, 19), atol=1e-5)
    # Every ink reachable after flooring, even where raw coverage was zero.
    assert (prior > 0.0).all()


def test_step_zero_hard_indices_match_anneal_initial():
    """The primary optimizer must start from exactly the blue-noise start."""
    for height, width in [(17, 19), (21, 23), (16, 16)]:
        opt = _optimizer(height, width, kernels=(3, 7), weights=(0.5, 0.5))
        expected = _start_indices(opt.energy.target_linear)
        _, hard = opt._soft_and_hard(opt.current_tau())
        assert torch.equal(hard, expected)


def test_initial_residual_makes_selected_ink_unique_argmax():
    """argmax(log_prior + residual) == start_indices by the margin."""
    target = _target(17, 19)
    coverage = _coverage(target)
    prior = gradient.build_prior(coverage, 0.01)
    log_prior = prior.log()
    start = _start_indices(target)
    residual = gradient.initial_residual(log_prior, start, 0.25)
    logits = log_prior + residual
    assert torch.equal(logits.argmax(-1), start)
    # The margin is respected: selected logit exceeds every other by >= 0.25.
    selected = logits.gather(-1, start.unsqueeze(-1)).squeeze(-1)
    masked = logits.scatter(
        -1, start.unsqueeze(-1), torch.full_like(logits, -torch.inf)
    )
    assert (selected - masked.max(-1).values >= 0.25 - 1e-5).all()


def test_initial_residual_handles_zero_weight_inks():
    """A pixel whose raw coverage is a single ink still gets a valid bump."""
    target = _target(17, 19)
    coverage = _coverage(target)
    prior = gradient.build_prior(coverage, 0.01)
    log_prior = prior.log()
    start = _start_indices(target)
    residual = gradient.initial_residual(log_prior, start, 0.25)
    assert torch.isfinite(residual).all()
    assert torch.equal((log_prior + residual).argmax(-1), start)


def test_threshold_mode_reproduces_inverse_cdf_at_step_zero():
    """Threshold mode must exactly reproduce the coverage inverse-CDF pick."""
    target = _target(17, 19)
    coverage = _coverage(target)
    mask = torch.from_numpy(
        np.ascontiguousarray(_blue_noise_threshold(17, 19))
    ).to(target.device, torch.float32)
    latent = gradient.initial_threshold_latent(mask, 0.01)
    m = torch.sigmoid(latent)
    # Exact inverse-CDF selection, matching coverage_dither_indices_torch.
    expected = (coverage.cumsum(-1) < m.unsqueeze(-1)).sum(-1).clamp_max(
        NUM_COLOURS - 1
    )
    assert torch.equal(expected, _start_indices(target))


# ---------------------------------------------------------------------------
# Straight-through behavior
# ---------------------------------------------------------------------------
def test_forward_assignments_are_exactly_one_hot():
    opt = _optimizer(17, 19, kernels=(3, 7), weights=(0.5, 0.5))
    soft, hard_indices = opt._soft_and_hard(opt.current_tau())
    hard = F.one_hot(hard_indices, NUM_COLOURS).to(soft.dtype)
    assignment = soft + (hard - soft).detach()
    assert torch.equal(assignment, hard)
    assert torch.allclose(assignment.sum(-1), torch.ones(17, 19), atol=1e-6)


def test_forward_render_contains_only_palette_entries():
    opt = _optimizer(17, 19, kernels=(3, 7), weights=(0.5, 0.5))
    soft, hard_indices = opt._soft_and_hard(opt.current_tau())
    hard = F.one_hot(hard_indices, NUM_COLOURS).to(soft.dtype)
    assignment = soft + (hard - soft).detach()
    render = opt.energy.render_opponent(assignment)
    # Every pixel must equal one of the exact opponent-palette entries.
    palette_opponent = opt.energy.palette_opponent
    for row in range(0, 17, 4):
        for col in range(0, 19, 4):
            pixel = render[:, row, col]
            assert any(
                torch.allclose(pixel, entry, atol=1e-6) for entry in palette_opponent
            )


def test_residual_logit_gradients_are_finite_and_nonzero():
    opt = _optimizer(17, 19, kernels=(3, 7), weights=(0.5, 0.5))
    opt.optimizer.zero_grad(set_to_none=True)
    soft, hard_indices = opt._soft_and_hard(opt.current_tau())
    hard = F.one_hot(hard_indices, NUM_COLOURS).to(soft.dtype)
    assignment = soft + (hard - soft).detach()
    loss = opt.energy.forward(assignment)
    loss.backward()
    assert opt.residual.grad is not None
    assert torch.isfinite(opt.residual.grad).all()
    assert float(opt.residual.grad.abs().sum()) > 0.0


def test_threshold_latent_gradients_are_finite_and_nonzero():
    opt = _optimizer(
        17, 19, kernels=(3, 7), weights=(0.5, 0.5), parameterization="threshold"
    )
    opt.optimizer.zero_grad(set_to_none=True)
    soft, hard_indices = opt._soft_and_hard(opt.current_tau())
    hard = F.one_hot(hard_indices, NUM_COLOURS).to(soft.dtype)
    assignment = soft + (hard - soft).detach()
    loss = opt.energy.forward(assignment)
    loss.backward()
    assert opt.latent.grad is not None
    assert torch.isfinite(opt.latent.grad).all()
    assert float(opt.latent.grad.abs().sum()) > 0.0


def test_lowering_tau_changes_gradients_but_not_argmax():
    """Tau changes the surrogate gradient, not the hard argmax for fixed logits."""
    opt = _optimizer(17, 19, kernels=(3, 7), weights=(0.5, 0.5))
    logits = opt.log_prior + opt.residual
    hard_hi = torch.softmax(logits.detach() / 1.0, -1).argmax(-1)
    hard_lo = torch.softmax(logits.detach() / 0.1, -1).argmax(-1)
    assert torch.equal(hard_hi, hard_lo)

    # Gradients differ in magnitude between the two temperatures.
    def grad_magnitude(tau):
        opt.optimizer.zero_grad(set_to_none=True)
        soft = torch.softmax(logits / tau, -1)
        hard = F.one_hot(soft.argmax(-1), NUM_COLOURS).to(soft.dtype)
        assignment = soft + (hard - soft).detach()
        opt.energy.forward(assignment).backward()
        return float(opt.residual.grad.abs().sum())

    assert grad_magnitude(1.0) != pytest.approx(grad_magnitude(0.1), rel=1e-3)


# ---------------------------------------------------------------------------
# Loss parity with the annealer
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kernel_sizes", [(3,), (3, 7), (3, 7, 15)])
def test_differentiable_hard_loss_matches_anneal_full_energy(kernel_sizes):
    """The differentiable hard loss must match `ReconstructionEnergy.full_energy`."""
    weights = tuple(1.0 for _ in kernel_sizes)
    target = _target(19, 23)
    grad_energy = gradient.GradientEnergy(
        target, kernel_sizes=kernel_sizes, scale_weights=weights
    )
    anneal_energy = anneal.ReconstructionEnergy(
        target, kernel_sizes=kernel_sizes, scale_weights=weights
    )
    indices = torch.randint(NUM_COLOURS, (19, 23)).long()
    assignment = F.one_hot(indices, NUM_COLOURS).to(torch.float32)
    grad_loss = float(grad_energy.forward(assignment))
    anneal_loss = anneal_energy.full_energy(indices)
    assert grad_loss == pytest.approx(anneal_loss, rel=1e-4, abs=1e-4)


def test_border_behavior_matches_anneal_at_corners():
    """Border handling must agree at all four corners and on ragged dims."""
    for height, width in [(19, 23), (16, 16), (21, 20)]:
        target = _target(height, width)
        grad_energy = gradient.GradientEnergy(
            target, kernel_sizes=(3, 7, 15), scale_weights=(0.25, 0.35, 0.4)
        )
        anneal_energy = anneal.ReconstructionEnergy(
            target, kernel_sizes=(3, 7, 15), scale_weights=(0.25, 0.35, 0.4)
        )
        indices = torch.randint(NUM_COLOURS, (height, width)).long()
        assignment = F.one_hot(indices, NUM_COLOURS).to(torch.float32)
        assert float(grad_energy.forward(assignment)) == pytest.approx(
            anneal_energy.full_energy(indices), rel=1e-4, abs=1e-4
        )


def test_settings_affect_both_implementations_the_same_way():
    """Luma, chroma, scale, and kernel settings shift both energies together."""
    target = _target(19, 23)
    indices = torch.randint(NUM_COLOURS, (19, 23)).long()
    assignment = F.one_hot(indices, NUM_COLOURS).to(torch.float32)

    def pair(kernels, weights, luma, chroma):
        g = gradient.GradientEnergy(
            target,
            kernel_sizes=kernels,
            scale_weights=weights,
            luma_weight=luma,
            chroma_weight=chroma,
        )
        a = anneal.ReconstructionEnergy(
            target,
            kernel_sizes=kernels,
            scale_weights=weights,
            luma_weight=luma,
            chroma_weight=chroma,
        )
        return float(g.forward(assignment)), a.full_energy(indices)

    base = pair((3, 7), (0.5, 0.5), 2.0, 1.0)
    assert base[0] == pytest.approx(base[1], rel=1e-4, abs=1e-4)
    for kwargs in [
        dict(kernels=(3, 7, 15), weights=(0.25, 0.35, 0.4), luma=2.0, chroma=1.0),
        dict(kernels=(3,), weights=(1.0,), luma=3.0, chroma=0.5),
        dict(kernels=(7,), weights=(1.0,), luma=1.0, chroma=2.0),
    ]:
        g, a = pair(kwargs["kernels"], kwargs["weights"], kwargs["luma"], kwargs["chroma"])
        assert g == pytest.approx(a, rel=1e-4, abs=1e-4)


# ---------------------------------------------------------------------------
# Optimization behavior
# ---------------------------------------------------------------------------
def test_small_target_produces_at_least_one_hard_index_change():
    """A small synthetic target must move at least one hard boundary."""
    opt = _optimizer(
        17, 19, kernels=(3, 7), weights=(0.5, 0.5), steps=30,
        initial_margin=0.01, noise_tau=0.0, reset_threshold=0.0,
    )
    start = opt.start_indices.numpy()
    for _ in range(30):
        opt.step()
        if (opt.current_indices_numpy() != start).any():
            break
    else:
        pytest.fail("no hard index changed during optimization")


def test_best_hard_energy_never_increases():
    """Best hard energy must never exceed the initial blue-noise energy."""
    opt = _optimizer(17, 19, kernels=(3, 7), weights=(0.5, 0.5), steps=30)
    initial = float(opt._initial_energy)
    best = float("inf")
    for _ in range(30):
        opt.step()
        best = min(best, float(opt._best_energy))
    assert best <= initial + 1e-6
    assert float(opt._best_energy) <= initial + 1e-6


def test_saved_png_corresponds_to_best_indices(tmp_path):
    """The saved PNG must reflect best indices, not current logits."""
    opt = _optimizer(17, 19, kernels=(3, 7), weights=(0.5, 0.5), steps=10)
    for _ in range(10):
        opt.step()
    best = opt.best_indices_numpy()
    out = tmp_path / "out.png"
    gradient.write_palette_png(best, out)
    from PIL import Image

    with Image.open(out) as handle:
        array = np.asarray(handle.convert("RGB"))
    expected = np.take(np.array(PALETTE_RGB_255, dtype=np.uint8), best, axis=0)
    assert np.array_equal(array, expected)


def test_coverage_mode_can_select_a_zero_coverage_ink():
    """Coverage mode may select an ink whose original unfloored coverage was 0.

    The residual logits are unconstrained: nothing ties the argmax to the
    original coverage support, so a pixel whose raw mix used none of an ink can
    still be moved onto it by a large enough residual. This is the intended
    distinction from threshold mode.
    """
    opt = _optimizer(17, 19, kernels=(3, 7), weights=(0.5, 0.5))
    raw_coverage = _coverage(opt.energy.target_linear)
    zero_inks = (raw_coverage == 0.0).any(-1)
    if not bool(zero_inks.any()):
        pytest.skip("no zero-coverage ink in this target")
    row, col = torch.nonzero(zero_inks)[0].tolist()
    ink = int(torch.nonzero(raw_coverage[row, col] == 0.0)[0])
    # A large residual on that ink must move the argmax onto it.
    with torch.no_grad():
        opt.residual[row, col, ink] += 10.0
    _, hard = opt._soft_and_hard(opt.current_tau())
    assert int(hard[row, col]) == ink


def test_threshold_mode_cannot_leave_fixed_coverage_support():
    """Threshold mode must stay within its fixed per-pixel coverage support."""
    opt = _optimizer(
        17, 19, kernels=(3, 7), weights=(0.5, 0.5), parameterization="threshold",
        steps=20,
    )
    raw_coverage = _coverage(opt.energy.target_linear)
    support = raw_coverage > 0.0
    for _ in range(20):
        opt.step()
    current = opt.current_indices_numpy()
    # Every selected ink must have had nonzero raw coverage.
    for row in range(17):
        for col in range(19):
            assert support[row, col, current[row, col]]


# ---------------------------------------------------------------------------
# Resume and integration
# ---------------------------------------------------------------------------
def _meta(opt: gradient.GradientOptimizer) -> dict:
    return {
        "source_path": "test.jpg",
        "source_hash": "test-hash",
        "shape": (opt.energy.height, opt.energy.width),
        "settings": opt.settings.as_dict(),
    }


def test_state_round_trip_preserves_everything(tmp_path):
    opt = _optimizer(17, 19, kernels=(3, 7), weights=(0.5, 0.5), steps=10)
    for _ in range(3):
        opt.step()
    state = opt.state(**_meta(opt))
    path = tmp_path / "out.gradient.pt"
    gradient.save_state(path, state)
    loaded = gradient.load_state(path)
    gradient.validate_state(
        loaded,
        source_hash="test-hash",
        shape=(17, 19),
        settings=opt.settings.as_dict(),
    )

    resumed = _optimizer(17, 19, kernels=(3, 7), weights=(0.5, 0.5), steps=10)
    resumed.restore(loaded)
    assert resumed.step_count == opt.step_count
    assert resumed.learning_rate == pytest.approx(opt.learning_rate)
    assert torch.equal(resumed.residual.data, opt.residual.data)
    assert torch.equal(resumed.best_indices, opt.best_indices)
    assert resumed.stats.best_energy == pytest.approx(opt.stats.best_energy)

    # The very next step must match an uninterrupted continuation.
    opt.step()
    resumed.step()
    assert torch.equal(resumed.residual.data, opt.residual.data)
    assert torch.equal(resumed.best_indices, opt.best_indices)


def test_validate_state_rejects_mismatches():
    opt = _optimizer(17, 19, kernels=(3, 7), weights=(0.5, 0.5))
    state = opt.state(**_meta(opt))
    with pytest.raises(ValueError):
        gradient.validate_state(state, source_hash="different")
    with pytest.raises(ValueError):
        gradient.validate_state(state, shape=(1, 2))
    with pytest.raises(ValueError):
        gradient.validate_state(state, settings={"luma_weight": 99.0})
    bad_palette = dict(state)
    bad_palette["palette_hash"] = "wrong"
    with pytest.raises(ValueError):
        gradient.validate_state(bad_palette)
    bad_version = dict(state)
    bad_version["version"] = 999
    with pytest.raises(ValueError):
        gradient.validate_state(bad_version)
    bad_param = dict(state)
    bad_param["parameterization_version"] = "old"
    with pytest.raises(ValueError):
        gradient.validate_state(bad_param)


def test_batch_interruption_writes_valid_artifacts(tmp_path):
    """A batch run that is interrupted still writes a PNG and resume state."""
    opt = _optimizer(17, 19, kernels=(3, 7), weights=(0.5, 0.5), steps=0)
    out = tmp_path / "out.png"
    state_path = tmp_path / "out.png.gradient.pt"
    # Simulate an interruption after a few steps by saving artifacts directly.
    for _ in range(3):
        opt.step()
    gradient.save_artifacts(opt, out, state_path, _meta(opt))
    assert out.exists() and state_path.exists()
    from PIL import Image

    with Image.open(out) as handle:
        array = np.asarray(handle.convert("RGB"))
    allowed = np.array(PALETTE_RGB_255, dtype=np.uint8)
    for pixel in array.reshape(-1, 3):
        assert any(np.array_equal(pixel, entry) for entry in allowed)
    loaded = gradient.load_state(state_path)
    assert loaded["best_indices"].shape == (17, 19)


def test_reset_restores_best_logits_when_current_diverges():
    """When the current energy drifts far above best, the logits reset to best."""
    opt = _optimizer(17, 19, kernels=(3, 7), weights=(0.5, 0.5), steps=50)
    best_logits = opt._best_logits.clone()
    # Corrupt the residual so the argmax changes and the hard energy rises.
    with torch.no_grad():
        opt.residual[..., 0] += 5.0
    opt._current_energy = opt._best_energy * 3.0
    opt.step()
    # The reset should have pulled the residual back toward the best logits.
    assert int(opt._reset_count.item()) >= 1
    assert torch.allclose(
        opt.log_prior + opt.residual, best_logits, atol=1e-3
    )


def test_reset_disabled_does_not_reset():
    """With reset_threshold=0 the optimizer never resets the logits."""
    opt = _optimizer(
        17, 19, kernels=(3, 7), weights=(0.5, 0.5), steps=10, reset_threshold=0.0
    )
    for _ in range(10):
        opt.step()
    assert int(opt._reset_count.item()) == 0


def test_noise_tau_zero_produces_no_noise():
    """With noise_tau=0 the residual logits are never perturbed."""
    opt = _optimizer(
        17, 19, kernels=(3, 7), weights=(0.5, 0.5), steps=5, noise_tau=0.0
    )
    assert opt.current_noise_std() == 0.0
    opt.step()
    # The residual stays finite and the noise std remains zero throughout.
    assert torch.isfinite(opt.residual).all()
    assert opt.current_noise_std() == 0.0


def test_noise_tau_positive_perturbs_residual():
    """With noise_tau>0 the residual logits change beyond the gradient step."""
    opt = _optimizer(
        17, 19, kernels=(3, 7), weights=(0.5, 0.5), steps=5, noise_tau=0.3
    )
    assert opt.current_noise_std() > 0.0
    # A large noise_tau with a tiny learning rate makes the noise dominate the
    # gradient update, so the residual must move.
    opt.learning_rate = 1e-9
    before = opt.residual.clone()
    opt.step()
    assert not torch.allclose(opt.residual, before, atol=1e-6)


def test_noise_std_anneals_to_zero():
    """The noise standard deviation decays to zero over the cooling steps."""
    opt = _optimizer(
        17, 19, kernels=(3, 7), weights=(0.5, 0.5), steps=10,
        noise_tau=0.3, noise_cooling_steps=10,
    )
    first = opt.current_noise_std()
    assert first > 0.0
    for _ in range(10):
        opt.step()
    assert opt.current_noise_std() == 0.0


def test_noise_std_constant_without_cooling():
    """Without cooling steps the noise standard deviation stays constant."""
    opt = _optimizer(
        17, 19, kernels=(3, 7), weights=(0.5, 0.5), steps=5,
        noise_tau=0.3, noise_cooling_steps=0,
    )
    first = opt.current_noise_std()
    for _ in range(5):
        opt.step()
    assert opt.current_noise_std() == first


def test_noise_generator_state_round_trips():
    """The generator state round-trips so a resume reproduces the noise."""
    opt = _optimizer(
        17, 19, kernels=(3, 7), weights=(0.5, 0.5), steps=5, noise_tau=0.3
    )
    state = opt.state()
    restored = _optimizer(
        17, 19, kernels=(3, 7), weights=(0.5, 0.5), steps=5, noise_tau=0.3
    )
    restored.restore(state)
    assert torch.equal(
        restored.generator.get_state(), opt.generator.get_state()
    )


def test_make_snapshot_produces_cpu_arrays():
    """The UI snapshot must be a CPU `(H, W, 3)` uint8 reconstruction."""
    opt = _optimizer(17, 19, kernels=(3, 7), weights=(0.5, 0.5), steps=3)
    for _ in range(3):
        opt.step()
    snap = gradient.make_snapshot(opt)
    assert snap.reconstruction.shape == (17, 19, 3)
    assert snap.reconstruction.dtype == np.uint8
    assert snap.preview.shape == (17, 19, 3)
    assert snap.indices.shape == (17, 19)
    assert snap.step == 3
