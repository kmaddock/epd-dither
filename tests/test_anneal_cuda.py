"""CUDA/Metal reference parity for the optional fused bilateral phase backends."""

import gc
import weakref
from contextlib import contextmanager, nullcontext
from types import ModuleType

import pytest
import torch

from dither import anneal, anneal_cuda, anneal_mps


@pytest.mark.parametrize(
    "platform,layout", [("win32", "bin"), ("win32", "bin/x64"), ("linux", "bin"),
                       ("win32", None)]
)
def test_cuda_loader_registers_runtime_dll_directories(monkeypatch, tmp_path, platform, layout):
    from torch.utils import cpp_extension

    if layout is not None:
        (tmp_path / layout).mkdir(parents=True)
    monkeypatch.setattr(anneal_cuda.sys, "platform", platform)
    monkeypatch.setattr(cpp_extension, "CUDA_HOME", str(tmp_path) if layout else None)
    monkeypatch.setenv("CUDA_HOME", str(tmp_path))
    active = []
    registered = []

    @contextmanager
    def add_dll_directory(directory):
        active.append(directory)
        registered.append(directory)
        try:
            yield
        finally:
            active.remove(directory)

    monkeypatch.setattr(anneal_cuda.os, "add_dll_directory", add_dll_directory, raising=False)
    expected = (
        [str(tmp_path / "bin"), *([str(tmp_path / "bin" / "x64")] if layout == "bin/x64" else [])]
        if platform == "win32" and layout else []
    )
    module = ModuleType("test_cuda_extension")

    def load(cuda_home):
        assert cuda_home == (str(tmp_path) if layout else None)
        assert active == expected
        return module

    monkeypatch.setattr(anneal_cuda, "_load_extension", load)
    assert anneal_cuda.load_extension.__wrapped__() is module
    assert registered == expected
    assert active == []


@pytest.mark.parametrize("explicit_override", [False, True])
def test_windows_cuda_toolkit_matches_pytorch(monkeypatch, tmp_path, explicit_override):
    from torch.utils import cpp_extension

    toolkit = tmp_path / "NVIDIA GPU Computing Toolkit" / "CUDA" / "v13.0"
    (toolkit / "bin").mkdir(parents=True)
    (toolkit / "bin" / "nvcc.exe").touch()
    old_toolkit = str(tmp_path / "v12.5")
    monkeypatch.setattr(anneal_cuda.sys, "platform", "win32")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(cpp_extension, "CUDA_HOME", old_toolkit)
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.delenv("CUDA_PATH_V13_0", raising=False)
    monkeypatch.delenv("CUDA_HOME", raising=False)
    if explicit_override:
        monkeypatch.setenv("CUDA_HOME", old_toolkit)
    monkeypatch.setattr(
        anneal_cuda.os, "add_dll_directory", lambda directory: nullcontext(),
        raising=False,
    )
    expected = old_toolkit if explicit_override else str(toolkit)
    module = ModuleType("test_cuda_extension")

    def load(cuda_home):
        assert cuda_home == expected
        assert cpp_extension.CUDA_HOME == expected
        return module

    monkeypatch.setattr(anneal_cuda, "_load_extension", load)
    assert anneal_cuda.load_extension.__wrapped__() is module
    assert cpp_extension.CUDA_HOME == old_toolkit


@pytest.fixture(scope="module")
def extension():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    module = anneal_cuda.load_extension()
    if module is None:
        pytest.skip("CUDA extension build toolchain unavailable")
    return module


@pytest.fixture(scope="module", params=["cuda", "mps"])
def backend(request):
    device = request.param
    if device == "cuda":
        return device, request.getfixturevalue("extension")
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        pytest.skip("MPS shader API unavailable")
    module = anneal_mps.load_extension()
    assert module is not None, "Metal compilation failed"
    return device, module


@pytest.mark.parametrize("kernels", [(3,), (3, 7), (3, 7, 15), (31,), (3,) * 8])
@pytest.mark.parametrize("greedy,temperature", [(True, 0.0), (False, 0.0), (False, 0.01)])
def test_fused_phase_matches_reference(backend, kernels, greedy, temperature):
    device, extension = backend
    generator = torch.Generator(device=device).manual_seed(13)
    height, width = max(17, max(kernels) + 2), max(19, max(kernels) + 4)
    target = torch.rand((3, height, width), generator=generator, device=device) * 0.15
    target[:, :2, :2] = 0.0
    weights = tuple(1.0 / len(kernels) for _ in kernels)
    energy = anneal.ReconstructionEnergy(
        target, kernel_sizes=kernels, scale_weights=weights, bilateral=True
    )
    indices = torch.randint(
        6, (height, width), generator=generator, device=device, dtype=torch.int32
    )
    residuals = energy.pad_residual(energy.initial_residual(indices))
    packed_kernels = torch.stack(energy.kernels)
    packed_quadratic = torch.stack(energy.window_energy)
    for row_offset, col_offset in energy.phases():
        rows, cols = energy.phase_coords(row_offset, col_offset)
        count = rows.numel() * cols.numel()
        proposed = torch.randint(6, (count,), generator=generator, device=device, dtype=torch.int32)
        uniform = torch.rand(count, generator=generator, device=device)
        if count:
            uniform[0] = 0.0
        expected_delta = energy.tiled_delta(
            indices, row_offset, col_offset, proposed, residuals, padded=True, residual=True
        )
        expected_accept = (
            expected_delta <= 0.0 if greedy
            else anneal.metropolis_accept(expected_delta, temperature, uniform)
        )
        expected_indices = indices.clone()
        expected_residuals = [residual.clone() for residual in residuals]
        if count:
            energy.apply_phase(
                expected_residuals, expected_indices, rows, cols, proposed,
                expected_accept, (row_offset, col_offset), padded=True
            )
        delta, accepted = extension.bilateral_phase(
            residuals, indices, energy.padded_target, energy.palette_opponent.contiguous(),
            packed_kernels, packed_quadratic, energy.channel_weights,
            proposed, uniform, list(weights), row_offset, col_offset,
            energy.range_sigma, temperature, greedy
        )
        torch.testing.assert_close(delta, expected_delta, atol=2e-6, rtol=2e-5)
        assert torch.equal(accepted, expected_accept)
        assert torch.equal(indices, expected_indices)
        for actual, expected in zip(residuals, expected_residuals):
            torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-5)
    recomputed = energy.pad_residual(energy.initial_residual(indices))
    for actual, expected in zip(residuals, recomputed):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("greedy,temperature", [(True, 0.0), (False, 0.01)])
def test_alpha_stable_fused_phase_matches_reference(backend, greedy, temperature):
    device, extension = backend
    generator = torch.Generator(device=device).manual_seed(41)
    target = torch.rand((3, 33, 35), generator=generator, device=device) * 0.3
    energy = anneal.ReconstructionEnergy(target, hvs_model="alpha-stable")
    indices = torch.randint(
        6, (33, 35), generator=generator, device=device, dtype=torch.int32
    )
    residuals = energy.pad_residual(energy.initial_residual(indices))
    for row_offset, col_offset in [(0, 0), (0, 30), (30, 0), (30, 30), (15, 15)]:
        rows, cols = energy.phase_coords(row_offset, col_offset)
        count = rows.numel() * cols.numel()
        proposed = torch.randint(
            6, (count,), generator=generator, device=device, dtype=torch.int32
        )
        uniform = torch.rand(count, generator=generator, device=device)
        expected_delta = energy.tiled_delta(
            indices, row_offset, col_offset, proposed, residuals,
            padded=True, residual=True,
        )
        expected_accept = (
            expected_delta <= 0 if greedy
            else anneal.metropolis_accept(expected_delta, temperature, uniform)
        )
        expected_indices = indices.clone()
        expected_residuals = [value.clone() for value in residuals]
        energy.apply_phase(
            expected_residuals, expected_indices, rows, cols, proposed,
            expected_accept, (row_offset, col_offset), padded=True,
        )
        delta, accepted = extension.bilateral_phase(
            residuals, indices, residuals[0], energy.palette_opponent.contiguous(),
            torch.stack(energy.kernels), torch.stack(energy.window_energy),
            energy.channel_weights, proposed, uniform, [1.0], row_offset, col_offset,
            energy.range_sigma, temperature, greedy, use_range=False,
        )
        torch.testing.assert_close(delta, expected_delta, atol=2e-6, rtol=2e-5)
        assert torch.equal(accepted, expected_accept)
        assert torch.equal(indices, expected_indices)
        torch.testing.assert_close(residuals, expected_residuals, atol=2e-7, rtol=2e-5)
    torch.testing.assert_close(
        residuals, energy.pad_residual(energy.initial_residual(indices)),
        atol=2e-6, rtol=2e-5,
    )


def _session(target, indices, *, fused, greedy=False, graphs=False, model="bilateral"):
    settings = anneal.AnnealSettings(
        hvs_model=model, importance_sample=True, blue_noise_proposals=True,
        greedy=greedy, stochastic_weights=True
    )
    return anneal.Annealer(
        anneal.ReconstructionEnergy(target, hvs_model=model), settings,
        indices=indices, seed=11, sweeps=3, temperature=0.01, fused_bilateral=fused,
        cuda_graphs=graphs,
    )


def test_graph_runner_does_not_keep_finished_annealer_alive(monkeypatch):
    from dither.anneal_graph import BilateralPhaseGraphs

    monkeypatch.setattr(torch.cuda, "Stream", lambda *, device: None)
    target = torch.zeros((3, 23, 31), device="cpu")
    indices = torch.zeros((23, 31), device="cpu", dtype=torch.int32)
    session = _session(target, indices, fused=False)
    session._cuda_graph_runner = BilateralPhaseGraphs(session)
    session_ref = weakref.ref(session)
    runner_ref = weakref.ref(session._cuda_graph_runner)

    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        del session
        assert session_ref() is None
        assert runner_ref() is None
    finally:
        if gc_enabled:
            gc.enable()


@pytest.mark.parametrize("model", ["bilateral", "alpha-stable"])
@pytest.mark.parametrize("greedy", [False, True])
@pytest.mark.parametrize("graphs", [False, True])
def test_fused_annealer_rng_counters_and_resume(backend, model, greedy, graphs):
    device, extension = backend
    generator = torch.Generator(device=device).manual_seed(19)
    target = torch.rand((3, 23, 31), generator=generator, device=device) * 0.2
    indices = torch.randint(6, (23, 31), generator=generator, device=device, dtype=torch.int32)
    fused = _session(target, indices, fused=True, greedy=greedy, graphs=graphs, model=model)
    reference = _session(target, indices, fused=False, greedy=greedy, model=model)
    assert fused._bilateral_backend is extension
    if device == "mps":
        assert fused._bilateral_cuda is None
        assert not fused._cuda_graphs_enabled
    for _ in range(17):
        fused.run_phase()
        reference.run_phase()
    prefix_downhill = fused._downhill.item()
    prefix_uphill = fused._uphill.item()
    restored = _session(target, indices, fused=True, greedy=greedy, graphs=graphs, model=model)
    restored.restore(fused.state(
        source_path="cuda-test.png", source_hash="cuda-test", shape=tuple(indices.shape),
        settings=fused.settings.as_dict()
    ))
    for _ in range(fused.phase_count - 17 + 3):
        fused.run_phase()
        reference.run_phase()
        restored.run_phase()
    for session in (reference, restored):
        assert torch.equal(fused.indices, session.indices)
        assert torch.equal(fused._best_indices, session._best_indices)
        assert torch.equal(fused.generator.get_state(), session.generator.get_state())
        downhill_offset = prefix_downhill if session is restored else 0
        uphill_offset = prefix_uphill if session is restored else 0
        assert fused._downhill.item() == session._downhill.item() + downhill_offset
        assert fused._uphill.item() == session._uphill.item() + uphill_offset
        for actual, expected in zip(fused.padded_residual, session.padded_residual):
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    assert fused.stats.history == pytest.approx(reference.stats.history, rel=2e-5, abs=2e-6)


def test_cuda_cli_reference_switch():
    parser = anneal.build_parser()
    assert not parser.parse_args(["in.png"]).no_fused_bilateral
    assert parser.parse_args(["in.png", "--no-fused-bilateral"]).no_fused_bilateral
    assert parser.parse_args(["in.png", "--no-fused-hvs"]).no_fused_bilateral
    assert not parser.parse_args(["in.png"]).no_cuda_graphs
    assert parser.parse_args(["in.png", "--no-cuda-graphs"]).no_cuda_graphs


def test_build_failure_uses_reference(backend, monkeypatch):
    device, _ = backend
    monkeypatch.setattr(
        anneal_cuda if device == "cuda" else anneal_mps, "load_extension", lambda: None
    )
    target = torch.zeros((3, 17, 19), device=device)
    indices = torch.zeros((17, 19), device=device, dtype=torch.int32)
    session = _session(target, indices, fused=True)
    assert session._bilateral_backend is None
    session.run_phase()


def test_invalid_proposal_dtype_rejected(backend):
    device, extension = backend
    target = torch.zeros((3, 17, 19), device=device)
    energy = anneal.ReconstructionEnergy(
        target, kernel_sizes=(3,), scale_weights=(1.0,), bilateral=True
    )
    indices = torch.zeros((17, 19), device=device, dtype=torch.int32)
    rows, cols = energy.phase_coords(0, 0)
    count = rows.numel() * cols.numel()
    with pytest.raises(RuntimeError, match="int32"):
        extension.bilateral_phase(
            energy.pad_residual(energy.initial_residual(indices)), indices,
            energy.padded_target, energy.palette_opponent.contiguous(),
            torch.stack(energy.kernels), torch.stack(energy.window_energy), energy.channel_weights,
            torch.zeros(count, device=device, dtype=torch.int64),
            torch.zeros(count, device=device), [1.0], 0, 0, 0.1, 0.01, False
        )


@pytest.mark.parametrize("cuda,mps,expected", [(True, True, "cuda"), (False, True, "mps"),
                                             (False, False, "cpu")])
def test_auto_device_selects_accelerator(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(torch.mps, "is_available", lambda: mps, raising=False)
    calls = []
    monkeypatch.setattr(anneal, "_run_image", lambda args, device: calls.append(device) or 0)
    assert anneal.main(["in.png", "--batch"]) == 0
    assert calls == [torch.device(expected)]


def test_metal_compile_failure_falls_back(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    def fail(source):
        raise RuntimeError("injected compile failure")

    monkeypatch.setattr(torch.mps, "compile_shader", fail, raising=False)
    with pytest.warns(UserWarning, match="injected compile failure"):
        assert anneal_mps.load_extension.__wrapped__() is None


def test_missing_metal_api_falls_back(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.delattr(torch.mps, "compile_shader", raising=False)
    with pytest.warns(UserWarning, match="lacks torch.mps.compile_shader"):
        assert anneal_mps.load_extension.__wrapped__() is None


def test_device_controls_match_reference(backend):
    device, extension = backend
    target = torch.zeros((3, 5, 7), device=device)
    energy = anneal.ReconstructionEnergy(
        target, kernel_sizes=(3,), scale_weights=(1.0,), bilateral=True
    )
    for weight, temperature, row_offset in [(1.0, 0.0, 0), (0.25, 1.0, 1)]:
        indices = torch.zeros((5, 7), device=device, dtype=torch.int32)
        residuals = energy.pad_residual(energy.initial_residual(indices))
        rows, cols = energy.phase_coords(row_offset, 0)
        count = rows.numel() * cols.numel()
        proposed = torch.ones(count, device=device, dtype=torch.int32)
        uniform = torch.full((count,), 0.5, device=device)
        controls = torch.tensor([weight, temperature, float(row_offset), 0.0], device=device)
        energy.set_active_weights((weight,), energy.true_channel_weights)
        expected = energy.tiled_delta(indices, row_offset, 0, proposed, residuals, padded=True)
        delta, accepted = extension.bilateral_phase(
            residuals, indices, energy.padded_target, energy.palette_opponent.contiguous(),
            torch.stack(energy.kernels), torch.stack(energy.window_energy), energy.channel_weights,
            proposed, uniform, [0.0], 0, 0, energy.range_sigma, 0.0, False, controls
        )
        torch.testing.assert_close(delta, expected, atol=2e-6, rtol=2e-5)
        assert torch.equal(accepted, anneal.metropolis_accept(expected, temperature, uniform))
        torch.testing.assert_close(
            residuals, energy.pad_residual(energy.initial_residual(indices)), atol=2e-6, rtol=2e-5
        )


def test_empty_phase_and_greedy_without_uniform(backend):
    device, extension = backend
    target = torch.zeros((3, 3, 3), device=device)
    palette = torch.zeros((6, 3), device=device)
    kernels = torch.full((1, 3, 3), 1.0 / 9.0, device=device)
    quadratic = torch.ones((1, 1, 1), device=device)
    channels = torch.ones(3, device=device)
    indices = torch.zeros((1, 1), device=device, dtype=torch.int32)
    for offset in (0, 2):
        count = int(offset == 0)
        delta, accepted = extension.bilateral_phase(
            [target.clone()], indices, target, palette, kernels, quadratic, channels,
            torch.zeros(count, device=device, dtype=torch.int32), torch.empty(0, device=device),
            [1.0], offset, offset, 0.1, 0.01, True,
        )
        assert delta.numel() == accepted.numel() == count
        assert accepted.all().item()


def test_device_controls_change_graph_weights_and_temperature(extension):
    target = torch.zeros((3, 17, 19), device="cuda")
    energy = anneal.ReconstructionEnergy(
        target, kernel_sizes=(3,), scale_weights=(1.0,), bilateral=True
    )
    indices = torch.zeros((17, 19), device="cuda", dtype=torch.int32)
    residuals = energy.pad_residual(energy.initial_residual(indices))
    base = [residual.clone() for residual in residuals]
    rows, cols = energy.phase_coords(0, 0)
    count = rows.numel() * cols.numel()
    proposed = torch.ones(count, device="cuda", dtype=torch.int32)
    uniform = torch.full((count,), 0.5, device="cuda")
    controls = torch.tensor([1.0, 0.0, 0.0, 0.0], device="cuda")
    kernels = torch.stack(energy.kernels)
    quadratic = torch.stack(energy.window_energy)
    palette = energy.palette_opponent.contiguous()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        delta, accepted = extension.bilateral_phase(
            residuals, indices, energy.padded_target, palette, kernels, quadratic,
            energy.channel_weights, proposed, uniform, [0.0], 0, 0,
            energy.range_sigma, 0.0, False, controls
        )
    for weight, temperature, row_offset in [(1.0, 0.0, 0), (0.25, 1.0, 1)]:
        indices.zero_()
        for residual, initial in zip(residuals, base):
            residual.copy_(initial)
        controls.copy_(torch.tensor([weight, temperature, row_offset, 0.0], device="cuda"))
        energy.set_active_weights((weight,), energy.true_channel_weights)
        expected = energy.tiled_delta(indices, row_offset, 0, proposed, residuals, padded=True)
        graph.replay()
        torch.testing.assert_close(delta, expected, atol=2e-6, rtol=2e-5)
        assert torch.equal(accepted, anneal.metropolis_accept(expected, temperature, uniform))
        assert accepted.all().item() == (temperature > 0.0)
        expected_indices = torch.zeros_like(indices)
        expected_residuals = [initial.clone() for initial in base]
        shifted_rows, shifted_cols = energy.phase_coords(row_offset, 0)
        energy.apply_phase(
            expected_residuals, expected_indices, shifted_rows, shifted_cols,
            proposed, accepted, (row_offset, 0), padded=True
        )
        assert torch.equal(indices, expected_indices)
        for actual, expected in zip(residuals, expected_residuals):
            torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-5)


@pytest.mark.parametrize("greedy", [False, True])
@pytest.mark.parametrize("stochastic", [False, True])
def test_graph_annealer_matches_eager_across_sweeps(extension, greedy, stochastic):
    generator = torch.Generator(device="cuda").manual_seed(19)
    target = torch.rand((3, 23, 31), generator=generator, device="cuda") * 0.2
    indices = torch.randint(6, (23, 31), generator=generator, device="cuda", dtype=torch.int32)
    graphed = _session(target, indices, fused=True, greedy=greedy, graphs=True)
    eager = _session(target, indices, fused=True, greedy=greedy, graphs=False)
    for session in (graphed, eager):
        session.stochastic_weights = stochastic
        session._set_sweep_weights(0)
    pointers = (graphed._current_energy.data_ptr(), graphed._best_energy.data_ptr())
    for phase_index in range(2 * graphed.phase_count + 3):
        graphed.run_phase()
        eager.run_phase()
        if phase_index < 8 or phase_index % graphed.phase_count == 0:
            assert torch.equal(graphed.indices, eager.indices)
            assert torch.equal(graphed.generator.get_state(), eager.generator.get_state())
    assert not graphed._cuda_graph_runner.disabled
    assert len(graphed._cuda_graph_runner.graphs) == 4
    assert pointers == (graphed._current_energy.data_ptr(), graphed._best_energy.data_ptr())
    assert torch.equal(graphed.indices, eager.indices)
    assert torch.equal(graphed._best_indices, eager._best_indices)
    assert graphed._downhill.item() == eager._downhill.item()
    assert graphed._uphill.item() == eager._uphill.item()
    assert graphed.stats.history == eager.stats.history
    for actual, expected in zip(graphed.padded_residual, eager.padded_residual):
        torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("importance,blue_noise", [(False, False), (False, True), (True, False)])
def test_graph_proposal_rng_variants(extension, importance, blue_noise):
    generator = torch.Generator(device="cuda").manual_seed(23)
    target = torch.rand((3, 17, 19), generator=generator, device="cuda") * 0.2
    indices = torch.randint(6, (17, 19), generator=generator, device="cuda", dtype=torch.int32)
    settings = anneal.AnnealSettings(
        kernel_sizes=(3,), scale_weights=(1.0,), bilateral=True, greedy=False,
        importance_sample=importance, blue_noise_proposals=blue_noise,
    )
    energy = anneal.ReconstructionEnergy(
        target, kernel_sizes=(3,), scale_weights=(1.0,), bilateral=True
    )
    graphed = anneal.Annealer(energy, settings, indices=indices, temperature=0.01, cuda_graphs=True)
    eager = anneal.Annealer(energy, settings, indices=indices, temperature=0.01, cuda_graphs=False)
    for _ in range(2 * graphed.phase_count):
        graphed.run_phase()
        eager.run_phase()
        assert torch.equal(graphed.indices, eager.indices)
        assert torch.equal(graphed.generator.get_state(), eager.generator.get_state())
    assert not graphed._cuda_graph_runner.disabled
    assert graphed._downhill.item() == eager._downhill.item()
    assert graphed._uphill.item() == eager._uphill.item()


def test_graph_restore_invalidates_captured_buffers(extension):
    target = torch.zeros((3, 23, 31), device="cuda")
    indices = torch.zeros((23, 31), device="cuda", dtype=torch.int32)
    graphed = _session(target, indices, fused=True, graphs=True)
    eager = _session(target, indices, fused=True, graphs=False)
    graphed.run_phases(3)
    checkpoint = graphed.state(
        source_path="graph-test.png", source_hash="graph-test", shape=tuple(indices.shape),
        settings=graphed.settings.as_dict(),
    )
    old_runner = graphed._cuda_graph_runner
    graphed.restore(checkpoint)
    eager.restore(checkpoint)
    assert graphed._cuda_graph_runner is None
    for _ in range(10):
        graphed.run_phase()
        eager.run_phase()
    assert graphed._cuda_graph_runner is not old_runner
    assert not graphed._cuda_graph_runner.disabled
    assert torch.equal(graphed.indices, eager.indices)
    assert torch.equal(graphed.generator.get_state(), eager.generator.get_state())


def test_graph_warmup_failure_restores_state_before_fallback(extension, monkeypatch):
    from dither.anneal_graph import BilateralPhaseGraphs

    target = torch.zeros((3, 23, 31), device="cuda")
    indices = torch.zeros((23, 31), device="cuda", dtype=torch.int32)
    graphed = _session(target, indices, fused=True, graphs=True)
    eager = _session(target, indices, fused=True, graphs=False)
    original = BilateralPhaseGraphs._core

    def failing_core(self, *args):
        original(self, *args)
        raise RuntimeError("injected warmup failure")

    monkeypatch.setattr(BilateralPhaseGraphs, "_core", failing_core)
    with pytest.warns(UserWarning, match="using eager phases"):
        graphed.run_phase()
    for _ in range(5):
        graphed.run_phase()
    eager.run_phases(6)
    assert graphed._cuda_graph_runner.disabled
    assert torch.equal(graphed.indices, eager.indices)
    assert torch.equal(graphed.generator.get_state(), eager.generator.get_state())
    assert graphed._downhill.item() == eager._downhill.item()
    assert graphed._uphill.item() == eager._uphill.item()
    for actual, expected in zip(graphed.padded_residual, eager.padded_residual):
        torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)


def test_graph_replay_on_nondefault_stream(extension):
    generator = torch.Generator(device="cuda").manual_seed(29)
    target = torch.rand((3, 23, 31), generator=generator, device="cuda") * 0.2
    indices = torch.randint(6, (23, 31), generator=generator, device="cuda", dtype=torch.int32)
    graphed = _session(target, indices, fused=True, graphs=True)
    eager = _session(target, indices, fused=True, graphs=False)
    caller = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    stream.wait_stream(caller)
    with torch.cuda.stream(stream):
        graphed.run_phases(12)
    caller.wait_stream(stream)
    eager.run_phases(12)
    assert not graphed._cuda_graph_runner.disabled
    assert torch.equal(graphed.indices, eager.indices)
    assert torch.equal(graphed.generator.get_state(), eager.generator.get_state())
    assert graphed._downhill.item() == eager._downhill.item()
    assert graphed._uphill.item() == eager._uphill.item()
    for actual, expected in zip(graphed.padded_residual, eager.padded_residual):
        torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)
