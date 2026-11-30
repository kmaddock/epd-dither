"""Reusable CUDA graphs for fused bilateral single-pixel annealing."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .anneal import Annealer


class BilateralPhaseGraphs:
    """Cache independent graphs by lattice shape, with live device controls."""

    def __init__(self, annealer: Annealer) -> None:
        self.annealer = annealer
        self.controls = torch.empty(
            len(annealer.energy.kernels) + 3, device=annealer.device
        )
        self.stream = torch.cuda.Stream(device=annealer.device)
        self.graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self.sweep = -1
        self.disabled = False

    def _prepare_sweep(self) -> None:
        from .anneal import scheduled_temperature

        annealer = self.annealer
        if self.sweep == annealer.stats.sweep:
            return
        self.schedule = torch.tensor(
            [
                [
                    *annealer.energy.scale_weights,
                    scheduled_temperature(
                        annealer.t0, annealer.min_temperature_ratio,
                        annealer.stats.sweep * annealer.phase_count + phase_index,
                        annealer.cooling_phases,
                    ),
                    row_offset, col_offset,
                ]
                for phase_index, (row_offset, col_offset) in enumerate(annealer._phase_order)
            ],
            device=annealer.device, dtype=torch.float32,
        )
        self.sweep = annealer.stats.sweep

    @torch.no_grad()
    def _core(
        self, base_rows: torch.Tensor, base_cols: torch.Tensor,
        row_offset: int, col_offset: int,
    ) -> None:
        from .anneal import blue_noise_variate, sample_proposals, uniform_proposals

        annealer = self.annealer
        energy = annealer.energy
        pixel_rows = base_rows + self.controls[-2].to(torch.int32)
        pixel_cols = base_cols + self.controls[-1].to(torch.int32)
        current = annealer.indices[pixel_rows, pixel_cols]
        variate = (
            blue_noise_variate(annealer.blue_noise, pixel_rows, pixel_cols, annealer.generator)
            if annealer.blue_noise is not None else None
        )
        proposed = (
            sample_proposals(
                annealer.distribution, pixel_rows * energy.width + pixel_cols,
                current, annealer.generator, variate=variate,
            )
            if annealer.distribution is not None
            else uniform_proposals(current, annealer.generator, variate=variate)
        )
        uniform = (
            torch.empty(0, device=annealer.device) if annealer.greedy
            else torch.rand(current.numel(), generator=annealer.generator, device=annealer.device)
        )
        delta, accepted = annealer._bilateral_cuda.bilateral_phase(
            annealer.padded_residual, annealer.indices, annealer._fused_target,
            annealer._cuda_palette, annealer._cuda_kernels, annealer._cuda_quadratic,
            energy.channel_weights.contiguous(), proposed, uniform,
            list(energy.scale_weights), row_offset, col_offset,
            energy.range_sigma, 0.0, annealer.greedy, self.controls,
            use_range=energy.bilateral,
        )
        annealer._downhill.add_(((delta <= 0.0) & accepted).sum())
        annealer._uphill.add_(((delta > 0.0) & accepted).sum())
        annealer._current_energy.add_(torch.where(accepted, delta, 0.0).sum())
        if not annealer.stochastic_weights:
            improved = annealer._current_energy < annealer._best_energy
            annealer._best_energy.copy_(
                torch.where(improved, annealer._current_energy, annealer._best_energy)
            )
            if not annealer.greedy:
                annealer._best_indices.copy_(
                    torch.where(improved, annealer.indices, annealer._best_indices)
                )

    def _capture(self, row_offset: int, col_offset: int) -> torch.cuda.CUDAGraph:
        annealer = self.annealer
        energy = annealer.energy
        rows, cols = energy.phase_coords(row_offset, col_offset)
        shape = (rows.numel(), cols.numel())
        base_rows = (
            (rows - row_offset)[:, None].expand(shape).reshape(-1).contiguous()
        )
        base_cols = (
            (cols - col_offset)[None, :].expand(shape).reshape(-1).contiguous()
        )
        buffers = (
            annealer.indices, *annealer.padded_residual, annealer._best_indices,
            annealer._current_energy, annealer._best_energy,
            annealer._downhill, annealer._uphill,
        )
        saved = [buffer.clone() for buffer in buffers]
        generator_state = annealer.generator.get_state()
        caller = torch.cuda.current_stream(annealer.device)
        self.stream.wait_stream(caller)
        try:
            with torch.cuda.stream(self.stream):
                try:
                    for _ in range(3):
                        self._core(base_rows, base_cols, row_offset, col_offset)
                finally:
                    for buffer, initial in zip(buffers, saved):
                        buffer.copy_(initial)
        finally:
            caller.wait_stream(self.stream)
            annealer.generator.set_state(generator_state)
        graph = torch.cuda.CUDAGraph()
        graph.register_generator_state(annealer.generator)
        try:
            with torch.cuda.graph(graph, stream=self.stream):
                self._core(base_rows, base_cols, row_offset, col_offset)
        finally:
            caller.wait_stream(self.stream)
            annealer.generator.set_state(generator_state)
        graph._anneal_inputs = (base_rows, base_cols, *buffers)
        return graph

    def run_phase(self, row_offset: int, col_offset: int) -> bool:
        """Replay one phase, or return False if capture is unavailable."""
        if self.disabled:
            return False
        self._prepare_sweep()
        self.controls.copy_(self.schedule[self.annealer.stats.phase_index])
        rows, cols = self.annealer.energy.phase_coords(row_offset, col_offset)
        shape = (rows.numel(), cols.numel())
        graph = self.graphs.get(shape)
        if graph is None:
            try:
                graph = self._capture(row_offset, col_offset)
            except (RuntimeError, AttributeError) as error:
                self.disabled = True
                self.graphs.clear()
                warnings.warn(
                    f"annealing CUDA graphs unavailable ({error}); using eager phases",
                    stacklevel=2,
                )
                return False
            self.graphs[shape] = graph
        graph.replay()
        return True
