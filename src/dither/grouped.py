"""Grouped-pixel move geometry for the annealing ditherer.

`anneal.py` proposes one ink per pixel on a lattice of `window` apart, which is
what lets the window sum be a reshape instead of a gather. This module adds the
alternative of moving *groups* of adjacent pixels together -- a swap, a
transposition, or a re-randomised block -- and gives the exact joint energy
delta for such a move.

It is deliberately free of any dependency on `anneal.py` (the layout tables and
the delta maths are plain functions over a duck-typed energy object), so
`anneal.py` can import it without a cycle. `dither/moves.py` re-exports it for
standalone experiments.

The maths
---------
The objective is a fixed quadratic form in the ink indicators, so the energy
change of a group of simultaneous pixel moves is exactly

    dE = sum_s w_s sum_c wc_c sum_{p in frame}
             [ 2 R_sc(p) dB_sc(p) + dB_sc(p)^2 ]

with `dB_sc(p) = sum_m k_s(p - x_m) D_mc` the group's change field, `k_s` the
scale's blur, `D_m` each member's opponent-space ink change, and `R_sc` the
current residual. That is the same form `anneal.tiled_delta` evaluates for a
single pixel, generalised from a pixel to a group: build the group's change
field inside one tile, then take the two inner products.

It is written this way rather than as a table of kernel autocorrelations because
the offset-only form is *wrong* at the frame border. The objective zero-pads its
blur, so a kernel is truncated at the frame edge and the interaction between two
pixels then depends on where they are, not just how far apart. Reading the
linear term from the padded residual makes it correct automatically; the
quadratic term is masked to the frame explicitly, because the padding truncates
each kernel.

Group independence
------------------
`anneal.py` hinges on a phase's pixels being exactly `window = 2r + 1` apart so
their supports are disjoint and the per-pixel deltas add. A group is
`window - 1` wide in the worst case, so the same argument needs a slightly wider
lattice, `pitch = window + max_member_offset`: a group's footprint then stays
inside its own tile and neighbouring groups stay independent. The pair layouts
keep `pitch = window`; the quad pays one extra pixel. That costs about 12% of
the per-phase pixel count, which is the price of moving several pixels at once
without giving up exactness.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Move sets
# ---------------------------------------------------------------------------
SINGLE = "single"
PAIR_SWAP = "pair-swap"
PAIR_RANDOM = "pair-random"
QUAD_TRANSPOSE = "quad-transpose"
QUAD_SWAP = "quad-swap"
QUAD_RANDOM = "quad-random"
QUAD_ORIENTED_RANDOM = "quad2-random"

MOVE_SETS = (
    SINGLE,
    PAIR_SWAP,
    PAIR_RANDOM,
    QUAD_TRANSPOSE,
    QUAD_SWAP,
    QUAD_RANDOM,
    QUAD_ORIENTED_RANDOM,
)

# Member offsets relative to a group's origin, as (row, column) pixel steps.
LAYOUTS: dict[str, tuple[tuple[int, int], ...]] = {
    "single": ((0, 0),),
    "pair": ((0, 0), (0, 1)),
    "quad": ((0, 0), (0, 1), (1, 0), (1, 1)),
}

# Every orientation an `oriented` move set may draw from. For the quad the four
# rotations are listed so that both the row-wise and the column-wise pairing are
# reachable, rather than only one diagonal.
ORIENTATIONS: dict[str, tuple[tuple[tuple[int, int], ...], ...]] = {
    "pair": (
        ((0, 0), (0, 1)),
        ((0, 0), (1, 0)),
        ((0, 0), (1, 1)),
        ((0, 1), (1, 0)),
    ),
    "quad": (
        ((0, 0), (0, 1), (1, 0), (1, 1)),
        ((0, 0), (1, 0), (0, 1), (1, 1)),
        ((1, 0), (0, 0), (1, 1), (0, 1)),
        ((0, 1), (1, 1), (0, 0), (1, 0)),
    ),
}

# Each move set's `(layout, rule, oriented)`. The rule decides how the group's
# inks are proposed: `none` is the single-pixel baseline (one ink per pixel),
# `transpose` swaps exactly two members, `permute` permutes them all, and
# `random` redraws each member from the other inks.
#
# `transpose` is the literal "swap a pair of adjacent pixels" move. It matters
# that it stays a *small* perturbation: `permute` on a four-pixel group redraws
# every ink in the block, which measures as a much worse move than swapping two
# of them and leaving the rest alone.
MOVE_RULES: dict[str, tuple[str, str, bool]] = {
    SINGLE: ("single", "none", False),
    PAIR_SWAP: ("pair", "transpose", False),
    PAIR_RANDOM: ("pair", "random", False),
    QUAD_TRANSPOSE: ("quad", "transpose", False),
    QUAD_SWAP: ("quad", "permute", False),
    QUAD_RANDOM: ("quad", "random", False),
    QUAD_ORIENTED_RANDOM: ("quad", "random", True),
}


def move_rule(move_set: str) -> tuple[str, str, bool]:
    """`(layout, rule, oriented)` for a move set, validating the name."""
    try:
        return MOVE_RULES[move_set]
    except KeyError:
        raise ValueError(
            f"unknown move set {move_set!r}; expected one of {', '.join(MOVE_SETS)}"
        ) from None


def candidate_layouts(move_set: str) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Every layout the move set may use, across its orientations."""
    layout, _, oriented = move_rule(move_set)
    if oriented:
        return ORIENTATIONS[layout]
    return (LAYOUTS[layout],)


def max_extent(layout: tuple[tuple[int, int], ...]) -> int:
    """The largest row or column offset in a layout."""
    return max(max(row for row, _ in layout), max(col for _, col in layout))


def pitch_for(energy, move_set: str) -> int:
    """The phase lattice spacing this move set needs.

    Fixed across the set's orientations so the lattice never changes shape
    mid-run, which keeps the phase count (and so the temperature schedule) stable.
    """
    extent = max(max_extent(layout) for layout in candidate_layouts(move_set))
    return energy.window + extent


def tile_kernels_for(energy, pitch: int) -> list[torch.Tensor]:
    """Each kernel zero-padded up to `pitch`, so a tile reshape is gapless.

    At `pitch == window` this is the kernel itself, which is why the
    single-pixel path is bit-identical to `anneal.py`'s existing tiling.
    """
    pad = pitch - energy.window
    if pad == 0:
        return [kernel for kernel in energy.kernels]
    return [F.pad(kernel, (0, pad, 0, pad)) for kernel in energy.kernels]


# ---------------------------------------------------------------------------
# Lattice
# ---------------------------------------------------------------------------
def phase_grid(
    energy,
    pitch: int,
    row0: int,
    col0: int,
    max_row: int,
    max_col: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The group origins one phase covers, as `(rows, cols)`.

    A group's outermost member reaches `max_row`/`max_col` past its origin and
    the tiling reads a full `pitch`-wide tile at every origin, so the origin
    count is bounded by the *padded* frame:

        R = (H + 2r - row0 - max_row) // pitch

    At `pitch = window` and `max_row = 0` this is exactly
    `ceil((H - row0) / window)`, so the single-pixel case reproduces
    `anneal.py`'s `phase_coords`.
    """
    rows_count = (energy.height + 2 * energy.radius - row0 - max_row) // pitch
    cols_count = (energy.width + 2 * energy.radius - col0 - max_col) // pitch
    rows = row0 + pitch * torch.arange(
        max(rows_count, 0), device=energy.device, dtype=torch.int32
    )
    cols = col0 + pitch * torch.arange(
        max(cols_count, 0), device=energy.device, dtype=torch.int32
    )
    return rows, cols


# ---------------------------------------------------------------------------
# Proposals
# ---------------------------------------------------------------------------
def propose_group(
    current: torch.Tensor,
    move_set: str,
    generator: torch.Generator,
    *,
    distribution: torch.Tensor | None = None,
    pixel_flat: torch.Tensor | None = None,
    energy=None,
    variate: torch.Tensor | None = None,
) -> torch.Tensor:
    """`(k, R, C)` proposed inks for one phase from its `(k, R, C)` current inks.

    `transpose` swaps exactly two members, which is the literal adjacent-pair
    swap; `permute` draws a full permutation of the group; `random` redraws each
    member so it always differs from the ink in place.

    `variate` is the blue-noise proposal variate for the `random` rule, one per
    member pixel in the same flattened order as `pixel_flat`; the other rules
    are permutations of the inks already in place and so have no variate to
    spend.
    """
    _, rule, _ = move_rule(move_set)
    device = current.device
    members = current.shape[0]

    if rule == "transpose":
        if members < 2:
            return current.clone()
        # An ordered pair of distinct indices: draw `second` from `k - 1` and
        # shift it past `first` when it collides, which is uniform and needs no
        # rejection loop.
        shape = current.shape[1:]
        first = torch.randint(
            members, shape, generator=generator, device=device
        )
        second = torch.randint(
            members - 1, shape, generator=generator, device=device
        )
        second = second + (second >= first).long()
        proposed = current.clone()
        proposed.scatter_(
            0, first.unsqueeze(0), current.gather(0, second.unsqueeze(0))
        )
        proposed.scatter_(
            0, second.unsqueeze(0), current.gather(0, first.unsqueeze(0))
        )
        return proposed

    if rule == "permute":
        if members < 2:
            return current.clone()
        scores = torch.rand(current.shape, generator=generator, device=device)
        return current.gather(0, scores.argsort(dim=0))

    if rule == "random":
        if distribution is not None and pixel_flat is not None and energy is not None:
            # Imported here rather than at module scope: `sample_proposals` lives
            # in `anneal.py`, which imports this module.
            from .anneal import sample_proposals

            drawn = sample_proposals(
                distribution,
                pixel_flat.reshape(-1),
                current.reshape(-1),
                generator,
                variate=variate,
            )
            return drawn.reshape(current.shape)
        # Imported here rather than at module scope, for the same reason.
        from .anneal import uniform_proposals

        return uniform_proposals(current, generator, variate=variate)

    raise ValueError(f"move set {move_set!r} has no grouped proposal rule")


# ---------------------------------------------------------------------------
# Exact joint delta
# ---------------------------------------------------------------------------
def joint_group_delta(
    energy,
    indices: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    pitch: int,
    proposed: torch.Tensor,
    padded_residual: Sequence[torch.Tensor],
    members: tuple[tuple[int, int], ...],
) -> torch.Tensor:
    """Exact joint energy delta of moving every group in one phase.

    This is the whole point of the module: the members of a group are scored
    *together*, so the interaction between them is accounted for exactly rather
    than approximated. It is `anneal.tiled_delta` generalised from a pixel to a
    patch.

    Two details make it exact where a table of kernel autocorrelations is not:

    * The linear term reads the *padded* residual, which is zero outside the
      frame, so summing it over the whole tile is already restricted to the
      frame.
    * The quadratic term is masked to the frame explicitly, because the
      objective's zero padding truncates each kernel at the border. An
      offset-only interaction weight assumes both windows are fully in frame and
      is therefore wrong within `radius` pixels of an edge.

    Under `bilateral` the tap weights vary per pixel, so the change field is
    built from the guided weights instead of the kernel. For taps that fall
    outside the frame the guided weight is already zero (the guided weight is
    the padded kernel times a range weight), which is the same truncation the
    Gaussian path gets from the mask.

    Args:
        rows, cols: `(R,)` and `(C,)` group origins, `pitch` apart.
        proposed: `(k, R, C)` proposed inks, one plane per group member.
        padded_residual: the maintained per-scale residuals, zero-padded.
        members: the member offsets, in the same order as `proposed`.

    Returns:
        `(R * C,)` float tensor of the exact joint delta, row-major.
    """
    rows_out, cols_out = rows.numel(), cols.numel()
    groups = rows_out * cols_out
    if groups == 0:
        return torch.zeros(0, device=energy.device, dtype=energy.dtype)

    radius, window = energy.radius, energy.window
    count = len(members)
    # `(k, G)` absolute member coordinates, flattened row-major over the phase.
    member_rows = (
        torch.stack([rows + row for row, _ in members], dim=0)[:, :, None]
        .expand(count, rows_out, cols_out)
        .reshape(count, groups)
    )
    member_cols = (
        torch.stack([cols + col for _, col in members], dim=0)[:, None, :]
        .expand(count, rows_out, cols_out)
        .reshape(count, groups)
    )
    current = indices[member_rows, member_cols]
    change = (
        energy.palette_opponent[proposed.reshape(count, groups)]
        - energy.palette_opponent[current]
    )  # (k, G, 3)

    # The tile's absolute coordinates, `(R, pitch)` and `(C, pitch)`. Group `g`
    # owns the tile starting at its origin minus the radius, so the frame mask
    # and the quadratic weight are both gathered on this same index space.
    offsets = torch.arange(pitch, device=energy.device)
    absolute_rows = rows[:, None] - radius + offsets[None, :]
    absolute_cols = cols[:, None] - radius + offsets[None, :]
    row_ok = (absolute_rows >= 0) & (absolute_rows < energy.height)
    col_ok = (absolute_cols >= 0) & (absolute_cols < energy.width)
    mask = (
        row_ok[:, None, :, None] & col_ok[None, :, None, :]
    ).reshape(groups, pitch, pitch)

    # Guided tap weights for every member, `(S, k, G)` indices into `(S, k*G,
    # W, W)`. Constant for the run, but only ever materialised for one phase.
    guided = None
    if energy.bilateral:
        guided = energy.guided_kernel_at(
            member_rows.reshape(-1), member_cols.reshape(-1)
        )

    channel_weight = energy.channel_weights.view(1, 3, 1, 1)
    row_start, col_start = int(rows[0]), int(cols[0])
    total = torch.zeros(groups, device=energy.device, dtype=energy.dtype)
    for scale, (weight, residual) in enumerate(
        zip(energy.scale_weights, padded_residual)
    ):
        # The group's change field: each member's tap weights placed at its
        # offset inside the group's tile, scaled by that member's ink change.
        field = torch.zeros(
            (groups, 3, pitch, pitch), device=energy.device, dtype=energy.dtype
        )
        for member, (member_row, member_col) in enumerate(members):
            if guided is not None:
                taps = guided[scale][member * groups : (member + 1) * groups]
            else:
                taps = energy.kernels[scale].view(1, window, window).expand(
                    groups, window, window
                )
            field[
                :, :, member_row : member_row + window, member_col : member_col + window
            ] += change[member][:, :, None, None] * taps.unsqueeze(1)
        # The residual over the same tiles. The padded buffer's frame starts at
        # `radius`, so absolute row `r` is padded row `r + radius`; a tile
        # starting at absolute `row_start - radius` therefore starts at padded
        # `row_start`.
        tiles = residual[
            :,
            row_start : row_start + rows_out * pitch,
            col_start : col_start + cols_out * pitch,
        ]
        tiles = (
            tiles.reshape(3, rows_out, pitch, cols_out, pitch)
            .permute(1, 3, 0, 2, 4)
            .reshape(groups, 3, pitch, pitch)
        )
        linear = 2.0 * (channel_weight * tiles * field).sum(dim=(1, 2, 3))
        # The quadratic term is `sum_p dB(p)^2` over the frame. It is *not*
        # `D^2 * Q_s(x)`: that collapse relies on the changed pixels having
        # disjoint supports, which is exactly what a group gives up. Masking to
        # the frame is what keeps it consistent with the objective's zero
        # padding, which truncates each kernel at the border.
        quadratic = (
            channel_weight * mask.unsqueeze(1) * field.square()
        ).sum(dim=(1, 2, 3))
        total = total + weight * (linear + quadratic)
    return total


# ---------------------------------------------------------------------------
# Applying an accepted group
# ---------------------------------------------------------------------------
def apply_group(
    energy,
    padded_residual: Sequence[torch.Tensor],
    indices: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    pitch: int,
    proposed: torch.Tensor,
    accepted: torch.Tensor,
    members: tuple[tuple[int, int], ...],
) -> None:
    """Scatter accepted group changes into the state and the reconstruction.

    Mirrors `anneal.apply_phase`: a group's members sit inside one `pitch`-wide
    tile and neighbouring groups are disjoint, so a whole lattice's contribution
    to each scale is one reshape-and-add. The only difference from the
    single-pixel path is that the tile carries every member's kernel rather than
    one, and under `bilateral` the tap weights vary per pixel.

    Rejected groups have their change zeroed on-device before the dense block
    expansion, so no host synchronization is needed to inspect the mask.
    """
    rows_out, cols_out = rows.numel(), cols.numel()
    groups = rows_out * cols_out
    if groups == 0:
        return
    radius, window = energy.radius, energy.window
    count = len(members)
    member_rows = (
        torch.stack([rows + row for row, _ in members], dim=0)[:, :, None]
        .expand(count, rows_out, cols_out)
        .reshape(count, groups)
    )
    member_cols = (
        torch.stack([cols + col for _, col in members], dim=0)[:, None, :]
        .expand(count, rows_out, cols_out)
        .reshape(count, groups)
    )
    current = indices[member_rows, member_cols]
    change = (
        energy.palette_opponent[proposed.reshape(count, groups)]
        - energy.palette_opponent[current]
    )  # (k, G, 3)
    change = change * accepted.reshape(1, groups, 1).to(energy.dtype)

    guided = None
    if energy.bilateral:
        guided = energy.guided_kernel_at(
            member_rows.reshape(-1), member_cols.reshape(-1)
        )

    # The tile's top-left in *padded* coordinates: absolute `row_start - radius`
    # maps to padded `row_start`, which is what the residual buffer is indexed
    # by.
    top, left = int(rows[0]), int(cols[0])
    for scale in range(len(energy.kernels)):
        # The phase's field, laid out as `(R, 3, pitch, C, pitch)` so that a
        # member's contribution scatters into its own offset *inside* every
        # tile. The block is flattened to `(3, R*pitch, C*pitch)` at the end,
        # which is the phase lattice's row-major ordering.
        field = torch.zeros(
            (rows_out, 3, pitch, cols_out, pitch),
            device=energy.device,
            dtype=energy.dtype,
        )
        for member, (member_row, member_col) in enumerate(members):
            if guided is not None:
                taps = guided[scale][member * groups : (member + 1) * groups]
            else:
                taps = energy.kernels[scale].view(1, window, window).expand(
                    groups, window, window
                )
            # Both operands are in group-row-major order, matching the tile
            # layout above.
            weight = taps.reshape(rows_out, cols_out, window, window)
            ink_change = change[member].reshape(rows_out, cols_out, 3)
            contribution = (
                weight[:, :, None, :, :] * ink_change[:, :, :, None, None]
            ).permute(0, 2, 3, 1, 4)  # (R, 3, W, C, W)
            field[
                :,
                :,
                member_row : member_row + window,
                :,
                member_col : member_col + window,
            ] += contribution
        flat = field.permute(1, 0, 2, 3, 4).reshape(
            3, rows_out * pitch, cols_out * pitch
        )
        # `top`/`left` are the tile's top-left in *padded* coordinates: absolute
        # `row_start - radius` maps to padded `row_start`. So field index `f` is
        # absolute row `top + f - radius`, and the frame (absolute `[0, H)`)
        # occupies padded `[radius, radius + H)`. Clip to it: the field reaches
        # past the frame for border phases, and the padding border must stay
        # zero for the zero-padded objective.
        r0 = max(0, radius - top)
        r1 = min(flat.shape[1], energy.height + radius - top)
        c0 = max(0, radius - left)
        c1 = min(flat.shape[2], energy.width + radius - left)
        if r1 <= r0 or c1 <= c0:
            continue
        padded_residual[scale][
            :, top + r0 : top + r1, left + c0 : left + c1
        ] += flat[:, r0:r1, c0:c1]

    # A rejected group keeps every member's current ink.
    accepted_2d = accepted.reshape(1, groups)
    settled = torch.where(
        accepted_2d.expand(count, groups), proposed.reshape(count, groups), current
    )
    indices[member_rows, member_cols] = settled.to(indices.dtype)
