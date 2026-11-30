"""Classical dithering baselines.

These give a measurable quality floor that the NCA must beat:
- Floyd-Steinberg error diffusion in linear light.
- Ordered (Bayer) dithering.
- Blue-noise mask dithering.
- Layered dizzy dithering (Appelbe 2026), the one error-diffusion kernel that
  parallelises: a Feistel-style shuffle orders the pixels, and because a pixel's
  error only ever travels a pixel or two, the order can be flattened into
  layers that the GPU processes a whole layer at a time.

Error diffusion accumulates residual in linear light because that is how a
panel averages neighbouring colours; diffusing in sRGB or Lab makes the local
average systematically too bright (measured worst-case +10.9 and +23.1 L* on
flat neutral patches, against -0.6 for linear).

The ink is *chosen* in sRGB, which is a different question from where the
residual is carried. Lab selection collapses neutrals onto black and white --
CIELab weights the chroma axes about three times as heavily as lightness
relative to their ranges, so for a near-neutral pixel a chromatic ink is never
nearest. Measured on an L* 0-100 neutral ramp: 3 inks and 6.7% chromatic under
Lab selection, against 5 inks and 38-41% under sRGB, Oklab or linear.

`_floyd_steinberg_indices_numpy`, reachable as `floyd_steinberg_reference_indices`,
is the reference specification for every accelerated backend, which must match
it index for index, not merely look the same.

Usage:
    uv run python -m dither.baselines input.jpg --out output.png [--kernel ordered]
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ._cache import cache_dir

from .native import load_extension
from .palette import PALETTE_RGB_255, linear_to_oklab, linear_to_srgb, oklab_to_rgb, rgb_to_oklab, srgb_to_linear

if TYPE_CHECKING:
    import torch

PALETTE_NP = np.array(PALETTE_RGB_255, dtype=np.float32) / 255.0
PALETTE_LINEAR = srgb_to_linear(PALETTE_NP).astype(np.float32)
LUMA_WEIGHTS = np.array([0.2126729, 0.7151522, 0.0721750], dtype=np.float32)  # sRGB D65 Y
PALETTE_OKLAB = linear_to_oklab(PALETTE_LINEAR).astype(np.float32)

# Palette indices darkest to lightest. The halftone spot fills in this order, so the
# dark ink sits at the heart of the dot and grows outwards, as in AM screening.
_LUMINANCE_ORDER = np.argsort(PALETTE_LINEAR @ LUMA_WEIGHTS, kind="stable")

# Layered dizzy dithering seats the pixels in this many layers. With error
# travelling to the diagonals too, two pixels of a layer must sit a 3x3 lattice
# apart, so nine layers is the floor; sixteen is the article's doubling for
# diagonal propagation and leaves the pattern room to randomise.
DIZZY_LAYERS = 16

# The twenty-four pixels within a Chebyshev radius of two -- everyone whose
# write can race a pixel's own, and everyone it can race in turn, now that
# error reaches the diagonals as well as the straights.
_DIZZY_SQUARE = tuple(
    (dy, dx)
    for dy in (-2, -1, 0, 1, 2)
    for dx in (-2, -1, 0, 1, 2)
    if (dy, dx) != (0, 0)
)


def _nearest_palette_index(rgb: np.ndarray, palette: np.ndarray = PALETTE_NP) -> np.ndarray:
    """Return the nearest palette index for each pixel

    Args:
        rgb: (..., 3) sRGB float in [0, 1].

    Returns:
        (...) int array of palette indices.
    """
    single = rgb.ndim == 1
    if single:
        rgb = rgb[None, :]
    # (..., 1, 3) - (1, N, 3) -> (..., N)
    d = np.square(rgb[..., None, :] - palette[None, :, :]).sum(-1)
    idx = d.argmin(-1)
    if single:
        return idx.item()
    return idx

def _nearest_palette_index_linear(linear: np.ndarray) -> np.ndarray:
    """Return the nearest palette index for linear-light RGB."""
    return _nearest_palette_index(linear, PALETTE_LINEAR)

def _nearest_palette_index_oklab(lab: np.ndarray) -> np.ndarray:
    """Return the nearest palette index, perceptually judged in Oklab space."""
    return _nearest_palette_index(lab, PALETTE_OKLAB)


def floyd_steinberg(img: np.ndarray, palette: np.ndarray | None = None) -> np.ndarray:
    """Floyd-Steinberg error diffusion, linear residual and sRGB ink choice.

    Args:
        img: (H, W, 3) sRGB float in [0, 1].
        palette: optional ``(N, 3)`` sRGB palette in ``[0, 1]``. When ``None``
            the canonical e-ink palette is used (and the accelerated backend
            applies); a custom palette falls back to the pure-Python scan.

    Returns:
        (H, W, 3) palette-exact sRGB image.
    """
    if palette is None:
        return PALETTE_NP[floyd_steinberg_indices(img)]
    return palette[floyd_steinberg_indices(img, palette)]


def floyd_steinberg_indices(
    img: np.ndarray, palette: np.ndarray | None = None
) -> np.ndarray:
    """Palette indices chosen by Floyd-Steinberg for a (H, W, 3) sRGB image.

    Args:
        img: (H, W, 3) sRGB float in [0, 1].
        palette: optional ``(N, 3)`` sRGB palette in ``[0, 1]``. When ``None``
            the canonical e-ink palette is used (and the accelerated backend
            applies); a custom palette also runs through the accelerated
            backend when it is available, and otherwise falls back to the
            pure-Python scan.

    Returns:
        (H, W) uint8 palette indices in [0, N).
    """
    work = srgb_to_linear(np.asarray(img, dtype=np.float32)).astype(np.float32)
    if palette is None:
        palette_srgb = PALETTE_NP
        palette_linear = PALETTE_LINEAR
    else:
        palette_srgb = np.asarray(palette, dtype=np.float32)
        palette_linear = srgb_to_linear(palette_srgb).astype(np.float32)
    extension = load_extension()
    if extension is None:
        return _floyd_steinberg_indices_numpy(work, palette_linear, palette_srgb)
    import torch

    return extension.floyd_steinberg_indices(
        torch.from_numpy(np.ascontiguousarray(work)),
        torch.from_numpy(np.ascontiguousarray(palette_srgb)),
        torch.from_numpy(np.ascontiguousarray(palette_linear)),
    ).numpy()


def floyd_steinberg_reference_indices(img: np.ndarray) -> np.ndarray:
    """The pure-Python scan, bypassing any accelerated backend.

    Args:
        img: (H, W, 3) sRGB float in [0, 1].

    Returns:
        (H, W) uint8 palette indices in [0, len(PALETTE_NP)).
    """
    work = srgb_to_linear(np.asarray(img, dtype=np.float32)).astype(np.float32)
    return _floyd_steinberg_indices_numpy(work)


def _floyd_steinberg_indices_numpy(
    work: np.ndarray,
    palette_linear: np.ndarray = PALETTE_LINEAR,
    palette_srgb: np.ndarray = PALETTE_NP,
) -> np.ndarray:
    """Reference scan. The native kernel must agree with this index for index.

    Args:
        work: (H, W, 3) linear-light float.
        palette_linear: (N, 3) linear-light palette.
        palette_srgb: (N, 3) sRGB palette, in which the ink is chosen.
    """
    h, w, _ = work.shape
    work = work.copy()
    out = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            old = work[y, x]
            idx = _nearest_palette_index(linear_to_srgb(np.clip(old, 0.0, 1.0)), palette_srgb)
            out[y, x] = idx
            err = old - palette_linear[idx]
            # Floyd-Steinberg error diffusion weights
            if x + 1 < w:
                work[y, x + 1] += err * (7.0 / 16.0)
            if y + 1 < h:
                if x > 0:
                    work[y + 1, x - 1] += err * (3.0 / 16.0)
                work[y + 1, x] += err * (5.0 / 16.0)
                if x + 1 < w:
                    work[y + 1, x + 1] += err * (1.0 / 16.0)
    return out


_DIZZY_FEISTEL_ROUNDS = 8


def _feistel_hash(value: np.ndarray, key: int) -> np.ndarray:
    """A round function on 64-bit blocks: mix, then avalanche, unsigned.

    Unsigned arithmetic wraps, which is what a hash wants -- no value ever
    escapes the 64-bit block, and no input maps to itself in a visible pattern.
    """
    h = np.asarray(value, dtype=np.uint64)
    h = h * np.uint64(0x9E3779B97F4A7C15) + np.uint64(key & 0xFFFFFFFFFFFFFFFF)
    h ^= h >> np.uint64(33)
    h *= np.uint64(0xFF51AFD7ED558CCD)
    h ^= h >> np.uint64(33)
    return h


def _feistel_pixel_order(height: int, width: int, seed: int) -> np.ndarray:
    """A pseudo-random permutation of the pixel list, built by a Feistel cipher.

    Each pixel's coordinates are the two halves of a block. A round maps the
    block through `L += F(R)` then `R += G(L)`, each step a bijection in one
    half, so the composition of the rounds permutes the frame exactly once --
    a shuffle that never repeats a pixel and needs no table of coordinates.
    The rounds' keys all differ, which decorrelates the halves.

    Returns:
        (height, width) int32 array of flat pixel indices in shuffle order:
        element at flat position k is the k-th pixel the order visits.
    """
    ys, xs = np.mgrid[0:height, 0:width]
    left = xs.astype(np.uint64)
    right = ys.astype(np.uint64)
    w64, h64 = np.uint64(width), np.uint64(height)
    for round_index in range(_DIZZY_FEISTEL_ROUNDS):
        key_a = (seed * 0x100000001B3 + round_index * 2 + 1) & 0xFFFFFFFFFFFFFFFF
        key_b = (seed * 0x100000001B3 + round_index * 2 + 2) & 0xFFFFFFFFFFFFFFFF
        left = (left + _feistel_hash(right, key_a) % w64) % w64
        right = (right + _feistel_hash(left, key_b) % h64) % h64
    # The 64-bit cipher block collapses to a frame-sized flat index (< 2**32 for
    # any panel-resolution frame), so the returned order fits in int32.
    blocks = (right * w64 + left).astype(np.int32)  # each (row, col) pair once
    return np.argsort(blocks.ravel(), kind="stable").astype(np.int32).reshape(height, width)


def _dizzy_neighbourhood(mask: np.ndarray, y: int, x: int, wrap: bool) -> dict:
    """The layer assignments of the twenty-four pixels that race with (y, x).

    With error travelling to all eight neighbours, two pixels disturb the same
    accumulator exactly when their one-step neighbourhoods overlap -- that is,
    when they sit within a Chebyshev radius of two of each other. That 5x5
    square, less its centre, is the whole constraint: it is why the tightest
    packing seats a layer's pixels on a 3x3 lattice.
    """
    height, width = mask.shape
    found: dict[int, list[tuple[int, int]]] = {}
    for dy, dx in _DIZZY_SQUARE:
        ny, nx = y + dy, x + dx
        if wrap:
            ny %= height
            nx %= width
        elif not (0 <= ny < height and 0 <= nx < width):
            continue
        layer = mask[ny, nx]
        if layer >= 0:
            found.setdefault(int(layer), []).append((ny, nx))
    return found


def _dizzy_layer_mask_greedy(
    height: int, width: int, layers: int, tileable: bool, seed: int
) -> np.ndarray:
    """Seat every pixel in one of `layers` layers, no two racers sharing one.

    The pixels are visited in the Feistel-shuffled order from
    `_feistel_pixel_order` -- the same pseudo-random order vanilla dizzy
    dithering would scan -- and each takes the first layer, tried in random
    order, that none of its twenty-four racers has already claimed. Raster
    order would seat at most twelve of the twenty-four by the time a pixel is
    reached, so sixteen layers always leave room; the shuffle loses that
    guarantee on a scattered frame, and the pixels it strands are re-housed by
    the eviction chain below, which ousts a layer's lone occupant and settles
    the oustee the same way. A lone occupant always exists -- twenty-four
    racers cannot cover sixteen layers two deep -- and shuffling the layer
    order each step keeps two pixels from evicting each other forever.
    """
    rng = np.random.default_rng(seed)
    mask = np.full((height, width), -1, dtype=np.int8)

    unresolved = []
    # Visit pixels in shuffle order: element k is the k-th pixel to seat.
    for index in _feistel_pixel_order(height, width, seed).ravel():
        y, x = divmod(int(index), width)
        found = _dizzy_neighbourhood(mask, y, x, tileable)
        for layer in rng.permutation(layers):
            if int(layer) not in found:
                mask[y, x] = layer
                break
        else:
            unresolved.append((y, x))

    for y, x in unresolved:
        for _ in range(64 * layers):  # a safety net; the chains settle in a step or two
            found = _dizzy_neighbourhood(mask, y, x, tileable)
            free = [layer for layer in range(layers) if layer not in found]
            if free:
                mask[y, x] = free[rng.integers(len(free))]
                break
            singles = [layer for layer, cells in found.items() if len(cells) == 1]
            if not singles:  # unreachable at sixteen layers, but never loop forever
                mask[y, x] = min(found, key=lambda item: len(found[item]))
                break
            layer = singles[rng.integers(len(singles))]
            ny, nx = found[layer][0]
            mask[ny, nx] = -1
            mask[y, x] = layer
            y, x = ny, nx
        else:
            raise RuntimeError("dizzy layer mask failed to settle")
    return mask.astype(np.uint8)


@lru_cache(maxsize=8)
def _dizzy_layer_mask(
    height: int, width: int, layers: int, tileable: bool, seed: int
) -> np.ndarray:
    """(height, width) uint8 layer seats, built once and kept on disk."""
    # The filename carries the race geometry: a mask built for a different
    # neighbourhood must never be reused.
    reach = max(max(abs(dy), abs(dx)) for dy, dx in _DIZZY_SQUARE)
    path = (
        cache_dir() / "dizzy"
        / f"{height}x{width}_layers{layers}_reach{reach}_tileable{int(tileable)}_seed{seed}.npy"
    )
    if path.exists():
        mask = np.load(path)
        # A mask written by an older build, or truncated mid-save, would leave
        # pixels unseated (which dither as near-black) or hold out-of-range
        # seats; discard rather than trust it.
        healthy = (
            mask.shape == (height, width)
            and int((mask >= 0).sum()) == height * width
            and int(mask.max()) < layers
        )
        if healthy:
            return mask
    mask = _dizzy_layer_mask_greedy(height, width, layers, tileable, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with open(partial, "wb") as handle:
        np.save(handle, mask)
    partial.replace(path)  # never leave a half-written mask behind for the next run
    return mask


def dizzy_dither(
    img: np.ndarray,
    layers: int = DIZZY_LAYERS,
    device: str | None = None,
    edge_threshold: float | None = None,
    coverage: bool = False,
) -> np.ndarray:
    """Layered dizzy dithering, run a layer at a time on the GPU.

    Dizzy dithering visits the pixels in a random order and hands fractions of
    each pixel's quantisation error to its eight neighbours -- 5/32 to each
    straight one, 3/32 to each diagonal -- whatever has not been visited yet.
    The order is drawn by a Feistel-style shuffle of the
    pixel list -- XOR a pixel's coordinates against round keys, swap halves,
    repeat -- which scrambles raster position without ever repeating a pixel.
    Errors stay local (a few pixels of travel on average), and that is
    what makes the whole thing parallelisable: seat the pixels in layers such
    that no two pixels of a layer can write to the same accumulator -- the
    twenty-four-pixel Chebyshev square around each pixel is the race -- and
    each layer is a race-free GPU pass over the frame.

    The residual is carried in linear light, where the panel mixes, and the
    ink is chosen there too, so the metric that judges a colour is the one
    that carries what is left of it. Edges wrap: the layer mask is
    built tileable and the error rolls round the torus, matching every other
    wrap-aware kernel here.

    Args:
        img: (H, W, 3) sRGB float in [0, 1].
        layers: Number of layers to seat the pixels in. Nine is the theoretical
            floor -- a layer's pixels must sit a 3x3 lattice apart; sixteen
            leaves the pattern room to randomise.
        device: Torch device; defaults to CUDA, then MPS, then CPU.
        edge_threshold: When given, error may not cross an image edge: a
            neighbour whose Sobel edge strength differs from the donor's by
            more than this receives nothing, and the donor's share is
            renormalised over the neighbours that remain. None is the plain
            kernel, which diffuses everywhere.
        coverage: Choose inks by solved coverage against a blue-noise variate
            rather than by nearest palette colour. Each pixel's accumulator
            colour is solved for the ink proportions whose linear-light mix
            reproduces it, and its variate -- drawn from the panel's
            blue-noise mask -- picks one of those inks by inverse-CDF
            sampling, exactly as `coverage_dither` spends its threshold. The
            expected local mix of the chosen inks is then the colour itself,
            and the error handed on is only what one dot missed, instead of
            the whole gap between colour and nearest ink.

    Returns:
        (H, W, 3) palette-exact sRGB image.
    """
    return PALETTE_NP[dizzy_dither_indices(img, layers, device, edge_threshold, coverage)]


def dizzy_dither_indices(
    img: np.ndarray,
    layers: int = DIZZY_LAYERS,
    device: str | None = None,
    edge_threshold: float | None = None,
    coverage: bool = False,
) -> np.ndarray:
    """Palette indices chosen by layered dizzy dithering.

    Args:
        img: (H, W, 3) sRGB float in [0, 1].
        layers: Number of layers; see `dizzy_dither`.
        device: Torch device; defaults to CUDA, then MPS, then CPU.
        edge_threshold: Edge gate on error delivery; see `dizzy_dither`.
        coverage: Ink by solved coverage against a blue-noise variate; see
            `dizzy_dither`.

    Returns:
        (H, W) uint8 palette indices in [0, len(PALETTE_NP)).
    """
    import torch

    if layers < 9:
        raise ValueError(
            "layers must be at least 9: with diagonal delivery a layer's"
            " pixels must sit a 3x3 lattice apart"
        )
    if device is None:
        device = (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
    torch_device = torch.device(device)

    height, width, _ = img.shape
    mask = torch.from_numpy(
        _dizzy_layer_mask(height, width, layers, True, 0)
    ).to(torch_device)

    work = srgb_to_linear(np.asarray(img, dtype=np.float32)).astype(np.float32)
    accumulator = torch.from_numpy(np.ascontiguousarray(work)).to(torch_device)
    palette_linear = torch.from_numpy(PALETTE_LINEAR).to(torch_device)

    # 5/32 of the error to each straight neighbour, 3/32 to each diagonal: the
    # eight weights sum to one, so a pixel with every neighbour still pending
    # hands on exactly what it has left.
    directions = (
        ((1, 0), 5.0 / 32.0), ((-1, 0), 5.0 / 32.0),
        ((0, 1), 5.0 / 32.0), ((0, -1), 5.0 / 32.0),
        ((1, 1), 3.0 / 32.0), ((1, -1), 3.0 / 32.0),
        ((-1, 1), 3.0 / 32.0), ((-1, -1), 3.0 / 32.0),
    )
    indices = torch.zeros((height, width), dtype=torch.int32, device=torch_device)

    # The edge gate, as one boolean map per direction: delivery from a pixel to
    # the neighbour at (dy, dx) is allowed only where their edge strengths sit
    # within the threshold. The map is built once and rolled with the shares,
    # so the per-layer cost is a single extra multiply.
    if edge_threshold is not None:
        edge = torch.from_numpy(edge_map(img)).to(torch_device)
        open_directions = {
            (dy, dx): (torch.roll(edge, shifts=(-dy, -dx), dims=(0, 1)) - edge).abs()
            <= edge_threshold
            for (dy, dx), _ in directions
        }
    else:
        open_directions = None

    # The variate the coverage ink decision is spent against: a static
    # blue-noise threshold field, so each pixel's pick carries the mask's
    # spatial character wherever in the layer order its turn comes.
    blue_variate = _blue_noise_threshold(height, width) if coverage else None

    for layer in range(layers):
        active = mask == layer
        if not bool(active.any()):
            continue

        if coverage:
            # Pick this layer's inks by coverage: solve for the ink proportions
            # whose linear-light mix is the accumulator's colour, then spend
            # them against the blue-noise variate -- inverse-CDF sampling of
            # the mixture, so the expected local mix is the colour itself and
            # the residual is only what one dot missed. Only this layer's
            # pixels need an ink, so the simplex solve runs on the gathered
            # active set, roughly a sixteenth of the frame.
            rows, cols = torch.nonzero(active, as_tuple=True)
            gathered = accumulator[rows, cols].cpu().numpy()[:, None, :]
            weights = palette_mix_weights(gathered)[:, 0, :]
            variate = blue_variate[rows.cpu().numpy(), cols.cpu().numpy()][:, None]
            ink = torch.zeros((height, width), dtype=torch.int32, device=torch_device)
            ink[rows, cols] = torch.from_numpy(
                np.minimum(
                    (weights.cumsum(-1) < variate).sum(-1), len(PALETTE_NP) - 1
                ).astype(np.int32)
            ).to(torch_device)
        else:
            # Pick this layer's inks by squared linear-light distance -- the
            # same space the residual is carried in, so choice and carry agree.
            ink = (
                (accumulator[..., None, :] - palette_linear).square().sum(-1).argmin(-1)
            ).to(torch.int32)
        error = accumulator - palette_linear[ink]
        indices = torch.where(active, ink, indices)

        # Deliver it: each pending neighbour receives its weight's share of the
        # error, renormalised over the weights of the neighbours still pending.
        # A donor whose frozen neighbours would have taken part of the error
        # would otherwise strand it, and a frame of stranding pulls every tone
        # dark; renormalising keeps the 5:3 straight-to-diagonal ratio while
        # the shares still add back up to the error exactly. Two pixels of a
        # layer never send to the same target -- that is the mask's constraint
        # -- so the pass is race-free however the shares land.
        reach = sum(
            weight
            * (torch.roll(mask, shifts=(-dy, -dx), dims=(0, 1)) > layer).float()
            * (open_directions[(dy, dx)].float() if open_directions else 1.0)
            for (dy, dx), weight in directions
        )
        incoming = torch.zeros_like(accumulator)
        for (dy, dx), weight in directions:
            targets = torch.roll(mask, shifts=(-dy, -dx), dims=(0, 1)) > layer
            if open_directions is not None:
                targets = targets & open_directions[(dy, dx)]
            donor_share = (
                error * (weight / reach.unsqueeze(-1).clamp(min=1e-6)) * (targets & active).unsqueeze(-1)
            )
            incoming += torch.roll(donor_share, shifts=(dy, dx), dims=(0, 1))
        accumulator = accumulator + incoming

        # Freeze the layer: its pixels are done, so their colour becomes the
        # ink they chose and nothing that happens later can disturb it.
        accumulator = torch.where(active.unsqueeze(-1), palette_linear[ink], accumulator)

    return indices.to(torch.uint8).cpu().numpy()


def _gaussian_kernel_1d(sigma: float, device, dtype):
    """A scipy-compatible Gaussian kernel (truncated at four standard deviations)."""
    import torch

    radius = int(4.0 * sigma + 0.5)
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    return kernel / kernel.sum()


def iterative_error_dither(
    img: np.ndarray,
    iterations: int = 40,
    sigma: float = 0.35,
    damping: float = 0.95,
    blue_noise: float = 0.3,
    device: str | None = None,
) -> np.ndarray:
    """Iteratively drive the *blurred* dither towards the blurred image.

    Descends ||G*(source - dithered)||^2 by pushing the blurred residual back
    through the same Gaussian, so a pixel is judged by the colour its
    neighbourhood mixes to rather than by its own value. The image wraps at
    its edges.

    Args:
        img: (H, W, 3) sRGB float in [0, 1].
        iterations: Number of synchronous error-compensation updates.
        sigma: Blur radius, in pixels, standing in for the eye's mixing. Below about
            0.18 the kernel rounds to a single tap and no error moves between pixels.
        damping: Total travel of the accumulated correction, spread over the iterations.
        blue_noise: Peak jitter on the ink decision, in Oklab L units. Quality degrades
            sharply above about 0.4.
        device: Torch device; defaults to CUDA, then MPS, then CPU.

    Returns:
        (H, W, 3) palette-exact sRGB image.
    """
    if iterations < 0:
        raise ValueError("iterations must be non-negative")

    import torch
    import torch.nn.functional as functional

    if device is None:
        device = (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
    torch_device = torch.device(device)

    palette_srgb = torch.from_numpy(PALETTE_NP).to(torch_device)
    palette_linear = torch.from_numpy(PALETTE_LINEAR).to(torch_device)

    def to_linear(srgb):
        srgb = srgb.clamp(0.0, 1.0)
        return torch.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)

    def to_oklab(linear):
        # No [0, 1] clamp: the accumulator runs out of gamut, and clipping a channel
        # rotates the hue. The signed cube root extends Oklab smoothly instead.
        def cube_root(x):
            return x.sign() * x.abs() ** (1 / 3)

        r, g, b = linear.unbind(-1)
        long = cube_root(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
        medium = cube_root(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
        short = cube_root(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
        return torch.stack(
            [
                0.2104542553 * long + 0.7936177850 * medium - 0.0040720468 * short,
                1.9779984951 * long - 2.4285922050 * medium + 0.4505937099 * short,
                0.0259040371 * long + 0.7827717662 * medium - 0.8086757660 * short,
            ],
            dim=-1,
        )

    def oklab_to_linear(oklab):
        lightness, a, b = oklab.unbind(-1)
        long = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
        medium = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
        short = (lightness - 0.0894841775 * a - 1.2914855480 * b) ** 3
        return torch.stack(
            [
                4.0767416621 * long - 3.3077115913 * medium + 0.2309699292 * short,
                -1.2684380046 * long + 2.6097574011 * medium - 0.3413193965 * short,
                -0.0041960863 * long - 0.7034186147 * medium + 1.7076147010 * short,
            ],
            dim=-1,
        )

    palette_oklab = to_oklab(palette_linear)

    # The jitter perturbs the ink decision but never the error the loop measures, so a
    # persistent sub-threshold error flips an ink instead of settling in as a bias. The
    # chroma axes span about a tenth of the L range, so they take a tenth of the jitter.
    height, width, _ = img.shape
    axis_scale = np.array([1.0, 1.0, 1.0], dtype=np.float32) * blue_noise
    jitter = np.stack(
        [_tiled_blue_noise(height, width, channel) for channel in range(3)], axis=-1
    ).astype(np.float32)
    jitter = oklab_to_linear(torch.from_numpy(jitter * axis_scale).to(torch_device))

    def nearest_index(linear):
        blue_linear = linear + jitter
        return (blue_linear[..., None, :] - palette_linear).square().sum(-1).argmin(-1)

    # One Gaussian of sigma*sqrt(2) is the two the gradient calls for, composed.
    kernel = _gaussian_kernel_1d(sigma * np.sqrt(2.0), torch_device, torch.float32)
    radius = kernel.numel() // 2

    def mix(hwc):
        # (H, W, 3) -> (1, 3, H, W): the channels are groups, never blurred together.
        planes = hwc.permute(2, 0, 1).unsqueeze(0)
        planes = functional.pad(planes, (radius, radius, 0, 0), mode="circular")
        planes = functional.conv2d(planes, kernel.view(1, 1, 1, -1).expand(3, 1, 1, -1), groups=3)
        planes = functional.pad(planes, (0, 0, radius, radius), mode="circular")
        planes = functional.conv2d(planes, kernel.view(1, 1, -1, 1).expand(3, 1, -1, 1), groups=3)
        return planes.squeeze(0).permute(1, 2, 0)

    source = to_linear(
        torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32)).to(torch_device)
    )
    blurred_source = to_oklab(mix(source))
    target = source.clone()
    step = damping #/ max(iterations, 1)

    for _ in range(iterations):
        dithered = palette_linear[nearest_index(target)]
        error = blurred_source - to_oklab(mix(dithered))
        # The perceptual error becomes a linear-light displacement of this pixel's colour.
        desired = oklab_to_linear(to_oklab(target) + error)
        target += step * mix(desired - target)
        #target += step * mix(oklab_to_linear(error))
    return palette_srgb[nearest_index(target)].cpu().numpy()


def bayer_matrix(size: int = 8) -> np.ndarray:
    """Generate a Bayer ordered-dither matrix of the given power-of-2 size."""
    m = np.array([[0.0]])
    while m.shape[0] < size:
        m = np.block(
            [
                [4 * m + 0, 4 * m + 2],
                [4 * m + 3, 4 * m + 1],
            ]
        )
    return m / (m.size - 1)  # normalise to [0, 1]


def ordered_dither(img: np.ndarray, size: int = 8, palette: np.ndarray | None = None) -> np.ndarray:
    """Ordered (Bayer) dithering.

    Args:
        img: (H, W, 3) sRGB float in [0, 1].
        size: Bayer matrix size (power of 2).
        palette: optional ``(N, 3)`` sRGB palette in ``[0, 1]``. When ``None``
            the canonical e-ink palette is used.

    Returns:
        (H, W, 3) palette-exact sRGB image.
    """
    if palette is None:
        palette = PALETTE_NP
    h, w, _ = img.shape
    bayer = bayer_matrix(size)
    # Tile the Bayer matrix to the image size.
    bayer_tiled = np.tile(bayer, (h // size + 1, w // size + 1))[:h, :w]
    # Threshold: pixels above the mask keep their nearest colour; below get
    # the next-darker alternative. We approximate by adding the mask as noise
    # to the image before nearest-colour assignment (a common ordered-dither
    # trick that produces a dot pattern).
    linear = srgb_to_linear(np.asarray(img, dtype=np.float32))
    noisy = np.clip(linear + (bayer_tiled[..., None] - 0.5) * 0.25, 0, 1)
    linear_palette = srgb_to_linear(np.asarray(palette, dtype=np.float32)).astype(np.float32)
    return palette[_nearest_palette_index(noisy, linear_palette)]


BLUE_NOISE_SHAPE = (1600, 1200)  # the portrait panel, in (height, width)
BLUE_NOISE_SIGMA = 1.5  # Ulichney's blur radius, which sets the cluster/void scale


def _blue_noise_path(height: int, width: int, sigma: float, channels: int) -> Path:
    directory = cache_dir() / "bluenoise"
    return directory / f"{height}x{width}_sigma{sigma:g}_x{channels}.npy"


def _void_and_cluster(
    height: int,
    width: int,
    sigma: float,
    device: str | None,
    channels: int = 1,
    repulsion: float = 0.25,
    pace: int = 128,
) -> np.ndarray:
    """Rank every pixel by void-and-cluster (Ulichney 1993), many at a time.

    A Gaussian blur of the binary pattern says where the minority pixels are piled
    up (a cluster, the blur's maximum) and where they are missing (a void, its
    minimum); the mask is the order in which filling the largest void keeps the
    pattern most evenly spread. Ulichney fills one void per pass, which is a
    non-starter at panel resolution -- two million passes over two million pixels.

    Two observations make it a few hundred passes instead. A pixel that is the
    strict minimum of the window around it cannot sit within that window of
    another such minimum, so a whole pass worth of them is mutually separated by
    construction; and if the window is wider than the blur's reach, filling one
    shifts the others' scores by less than a float can hold, so filling them
    together is the same answer the sequential loop would reach, in their score
    order. The blur itself is a multiply in the Fourier domain, which also makes
    it wrap -- so the mask tiles seamlessly.

    Args:
        height: Rows in the mask.
        width: Columns in the mask.
        sigma: Blur radius in pixels; Ulichney's 1.5 sets the cluster/void scale.
        device: Torch device; defaults to CPU, which MPS gets wrong here -- its
            circular pad and max-pool stop matching any score once the pattern
            is dense, emptying the qualifying set -- and the build is one-time
            and disk-cached besides.
        channels: How many masks to grow at once, taking turns pass by pass.
        repulsion: How much a channel is pushed off the other channels' pixels,
            relative to being pushed off its own. Ignored when `channels` is 1.
            It trades against each channel's own blueness, which is why it is well
            under 1: at 1 the cross term wins and no channel is blue any more.
        pace: A pass may fill at most this fraction of what is left, lowest score
            first, and never more than it has already filled. The first bound keeps
            the endgame -- where every remaining pixel is isolated and so trivially a
            local minimum -- from being ranked off one stale blur; the second stops
            the opening, which has nothing but dust to go on, from doing the same.

    Returns:
        (channels, height, width) uint32 array holding each pixel's fill order.
    """
    import torch
    import torch.nn.functional as functional

    # The default is always CPU. MPS gets this kernel wrong: once the pattern is
    # dense, its circular pad and max-pool return a deepest value no unfilled
    # score equals, the qualifying set drains to nothing and the loop would
    # spin forever placing nothing (measured: len(chosen) == 0 at ~64% fill,
    # where CPU still finds thousands). The mask is built once and cached to
    # disk, so CPU's slower arithmetic is the right trade even on Apple
    # silicon; pass a device to override.
    device = "cpu" if device is None else device
    torch_device = torch.device(device)
    total = height * width

    def wrapped(extent: int) -> torch.Tensor:
        axis = torch.arange(extent, device=torch_device, dtype=torch.float32)
        return torch.minimum(axis, extent - axis) ** 2  # the shorter way round the torus

    kernel = torch.exp(
        -0.5 * (wrapped(height).unsqueeze(1) + wrapped(width).unsqueeze(0)) / sigma**2
    )
    spectrum = torch.fft.rfft2(kernel)

    # Dust, far below the smallest tap that matters: it makes every score distinct, so
    # the minima below are strict, and it is what the first pass has to go on.
    generator = torch.Generator(device=torch_device).manual_seed(0)
    dust = torch.rand((channels, height, width), generator=generator, device=torch_device)
    dust *= 1e-3

    reach = int(3.0 * sigma)
    window = 2 * reach + 1
    patterns = torch.zeros((channels, height, width), dtype=torch.bool, device=torch_device)
    rank = torch.empty((channels, total), dtype=torch.int32, device=torch_device)

    placed = [0] * channels
    turn = 0
    from tqdm import tqdm

    progress = tqdm(
        total=channels * total,
        desc="void-and-cluster",
        unit="px",
        disable=None,  # hidden when the output is not a terminal
    )
    try:
        while min(placed) < total:
            channel = turn % channels
            turn += 1
            if placed[channel] == total:
                continue

            energies = torch.fft.irfft2(
                torch.fft.rfft2(patterns.float()) * spectrum, s=(height, width)
            )
            pattern = patterns[channel]
            # A channel is repelled by where the others have already gone, so at any
            # threshold the three sets interleave instead of landing on each other.
            energy = energies[channel] + dust[channel]
            if channels > 1:
                energy = energy + repulsion * (energies.sum(0) - energies[channel])

            scores = energy.masked_fill(pattern, torch.inf)
            padded = functional.pad(-scores[None, None], (reach,) * 4, mode="circular")
            deepest = -functional.max_pool2d(padded, window, stride=1)[0, 0]
            chosen = ((scores == deepest) & ~pattern).view(-1).nonzero().squeeze(1)
            if chosen.numel() == 0:
                # max_pool2d on MPS sometimes fails to find the correct deepest pixel, so we fall back to CPU.
                energy_cpu = energy.cpu()
                pattern_cpu = pattern.cpu()
                
                scores_cpu = energy_cpu.masked_fill(pattern_cpu, torch.inf)
                padded_cpu = functional.pad(-scores_cpu[None, None], (reach,) * 4, mode="circular")
                deepest_cpu = -functional.max_pool2d(padded_cpu, window, stride=1)[0, 0]
                
                chosen = ((scores_cpu == deepest_cpu) & ~pattern_cpu).view(-1).nonzero().squeeze(1)
                chosen = chosen.to("mps")

            if chosen.numel() == 0:
                # The dust makes every score distinct, so the global minimum
                # always qualifies; an empty set means the device's pad/pool
                # arithmetic has broken the comparison. Seen on MPS, never on
                # CPU -- fail loudly rather than spin forever placing nothing.
                matches = int((scores == deepest).sum())
                raise RuntimeError(
                    "void-and-cluster found no qualifying pixel:"
                    f" {matches} pixels equal the deepest score, all of them"
                    " already filled. A nonzero count means the filled pixels'"
                    " scores leaked into the comparison; zero means the"
                    " deepest value is not in the scores at all. Either way"
                    " the device's circular pad or max-pool is wrong here --"
                    " build the mask on CPU"
                )
            order = energy.view(-1)[chosen].argsort()
            filled = placed[channel]
            chosen = chosen[order[: max(1, min((total - filled) // pace, filled))]]
            rank[channel, chosen] = torch.arange(
                filled, filled + chosen.numel(), device=torch_device, dtype=torch.int32
            )
            pattern.view(-1)[chosen] = True
            placed[channel] = filled + chosen.numel()
            progress.update(chosen.numel())
    finally:
        progress.close()

    return rank.view(channels, height, width).to(torch.int32).cpu().numpy().view(np.uint32)


@lru_cache(maxsize=4)
def _blue_noise_ranks(
    height: int, width: int, sigma: float, channels: int, device: str | None
) -> np.ndarray:
    """(channels, height, width) masks, built once and kept on disk."""
    path = _blue_noise_path(height, width, sigma, channels)
    if path.exists():
        ranks = np.load(path)
    else:
        ranks = _void_and_cluster(height, width, sigma, device, channels=channels)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        with open(partial, "wb") as handle:
            np.save(handle, ranks)
        partial.replace(path)  # never leave a half-written mask behind for the next run

    masks = (ranks.astype(np.float32) + 0.5) / (height * width)
    masks.flags.writeable = False  # shared out of the cache
    return masks


def blue_noise_mask(
    height: int = BLUE_NOISE_SHAPE[0],
    width: int = BLUE_NOISE_SHAPE[1],
    sigma: float = BLUE_NOISE_SIGMA,
    device: str | None = None,
) -> np.ndarray:
    """The panel-sized blue-noise threshold mask.

    Thresholding these ranks at any level leaves a well-spread pattern at *every*
    grey level, which is the part FFT spectrum shaping cannot promise -- that only
    constrains the mask taken as a whole. One panel-sized mask beats a small tiled
    one because a tile repeats its own structure across the frame, which the eye
    picks out as a grid long before it notices the noise.

    Returns:
        (height, width) float array, a permutation of the uniform ranks in [0, 1].
    """
    return _blue_noise_ranks(height, width, sigma, 1, device)[0]


def colour_blue_noise_masks(
    height: int = BLUE_NOISE_SHAPE[0],
    width: int = BLUE_NOISE_SHAPE[1],
    sigma: float = BLUE_NOISE_SIGMA,
    device: str | None = None,
) -> np.ndarray:
    """Three masks grown together, taking turns to place red, green and blue.

    Three separately grown masks are each blue on their own but know nothing of
    each other, so their dots coincide as often as chance allows. Growing them in
    rotation, with each channel repelled by the others' pixels as well as its own,
    spreads the colours against each other too: at the darkest tenth two channels
    land together 24% less often than chance, so more of the jitter is a hue shift
    and less of it is a brightness one.

    Returns:
        (3, height, width) float array, each a permutation of the ranks in [0, 1].
    """
    return _blue_noise_ranks(height, width, sigma, 3, device)


def _tile_to(mask: np.ndarray, h: int, w: int) -> np.ndarray:
    height, width = mask.shape
    return np.tile(mask, (h // height + 1, w // width + 1))[:h, :w]


def _tiled_blue_noise(h: int, w: int, index: int) -> np.ndarray:
    """One blue-noise field, centred on zero over [-0.5, 0.5] and sized to (h, w).

    The channels read the one mask at offsets far larger than the blur that built
    it, where it no longer correlates with itself, so they decorrelate for free.
    """
    mask = np.roll(blue_noise_mask(), (index * 397, index * 619), axis=(0, 1))
    return _tile_to(mask, h, w) - 0.5


def _tiled_colour_noise(h: int, w: int) -> np.ndarray:
    """The three coupled fields, centred on zero over [-0.5, 0.5], as (h, w, 3)."""
    masks = [_tile_to(mask, h, w) for mask in colour_blue_noise_masks()]
    return np.stack(masks, axis=-1) - 0.5


def blue_noise_dither_rgb(
    img: np.ndarray,
    strength: float = 35,
    chroma_strength: float = 2.0,
) -> np.ndarray:
    """Blue-noise mask dithering, perturbing the linear RGB channels.

    The three masks are grown against each other, so a pixel pushed towards red
    is not also being pushed towards green: the colours land on separate pixels
    and the frame keeps its neutral point.

    Args:
        img: (H, W, 3) sRGB float in [0, 1].
        strength: Peak per-channel perturbation, as a percentage of linear range.
        chroma_strength: Peak a/b perturbation, on the same 0-100 scaling.

    Returns:
        (H, W, 3) palette-exact sRGB image.
    """
    h, w, _ = img.shape

    linear = srgb_to_linear(np.asarray(img, dtype=np.float32))
    linear += _tiled_colour_noise(h, w) * (strength / 100.0)
    #linear[..., 0] = np.clip(linear[..., 0], 0.0, 1.0)

    if False:
        d = srgb_to_linear(d)
        extension = load_extension()
        if extension is None:
            i = _floyd_steinberg_indices_numpy(d)
        else:
            import torch

            i = extension.floyd_steinberg_indices(
                torch.from_numpy(np.ascontiguousarray(d)),
                torch.from_numpy(PALETTE_NP),
                torch.from_numpy(PALETTE_LINEAR),
            ).numpy()

        return PALETTE_NP[i]
    else:
        return PALETTE_NP[_nearest_palette_index_oklab(linear_to_oklab(linear))]


def blue_noise_dither_lab(
    img: np.ndarray,
    strength: float = 0.1,
    chroma_strength: float = 0.2,
) -> np.ndarray:
    """Blue-noise mask dithering, perturbing Oklab lightness and chroma.

    Each channel gets its own mask, so the three perturbations are
    uncorrelated; every mask is zero-mean, so the frame keeps its brightness
    and its neutral point.

    Args:
        img: (H, W, 3) sRGB float in [0, 1].
        strength: Peak lightness perturbation, in Oklab L units of 0-100.
        chroma_strength: Peak a/b perturbation, on the same 0-100 scaling.

    Returns:
        (H, W, 3) palette-exact sRGB image.
    """
    h, w, _ = img.shape
    amplitudes = (strength, chroma_strength, chroma_strength)

    lab = rgb_to_oklab(np.asarray(img, dtype=np.float32))
    for channel, amplitude in enumerate(amplitudes):
        lab[..., channel] += _tiled_blue_noise(h, w, channel) * amplitude
    #lab[..., 0] = np.clip(lab[..., 0], 0.0, 100.0)

    if False:
        d = srgb_to_linear(d)
        extension = load_extension()
        if extension is None:
            i = _floyd_steinberg_indices_numpy(d)
        else:
            import torch

            i = extension.floyd_steinberg_indices(
                torch.from_numpy(np.ascontiguousarray(d)),
                torch.from_numpy(PALETTE_NP),
                torch.from_numpy(PALETTE_LINEAR),
            ).numpy()

        return PALETTE_NP[i]
    else:
        return PALETTE_NP[_nearest_palette_index_oklab(lab)]

def blue_noise_dither_mono(img: np.ndarray) -> np.ndarray:
    """Blue-noise dithering to the two neutral inks alone.

    With one ink pair there is nothing to choose, only how often: a pixel wants
    white exactly as often as its luminance sits between the two inks'. That
    fraction is measured in linear light, because it is a linear average of the
    two dots that the panel and the eye actually produce.

    Args:
        img: (H, W, 3) sRGB float in [0, 1].

    Returns:
        (H, W, 3) sRGB image of nothing but the palette's black and white.
    """
    h, w, _ = img.shape
    luminance = srgb_to_linear(np.asarray(img, dtype=np.float32)) @ LUMA_WEIGHTS
    black, white = PALETTE_LINEAR[:2] @ LUMA_WEIGHTS

    coverage = np.clip((luminance - black) / (white - black), 0.0, 1.0)
    threshold = _tiled_blue_noise(h, w, 0) + 0.5  # back to the mask's native [0, 1]
    return PALETTE_NP[(coverage > threshold).astype(np.intp)]


def blue_noise_floyd_steinberg(img: np.ndarray, strength: float = 0.05) -> np.ndarray:
    """Floyd-Steinberg with the ink decision jittered by blue noise.

    The noise is added to the colour the ink is chosen for and to nothing else:
    the residual handed on is still measured against the un-jittered accumulator,
    so a sub-threshold error flips an ink instead of being diffused away. Adding
    it to the image up front would do the opposite -- the scan would spend the
    next few pixels cancelling exactly the noise that was just introduced.

    Args:
        img: (H, W, 3) sRGB float in [0, 1].
        strength: Peak decision offset, in linear light, where the inks span ~0.56.

    Returns:
        (H, W, 3) palette-exact sRGB image.
    """
    return PALETTE_NP[blue_noise_floyd_steinberg_indices(img, strength)]


def blue_noise_floyd_steinberg_indices(img: np.ndarray, strength: float = 0.05) -> np.ndarray:
    """Palette indices chosen by the blue-noise Floyd-Steinberg scan.

    Args:
        img: (H, W, 3) sRGB float in [0, 1].
        strength: Peak decision offset, in linear light, where the inks span ~0.56.

    Returns:
        (H, W) uint8 palette indices in [0, len(PALETTE_NP)).
    """
    work = srgb_to_linear(np.asarray(img, dtype=np.float32)).astype(np.float32)
    h, w, _ = work.shape
    noise = np.stack([_tiled_blue_noise(h, w, channel) for channel in range(3)], axis=-1)
    noise = (noise * strength).astype(np.float32)

    extension = load_extension()
    if extension is None:
        return _blue_noise_floyd_steinberg_indices_numpy(work, noise)
    import torch

    return extension.blue_noise_floyd_steinberg_indices(
        torch.from_numpy(np.ascontiguousarray(work)),
        torch.from_numpy(np.ascontiguousarray(noise)),
        torch.from_numpy(PALETTE_NP),
        torch.from_numpy(PALETTE_LINEAR),
    ).numpy()


def _blue_noise_floyd_steinberg_indices_numpy(
    work: np.ndarray, noise: np.ndarray
) -> np.ndarray:
    """Reference scan. The native kernel must agree with this index for index."""
    h, w, _ = work.shape
    work = work.copy()
    indices = np.zeros((h, w), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            old = work[y, x]
            index = _nearest_palette_index(linear_to_srgb(np.clip(old + noise[y, x], 0.0, 1.0)))
            indices[y, x] = index
            error = old - PALETTE_LINEAR[index]
            if x + 1 < w:
                work[y, x + 1] += error * (7.0 / 16.0)
            if y + 1 < h:
                if x > 0:
                    work[y + 1, x - 1] += error * (3.0 / 16.0)
                work[y + 1, x] += error * (5.0 / 16.0)
                if x + 1 < w:
                    work[y + 1, x + 1] += error * (1.0 / 16.0)
    return indices


# Sobel kernels for the baseline edge map.
_SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
_SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)


@lru_cache(maxsize=8)
def _edge_map_cached(key: tuple, luminance: bytes, height: int, width: int) -> np.ndarray:
    """The cached Sobel edge map behind `edge_map`.

    The luminance plane arrives as bytes so it is hashable; `key` only makes
    the signature distinct from any other byte-blob cache.
    """
    plane = np.frombuffer(luminance, dtype=np.float32).reshape(height, width)
    padded = np.pad(plane, 1, mode="edge")
    # The nine taps of the padded frame, indexed by their positive offsets so
    # no slice wraps. Rows a/c are the ones above/below the pixel's row, and
    # likewise for the columns; Sobel X is (right column) minus (left column)
    # weighted 1-2-1 down the rows, and Sobel Y the same across the columns.
    a = padded[0:height, 0:width]
    b = padded[0:height, 1 : width + 1]
    c = padded[0:height, 2 : width + 2]
    d = padded[1 : height + 1, 0:width]
    e = padded[1 : height + 1, 2 : width + 2]
    f = padded[2 : height + 2, 0:width]
    g = padded[2 : height + 2, 1 : width + 1]
    h = padded[2 : height + 2, 2 : width + 2]
    gx = (e + 2.0 * h + c) - (a + 2.0 * d + f)
    gy = (f + 2.0 * g + h) - (a + 2.0 * b + c)
    return np.hypot(gx, gy).astype(np.float32)


def edge_map(img: np.ndarray) -> np.ndarray:
    """A Sobel gradient magnitude of the image's luminance, in [0, 1].

    The magnitude is measured on the linear-light luminance plane -- the space
    the panel mixes in, and the one the residual is carried in -- and scaled by
    its own 99th percentile, so a frame of ordinary contrast fills the range
    without one specular highlight pinning every other pixel to zero. Edges are
    padded by replication, so the frame's border pixels diffusing across the
    image boundary behave exactly as interior ones do.

    Args:
        img: (H, W, 3) sRGB float in [0, 1].

    Returns:
        (H, W) float32 in [0, 1]; large where the image changes, small where it
        is flat.
    """
    linear = srgb_to_linear(np.asarray(img, dtype=np.float32))
    luminance = np.ascontiguousarray(linear @ LUMA_WEIGHTS, dtype=np.float32)
    height, width = luminance.shape
    cached = _edge_map_cached(
        ("edge",), luminance.tobytes(), height, width
    )
    scale = np.percentile(cached, 99.0)
    if scale <= 0.0:
        return np.zeros_like(cached)
    return np.clip(cached / scale, 0.0, 1.0)


def _edge_gate(edge: np.ndarray, threshold: float) -> dict[tuple[int, int], np.ndarray]:
    """Per-direction boolean maps: may error cross from here to there?

    A target is gated off when its edge strength differs from the donor's by
    more than `threshold` -- the two sit on opposite sides of a contour, and
    the donor's error belongs to the donor's side. One map per Floyd-Steinberg
    direction, each shifted so `gate[dy, dx][y, x]` answers the question for
    the pixel at (y, x) and its neighbour at (y+dy, x+dx). Out-of-frame
    neighbours have no edge strength to differ from, so their gates are held
    open: the scan's own bounds checks already skip them, and closing them
    would silently drop the error of every border pixel.
    """
    height, width = edge.shape
    gates = {}
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        ys = slice(max(dy, 0), height + min(dy, 0))
        xs = slice(max(dx, 0), width + min(dx, 0))
        shifted = np.full((height, width), np.nan, dtype=np.float32)
        shifted[ys, xs] = edge[
            slice(max(-dy, 0), height + min(-dy, 0)),
            slice(max(-dx, 0), width + min(-dx, 0)),
        ]
        gates[(dy, dx)] = np.isnan(shifted) | (np.abs(edge - shifted) <= threshold)
    return gates


def _edge_gated_floyd_steinberg_indices_numpy(
    work: np.ndarray, gates: dict[tuple[int, int], np.ndarray]
) -> np.ndarray:
    """Reference scan for the edge-gated kernel; the native port must match it.

    Identical to the plain Floyd-Steinberg scan except that each of the four
    diffusion terms is multiplied by the gate between donor and target. Error
    that has nowhere to go is simply dropped: the donor keeps its tone rather
    than bleeding it across a contour, which is the point.

    Args:
        work: (H, W, 3) linear-light float.
        gates: per-direction boolean maps from `_edge_gate`.

    Returns:
        (H, W) uint8 palette indices in [0, len(PALETTE_NP)).
    """
    h, w, _ = work.shape
    work = work.copy()
    indices = np.zeros((h, w), dtype=np.uint8)
    right = gates[(0, 1)]
    below_left = gates[(1, -1)]
    below = gates[(1, 0)]
    below_right = gates[(1, 1)]
    for y in range(h):
        for x in range(w):
            old = work[y, x]
            index = _nearest_palette_index(linear_to_srgb(np.clip(old, 0.0, 1.0)))
            indices[y, x] = index
            error = old - PALETTE_LINEAR[index]
            if x + 1 < w and right[y, x]:
                work[y, x + 1] += error * (7.0 / 16.0)
            if y + 1 < h:
                if x > 0 and below_left[y, x]:
                    work[y + 1, x - 1] += error * (3.0 / 16.0)
                if below[y, x]:
                    work[y + 1, x] += error * (5.0 / 16.0)
                if x + 1 < w and below_right[y, x]:
                    work[y + 1, x + 1] += error * (1.0 / 16.0)
    return indices


def edge_gate_floyd_steinberg(
    img: np.ndarray, threshold: float = 0.15
) -> np.ndarray:
    """Floyd-Steinberg whose error stops at image edges.

    A Sobel edge map of the source is computed first, and each of the four
    diffusion terms is gated by it: error crosses from a pixel to a neighbour
    only when the two sit at similar edge strengths. Across a contour the
    strengths differ sharply, the gate closes, and the error is dropped -- the
    donor keeps its tone rather than bleeding it into the far side. On a flat
    region the gate is always open and the scan is exactly Floyd-Steinberg.

    The residual is still carried in linear light and the ink still chosen in
    sRGB, as in the plain kernel; only where the error may travel changes.

    Args:
        img: (H, W, 3) sRGB float in [0, 1].
        threshold: How much the edge map may differ between donor and target
            before the gate closes. Zero gates every step whose strengths are
            not exactly equal; one never gates at all (the map spans [0, 1]).

    Returns:
        (H, W, 3) palette-exact sRGB image.
    """
    return PALETTE_NP[edge_gate_floyd_steinberg_indices(img, threshold)]


def edge_gate_floyd_steinberg_indices(img: np.ndarray, threshold: float = 0.15) -> np.ndarray:
    """Palette indices chosen by the edge-gated Floyd-Steinberg scan.

    Args:
        img: (H, W, 3) sRGB float in [0, 1].
        threshold: Gate threshold on the edge map; see `edge_gate_floyd_steinberg`.

    Returns:
        (H, W) uint8 palette indices in [0, len(PALETTE_NP)).
    """
    work = srgb_to_linear(np.asarray(img, dtype=np.float32)).astype(np.float32)
    gates = _edge_gate(edge_map(img), threshold)

    extension = load_extension()
    if extension is None or not hasattr(extension, "edge_gate_floyd_steinberg_indices"):
        return _edge_gated_floyd_steinberg_indices_numpy(work, gates)
    import torch

    gate_stack = np.stack([gates[(0, 1)], gates[(1, -1)], gates[(1, 0)], gates[(1, 1)]])
    return extension.edge_gate_floyd_steinberg_indices(
        torch.from_numpy(np.ascontiguousarray(work)),
        torch.from_numpy(np.ascontiguousarray(gate_stack)),
        torch.from_numpy(PALETTE_NP),
        torch.from_numpy(PALETTE_LINEAR),
    ).numpy()


def _blue_noise_threshold(h: int, w: int) -> np.ndarray:
    """The blue-noise mask as a uniform variate in [0, 1), sized to (h, w)."""
    return _tile_to(blue_noise_mask(), h, w)


def _ordered_threshold(h: int, w: int, size: int = 8) -> np.ndarray:
    """A Bayer matrix as a uniform variate in [0, 1), tiled to (h, w)."""
    cells = size * size
    # bayer_matrix spreads its ranks over [0, 1] *inclusive*; a threshold wants the
    # half-open cell centres, or the two extreme ranks each cover half a cell.
    return _tile_to((bayer_matrix(size) * (cells - 1) + 0.5) / cells, h, w)


def _halftone_threshold(
    h: int, w: int, cell: float = 12.0, angle: float = 45.0, wander: float = 0.35
) -> np.ndarray:
    """A clustered-dot screen as a threshold field in [0, 1], sized to (h, w).

    The classic spot function -- rotate the grid, take each pixel's position
    within its cell, and measure squared distance from the cell centre -- with
    two changes. Each dot centre is displaced off its lattice point by a
    blue-noise field at cell resolution, so the lattice never settles into a
    beat: a rigid 45 degree screen moires against the pixel grid and against
    any resampling of the finished frame, and plainly repeats across a flat
    fill. Independent random offsets would fix that but leave low-frequency
    clumps of their own; blue-noise offsets do neither. And instead of asking
    what fraction of a cell a radius covers, each pixel is ranked against its
    cellmates by distance from the (displaced) centre. The ranking is uniform
    on (0, 1) *per cell* by construction, so coverage c fills exactly fraction
    c of every cell -- the dot grows as a circle from the centre and the
    corners fill in last, as in AM screening, and a flat fill holds its tone
    exactly. An area-CDF remap of the raw distance cannot promise any of that
    once the centre wanders: a displaced circle clips the cell edges
    differently, which starves the bright end of the range and renders light
    tints twice too bright.

    Args:
        h: Rows in the field.
        w: Columns in the field.
        cell: Screen pitch, in pixels.
        angle: Screen rotation, in degrees; 45 is the least conspicuous to the eye.
        wander: How far a dot centre may stray from the lattice point, as a
            fraction of the pitch. Zero is the rigid AM screen; around a third
            of the pitch breaks the lattice up without breaking up the dots.

    Returns:
        (h, w) float32 array, 0 at each cell centre and ~1 at the corners.
    """
    theta = np.deg2rad(angle)
    rows, cols = np.meshgrid(
        np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij"
    )
    u = cols * np.cos(theta) + rows * np.sin(theta)
    v = rows * np.cos(theta) - cols * np.sin(theta)

    iu = np.floor(u / cell).astype(np.intp)
    iv = np.floor(v / cell).astype(np.intp)
    iu0, iv0 = iu.min(), iv.min()
    cells_u = int(iu.max() - iu0) + 1
    cells_v = int(iv.max() - iv0) + 1
    fu = u / cell - iu - 0.5
    fv = v / cell - iv - 0.5
    if wander > 0.0:
        # One offset per cell, drawn from a pair of blue-noise fields built at
        # cell resolution. The fields are high-frequency by construction, so the
        # displacements carry no low-frequency power: no beats, no clumping.
        offsets = _blue_noise_ranks(cells_u, cells_v, BLUE_NOISE_SIGMA, 2, None) - 0.5
        fu -= wander * offsets[0][iu - iu0, iv - iv0]
        fv -= wander * offsets[1][iu - iu0, iv - iv0]
    r2 = (fu * fu + fv * fv).ravel()  # squared radius in cell units

    # Rank each pixel against its cellmates by that radius. Cells that the
    # rotation leaves as slivers at the frame edge just have fewer pixels to
    # rank among, which costs them nothing but tonal resolution.
    cell_id = ((iu - iu0) * cells_v + (iv - iv0)).ravel()
    order = np.lexsort((r2, cell_id))
    counts = np.bincount(cell_id, minlength=cells_u * cells_v).astype(np.float32)
    starts = np.cumsum(counts) - counts
    threshold = np.empty_like(r2)
    groups = cell_id[order]
    threshold[order] = (np.arange(r2.size, dtype=np.float32) - starts[groups] + 0.5) / counts[groups]
    return threshold.reshape(h, w)


@lru_cache(maxsize=1)
def _mix_simplices() -> list[tuple[tuple[int, ...], np.ndarray]]:
    """Every non-degenerate tetrahedron of inks, with its barycentric solver.

    Three colour equations plus "the weights sum to one" is four unknowns, so the
    best mix always sits on a face of at most four inks. Enumerating the fifteen
    of them and solving each exactly beats descending on all six: the palette's
    columns are nearly collinear, so a gradient method crawls.
    """
    solvers = []
    for subset in combinations(range(len(PALETTE_LINEAR)), 4):
        system = np.vstack([PALETTE_LINEAR[list(subset)].T, np.ones(4)])
        if abs(np.linalg.det(system)) > 1e-9:  # four coplanar inks span nothing
            solvers.append((subset, np.linalg.inv(system).T.astype(np.float32)))
    return solvers


def palette_mix_weights(linear: np.ndarray, reach_tolerance: float = 0.0) -> np.ndarray:
    """Ink proportions whose linear-light mix is each pixel's colour.

    A colour outside the inks' hull cannot be mixed at all, so it settles for the
    closest point of the hull -- still a mixture, which keeps dithering, rather
    than a snap to one ink. Several sets of inks usually reach the same colour;
    this takes the one whose inks sit closest to the target, which speckles least.

    Args:
        linear: (H, W, 3) linear-light RGB.
        reach_tolerance: How far a mix may miss the target, in squared linear-light
            distance, and still count as reaching it. Zero (the default) demands
            the best available reach, then the tightest inks. When it is non-zero,
            every mix that gets within the tolerance ties on reach, and the tie
            breaks towards *fewer inks* first and only then the narrowest
            luminance span of inks: the extra chromatic dots a four-ink mix
            needs to reach a near-neutral exactly are far more visible than a
            hue error too small to see.

    Returns:
        (H, W, 6) non-negative weights, each pixel's summing to one.
    """
    height, width, _ = linear.shape
    query = np.concatenate([linear, np.ones((height, width, 1), np.float32)], axis=-1)
    luma = (PALETTE_LINEAR @ LUMA_WEIGHTS).astype(np.float32)

    weights = np.zeros((height, width, len(PALETTE_LINEAR)), np.float32)
    closest = np.full((height, width), np.inf, np.float32)  # miss, bucketed by the tolerance
    fewest = np.zeros((height, width), np.float32)  # active-ink key; inert at zero tolerance
    nearest = np.full((height, width), np.inf, np.float32)  # raw miss
    tightest = np.full((height, width), np.inf, np.float32)
    for subset, solver in _mix_simplices():
        inks = PALETTE_LINEAR[list(subset)].astype(np.float32)
        candidate = np.clip(query @ solver, 0.0, None)
        candidate /= candidate.sum(-1, keepdims=True).clip(1e-9)
        miss = np.square((candidate @ inks) - linear).sum(-1)
        if reach_tolerance > 0.0:
            active = (candidate > 1e-6).sum(-1).astype(np.float32)
            bucketed = np.where(miss <= reach_tolerance, 0.0, miss)
        else:
            active = fewest  # constant: the key never discriminates
            bucketed = miss
        # The luminance span of the inks this mix actually uses: the brightest
        # less the darkest. A mix drawn from inks of similar lightness puts its
        # dots where the eye least notices them, so among ties on reach the
        # narrowest span wins. A candidate that uses nothing (numerically
        # possible after the clip) gets an infinite span and never wins.
        used = candidate > 1e-6
        ink_luma = luma[list(subset)]
        span = np.where(
            used.any(-1),
            np.where(used, ink_luma, -np.inf).max(-1) - np.where(used, ink_luma, np.inf).min(-1),
            np.inf,
        ).astype(np.float32)

        # Reach the colour first; then fewer inks (only with a tolerance); then the
        # best remaining reach, so a tolerated mix still tracks the target tone;
        # then the narrowest luminance span of inks.
        tied = bucketed < closest + 1e-9
        better = (
            (bucketed < closest - 1e-9)
            | (tied & (active < fewest))
            | (tied & (active == fewest) & (miss < nearest - 1e-9))
            | (tied & (active == fewest) & (miss < nearest + 1e-9) & (span < tightest))
        )
        closest = np.where(better, bucketed, closest)
        fewest = np.where(better, active, fewest)
        nearest = np.where(better, miss, nearest)
        tightest = np.where(better, span, tightest)
        padded = np.zeros_like(weights)
        padded[..., list(subset)] = candidate
        weights = np.where(better[..., None], padded, weights)
    return weights


def coverage_dither(img: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    """Dither by ink coverage rather than by perturbing the colour.

    Perturbing a colour and snapping to the nearest ink has nothing that makes the
    local average come back to the colour you started with: `nearest` is a Voronoi
    map and its expectation over the jitter is not its input. With six inks
    scattered through a 3-D space the cells are huge and lopsided, so that gap
    shows up as a flattened tone curve and a hue pulled towards whichever inks are
    crowded -- and no single jitter strength can fix it, because the distance to a
    cell boundary differs per pixel and per direction.

    So ask the other question. Solve for the ink proportions whose linear-light mix
    *is* the target colour, then spend the mask value on picking one ink out of
    that mixture. The expected local mix is then the target by construction, which
    is the same reason the two-ink case comes out exact.

    Args:
        img: (H, W, 3) sRGB float in [0, 1].
        threshold: (H, W) uniform variate in [0, 1) -- a blue-noise mask or a Bayer
            matrix. Only its spatial character differs; the ink counts do not.

    Returns:
        (H, W, 3) palette-exact sRGB image.
    """
    return PALETTE_NP[coverage_dither_indices(img, threshold)]


def coverage_dither_indices(img: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    """Palette indices chosen by coverage dithering, without an RGB round trip.

    The index form of `coverage_dither`: solve the ink proportions whose
    linear-light mix reproduces each pixel, then pick one ink by inverse-CDF
    sampling against the mask value. Returning indices lets the annealer
    initialize its discrete state directly instead of decoding colours back to
    indices, and keeps the NumPy reference and the CUDA path testable against
    each other.

    Args:
        img: (H, W, 3) sRGB float in [0, 1].
        threshold: (H, W) uniform variate in [0, 1).

    Returns:
        (H, W) uint8 palette indices in [0, len(PALETTE_NP)).
    """
    linear = srgb_to_linear(np.asarray(img, dtype=np.float32))
    weights = palette_mix_weights(linear)
    variate = np.asarray(threshold, dtype=np.float32)[..., None]
    # Inverse-CDF sampling: how many inks the variate has already walked past.
    index = (weights.cumsum(-1) < variate).sum(-1)
    return np.minimum(index, len(PALETTE_NP) - 1).astype(np.uint8)


def _palette_mix_weights_torch(
    linear: "torch.Tensor", reach_tolerance: float = 0.0
) -> "torch.Tensor":
    """Torch port of `palette_mix_weights`, for the CUDA coverage path.

    Same simplex enumeration, same clamping, same tie-breaking: the two
    implementations are required to agree index for index, so this is written
    as a direct translation rather than a re-derivation. The solver tensors are
    cached by device and dtype.

    Args:
        linear: (H, W, 3) linear-light RGB torch tensor on any device.
        reach_tolerance: see `palette_mix_weights`; the default zero-tolerance
            path is what the blue-noise initializer uses.

    Returns:
        (H, W, 6) non-negative weights, each pixel's summing to one.
    """
    import torch

    height, width, _ = linear.shape
    device, dtype = linear.device, linear.dtype
    palette_linear = torch.from_numpy(PALETTE_LINEAR).to(device=device, dtype=dtype)
    luma = (palette_linear @ torch.from_numpy(LUMA_WEIGHTS).to(device=device, dtype=dtype))

    query = torch.cat(
        (linear, torch.ones((height, width, 1), device=device, dtype=dtype)), dim=-1
    )
    weights = torch.zeros(
        (height, width, palette_linear.shape[0]), device=device, dtype=dtype
    )
    closest = torch.full((height, width), float("inf"), device=device, dtype=dtype)
    fewest = torch.zeros((height, width), device=device, dtype=dtype)
    nearest = torch.full((height, width), float("inf"), device=device, dtype=dtype)
    tightest = torch.full((height, width), float("inf"), device=device, dtype=dtype)

    for subset, solver_np in _mix_simplices():
        solver = torch.from_numpy(np.ascontiguousarray(solver_np)).to(
            device=device, dtype=dtype
        )
        subset_index = list(subset)
        inks = palette_linear[subset_index]
        candidate = torch.clamp(query @ solver, min=0.0)
        candidate = candidate / candidate.sum(-1, keepdim=True).clamp_min(1e-9)
        miss = ((candidate @ inks) - linear).square().sum(-1)
        if reach_tolerance > 0.0:
            active = (candidate > 1e-6).sum(-1).to(dtype)
            bucketed = torch.where(miss <= reach_tolerance, torch.zeros_like(miss), miss)
        else:
            active = fewest  # constant: the key never discriminates
            bucketed = miss

        used = candidate > 1e-6
        ink_luma = luma[subset_index]
        high = torch.where(used, ink_luma, torch.full_like(ink_luma, -torch.inf)).max(-1).values
        low = torch.where(used, ink_luma, torch.full_like(ink_luma, torch.inf)).min(-1).values
        span = torch.where(
            used.any(-1), (high - low), torch.full_like(high, torch.inf)
        ).to(dtype)

        tied = bucketed < closest + 1e-9
        better = (
            (bucketed < closest - 1e-9)
            | (tied & (active < fewest))
            | (tied & (active == fewest) & (miss < nearest - 1e-9))
            | (tied & (active == fewest) & (miss < nearest + 1e-9) & (span < tightest))
        )
        closest = torch.where(better, bucketed, closest)
        fewest = torch.where(better, active, fewest)
        nearest = torch.where(better, miss, nearest)
        tightest = torch.where(better, span, tightest)
        padded = torch.zeros_like(weights)
        padded[..., subset_index] = candidate
        weights = torch.where(better[..., None], padded, weights)
    return weights


def coverage_dither_indices_torch(
    image_linear: "torch.Tensor",
    threshold: "torch.Tensor",
    reach_tolerance: float = 0.0,
) -> "torch.Tensor":
    """CUDA-equivalent coverage dithering, returning palette indices.

    Preserves the NumPy algorithm exactly -- same simplices, same clamping,
    same tie-breaking, same inverse-CDF sampling -- so the accelerated path is
    a drop-in for the reference and can be validated index for index. The
    optimized state then starts on the GPU without an RGB round trip.

    Args:
        image_linear: (H, W, 3) linear-light RGB torch tensor (e.g. CUDA).
        threshold: (H, W) uniform variate in [0, 1).
        reach_tolerance: see `palette_mix_weights`.

    Returns:
        (H, W) uint8 palette indices in [0, len(PALETTE_LINEAR)).
    """
    import torch

    weights = _palette_mix_weights_torch(image_linear, reach_tolerance)
    variate = threshold.to(image_linear.dtype)[..., None]
    index = (weights.cumsum(-1) < variate).sum(-1)
    return index.clamp_max(len(PALETTE_LINEAR) - 1).to(torch.uint8)


def halftone_dither(
    img: np.ndarray,
    cell: float = 12.0,
    angle: float = 45.0,
    reach_tolerance: float = 3e-3,
    wander: float = 0.35,
) -> np.ndarray:
    """Clustered-dot halftone, for illustrations and flat-shaded content.

    Error diffusion worms and blue noise grain read as defects on a flat tint,
    where the eye wants either nothing or a deliberate texture; a regular screen
    is the deliberate one. This is `coverage_dither` with the variate drawn from
    a spot-function screen instead of a noise mask, so it keeps the same
    guarantee -- each ink's expected coverage is exactly its solved proportion,
    so a flat fill stays flat and the tone curve is not distorted.

    Two changes from the noise-mask version, both for the sake of the flat fill.
    The inks nest darkest-first (`_LUMINANCE_ORDER`), so the dark ink occupies
    the heart of the dot and grows outwards as its coverage rises, rather than
    inks stacking in palette order: a mid grey is a black dot on white, the way
    a halftone reads. And the mix is solved with a reach tolerance, so a
    near-neutral colour screens as the two neutral inks instead of an exact but
    busy four-ink rosette of chromatic dots.

    Args:
        img: (H, W, 3) sRGB float in [0, 1].
        cell: Screen pitch, in pixels. The default twelve-pixel dot is large
            enough to read as a deliberate screen -- stylized rather than
            grainy -- and fine enough to keep tonal resolution per cell.
        angle: Screen rotation, in degrees.
        reach_tolerance: How far a mix may miss the target and still count as
            reaching it; see `palette_mix_weights`.
        wander: How far each dot centre may stray from the lattice point, as a
            fraction of the pitch; see `_halftone_threshold`.

    Returns:
        (H, W, 3) palette-exact sRGB image.
    """
    linear = srgb_to_linear(np.asarray(img, dtype=np.float32))
    weights = palette_mix_weights(linear, reach_tolerance)
    variate = _halftone_threshold(*img.shape[:2], cell, angle, wander)[..., None]
    ordered = weights[..., _LUMINANCE_ORDER]
    index = (ordered.cumsum(-1) < variate).sum(-1)
    index = np.minimum(index, len(PALETTE_NP) - 1)
    return PALETTE_NP[_LUMINANCE_ORDER[index]]


KERNELS = {
    "floyd-steinberg": lambda img, args: floyd_steinberg(img),
    "floyd-steinberg-reference": lambda img, args: PALETTE_NP[
        floyd_steinberg_reference_indices(img)
    ],
    "iterative": lambda img, args: iterative_error_dither(img, iterations=args.iterations),
    "ordered": lambda img, args: ordered_dither(img, size=args.size),
    #"blue-noise-rgb": lambda img, args: blue_noise_dither_rgb(
    #    img,
    #    strength=args.noise_strength,
    #    chroma_strength=args.chroma_noise_strength,
    #),
    #"blue-noise-lab": lambda img, args: blue_noise_dither_lab(
    #    img,
    #    strength=args.noise_strength,
    #    chroma_strength=args.chroma_noise_strength,
    #),
    "blue-noise-mono": lambda img, args: blue_noise_dither_mono(img),
    "blue-floyd-steinberg": lambda img, args: blue_noise_floyd_steinberg(
        img, strength=args.diffusion_noise_strength
    ),
    "edge-floyd-steinberg": lambda img, args: edge_gate_floyd_steinberg(
        img, threshold=args.edge_threshold
    ),
    "dizzy": lambda img, args: dizzy_dither(img, layers=args.dizzy_layers),
    "edge-dizzy": lambda img, args: dizzy_dither(
        img, layers=args.dizzy_layers, edge_threshold=args.edge_threshold
    ),
    "coverage-dizzy": lambda img, args: dizzy_dither(
        img, layers=args.dizzy_layers, coverage=True
    ),
    "coverage-blue-noise": lambda img, args: coverage_dither(
        img, _blue_noise_threshold(*img.shape[:2])
    ),
    "coverage-ordered": lambda img, args: coverage_dither(
        img, _ordered_threshold(*img.shape[:2], args.size)
    ),
    "halftone": lambda img, args: halftone_dither(
        img, cell=args.halftone_cell, angle=args.halftone_angle
    ),
    "nop": lambda img, args: img,
}


def _render_one(input: str, out: str, fit: bool, kernel: str, args: argparse.Namespace) -> str:
    """Dither one image with one kernel and save it. Runs in a worker process."""
    import numpy as np
    from PIL import Image, ImageOps, UnidentifiedImageError

    input_path = Path(input)
    out_path = Path(out) if out else input_path.with_suffix(f".{kernel}.png")
    if out_path.is_dir():
        out_path = out_path / f"{input_path.stem}.{kernel}.png"
    if out_path.exists():
        return str(out_path)

    try:
        with Image.open(input_path) as handle:
            image = ImageOps.exif_transpose(handle).convert("RGB")
            if fit:
                from .image import fit_to_frame

                image = fit_to_frame(image)
            img = np.asarray(image, dtype=np.float32) / 255.0
    except UnidentifiedImageError:
        return ""

    if fit:
        import torch

        from .gamut import gamut_map_to_panel

        tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
        img = gamut_map_to_panel(tensor)[0].permute(1, 2, 0).numpy()

    dithered = KERNELS[kernel](img, args)
    result = Image.fromarray(np.round(dithered * 255.0).astype(np.uint8), "RGB")
    if kernel != "nop":
        result = result.quantize(dither=Image.Dither.NONE)
    result.save(out_path)
    return str(out_path)


def main(argv: Sequence[str] | None = None) -> int:
    """Dither one image with a classical kernel from the command line."""
    parser = argparse.ArgumentParser(description="Dither an image with a classical kernel")
    parser.add_argument("input", help="image to dither")
    parser.add_argument("--out", default="", help="output PNG (default: <input>.<kernel>.png)")
    parser.add_argument("--kernel", choices=sorted(KERNELS), default="floyd-steinberg")
    parser.add_argument(
        "--fit",
        action="store_true",
        help="fit the image to the panel frame and gamut map it",
    )
    parser.add_argument("--iterations", type=int, default=40, help="iterative kernel only")
    parser.add_argument("--size", type=int, default=8, help="ordered kernel Bayer size")
    parser.add_argument(
        "--noise-strength",
        type=float,
        default=30.0,
        help="blue-noise peak lightness perturbation, Oklab L units",
    )
    parser.add_argument(
        "--diffusion-noise-strength",
        type=float,
        default=0.05,
        help="blue-floyd-steinberg peak decision offset, in linear light",
    )
    parser.add_argument(
        "--dizzy-layers",
        type=int,
        default=DIZZY_LAYERS,
        help="dizzy kernel layer count (at least 9)",
    )
    parser.add_argument(
        "--edge-threshold",
        type=float,
        default=0.15,
        help="edge kernels: how much the edge map may differ between donor and "
        "target before error diffusion is gated off",
    )
    parser.add_argument(
        "--chroma-noise-strength",
        type=float,
        default=30.0,
        help="blue-noise peak a/b perturbation, Oklab units",
    )
    parser.add_argument(
        "--halftone-cell", type=float, default=12.0, help="halftone screen pitch, pixels"
    )
    parser.add_argument(
        "--halftone-angle", type=float, default=45.0, help="halftone screen rotation, degrees"
    )
    parser.add_argument("--all", action="store_true", help="run all kernels")
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    inputs = input_path.glob("*") if input_path.is_dir() else [input_path]
    inputs = [input_path for input_path in inputs if input_path.is_file()]

    kernels = [args.kernel] if not args.all else (
        "floyd-steinberg",
        "edge-floyd-steinberg",
        "coverage-ordered",
        "nop",
        "blue-noise-mono",
        "coverage-blue-noise",
        "blue-floyd-steinberg",
        "dizzy",
        "edge-dizzy",
        "coverage-dizzy",
    )

    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor() as pool:
        futures = [
            pool.submit(_render_one, str(input), args.out, args.fit, kernel, args)
            for input in inputs
            for kernel in kernels
        ]
        for future in futures:
            written = future.result()
            if written:
                print(written)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

