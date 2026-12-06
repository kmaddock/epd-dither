"""6-colour e-ink palette, RGB<->LAB conversion, and pairwise Delta-E matrix.

The palette values are the sRGB values for a Spectra 6 e-ink panel
(black, white, red, yellow, green, blue). These are the *exact* RGB values that
must appear in the final output PNG and are shared by the renderers and CLI.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Palette definition (sRGB, 0..255)
# ---------------------------------------------------------------------------
# Spectra 6 e-ink panel colours, as used by the reference renders in validate/.
# Nominal rather than measured: black is near-pure and the primaries are fully
# saturated, giving ~20% more L* range than the measured panel values.
PALETTE_RGB_255: list[tuple[int, int, int]] = [
    (0x02, 0x02, 0x02),  # 0: black
    (224, 225, 222),  # 1: white
    (143,  34,  35),  # 2: red
    (224, 193,  50),  # 3: yellow
    ( 85, 116, 102),  # 4: green
    ( 48,  94, 182),  # 5: blue
]

PALETTE_NAMES: list[str] = ["black", "white", "red", "yellow", "green", "blue"]

NUM_COLOURS = len(PALETTE_RGB_255)


# ---------------------------------------------------------------------------
# RGB <-> LAB conversion (sRGB D65)
# ---------------------------------------------------------------------------
def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB (0..1) to linear RGB."""
    rgb = np.clip(rgb, 0.0, 1.0)
    mask = rgb <= 0.04045
    out = np.where(mask, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return out


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    """Convert linear RGB (0..1) to sRGB (0..1)."""
    lin = np.clip(lin, 0.0, 1.0)
    mask = lin <= 0.0031308
    out = np.where(mask, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)
    return out


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB (0..1, last dim = 3) to CIELAB."""
    lin = srgb_to_linear(rgb)
    # sRGB D65 matrix
    x = 0.4124564 * lin[..., 0] + 0.3575761 * lin[..., 1] + 0.1804375 * lin[..., 2]
    y = 0.2126729 * lin[..., 0] + 0.7151522 * lin[..., 1] + 0.0721750 * lin[..., 2]
    z = 0.0193339 * lin[..., 0] + 0.1191920 * lin[..., 1] + 0.9503041 * lin[..., 2]

    # D65 white point
    xn, yn, zn = 0.95047, 1.0, 1.08883
    x, y, z = x / xn, y / yn, z / zn

    def f(t: np.ndarray) -> np.ndarray:
        delta = 6.0 / 29.0
        return np.where(t > delta**3, np.cbrt(t), t / (3 * delta**2) + 4.0 / 29.0)

    fx, fy, fz = f(x), f(y), f(z)
    l_val = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([l_val, a, b], axis=-1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert LAB to sRGB (0..1)."""
    l_val, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (l_val + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0

    delta = 6.0 / 29.0

    def finv(t: np.ndarray) -> np.ndarray:
        return np.where(t > delta, t**3, 3 * delta**2 * (t - 4.0 / 29.0))

    xn, yn, zn = 0.95047, 1.0, 1.08883
    x = finv(fx) * xn
    y = finv(fy) * yn
    z = finv(fz) * zn

    r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    return linear_to_srgb(np.stack([r, g, b], axis=-1))


def rgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB (0..1) to Oklab with lightness on 0-100."""
    lin = srgb_to_linear(np.asarray(rgb, dtype=np.float32))
    return linear_to_oklab(lin)

def linear_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Convert linear-light RGB (0..1) to Oklab with lightness on 0-100."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    long = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    medium = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    short = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    long, medium, short = np.cbrt(long), np.cbrt(medium), np.cbrt(short)

    lightness = 0.2104542553 * long + 0.7936177850 * medium - 0.0040720468 * short
    a = 1.9779984951 * long - 2.4285922050 * medium + 0.4505937099 * short
    bb = 0.0259040371 * long + 0.7827717662 * medium - 0.8086757660 * short
    return np.stack([lightness, a, bb], axis=-1) * 100.0


def oklab_to_rgb(oklab: np.ndarray) -> np.ndarray:
    """Convert Oklab with lightness on 0-100 back to sRGB (0..1)."""
    scaled = np.asarray(oklab, dtype=np.float32) / 100.0
    lightness, a, b = scaled[..., 0], scaled[..., 1], scaled[..., 2]

    long = lightness + 0.3963377774 * a + 0.2158037573 * b
    medium = lightness - 0.1055613458 * a - 0.0638541728 * b
    short = lightness - 0.0894841775 * a - 1.2914855480 * b

    long, medium, short = long**3, medium**3, short**3

    r = 4.0767416621 * long - 3.3077115913 * medium + 0.2309699292 * short
    g = -1.2684380046 * long + 2.6097574011 * medium - 0.3413193965 * short
    blue = -0.0041960863 * long - 0.7034186147 * medium + 1.7076147010 * short
    return linear_to_srgb(np.stack([r, g, blue], axis=-1))


# ---------------------------------------------------------------------------
# Precomputed tensors
# ---------------------------------------------------------------------------
def palette_rgb(device: torch.device | str = "cpu") -> torch.Tensor:
    """Palette as a (NUM_COLOURS, 3) float tensor in [0, 1]."""
    return torch.tensor(
        np.array(PALETTE_RGB_255, dtype=np.float32) / 255.0, device=device
    )


def palette_reference_rgb(device: torch.device | str = "cpu") -> torch.Tensor:
    """All 36 ordered pairwise linear-light mixes followed by eight grays."""
    palette = palette_rgb(device)
    linear_palette = torch.where(
        palette <= 0.04045,
        palette / 12.92,
        ((palette + 0.055) / 1.055) ** 2.4,
    )
    linear_mixes = (linear_palette[:, None, :] + linear_palette[None, :, :]) / 2.0
    mixes = torch.where(
        linear_mixes <= 0.0031308,
        12.92 * linear_mixes,
        1.055 * linear_mixes ** (1.0 / 2.4) - 0.055,
    ).reshape(-1, 3)
    grey_values = torch.linspace(0.0, 1.0, 8, device=device)
    greys = grey_values[:, None].expand(8, 3)
    return torch.cat((mixes, greys))


def palette_lab_np() -> np.ndarray:
    """Palette as (NUM_COLOURS, 3) float array in LAB space."""
    rgb = np.array(PALETTE_RGB_255, dtype=np.float32) / 255.0
    return rgb_to_lab(rgb)


# The panel's inks span far less lightness than a photograph, so targets have
# to be mapped into this range before they can be asked for.
PANEL_BLACK_LSTAR: float = float(palette_lab_np()[0, 0])
PANEL_WHITE_LSTAR: float = float(palette_lab_np()[1, 0])


@lru_cache(maxsize=1)
def panel_gamut_halfspaces() -> tuple[np.ndarray, np.ndarray]:
    """Half-spaces bounding the inks' convex hull in linear light.

    Spatial dithering can only average inks, so the colours the panel can show
    are exactly that hull. Returns unit normals and offsets for which a colour
    is reachable when ``normals @ colour + offsets <= 0`` on every face.

    With six vertices the faces are cheap to enumerate directly: take the plane
    through each triple and keep it when every remaining ink lies on one side.
    """
    # Classify faces in float64: float32 rounding can put a vertex on the
    # wrong side of its own plane and cause a real face to be discarded.
    points = srgb_to_linear(np.array(PALETTE_RGB_255, dtype=np.float64) / 255.0)
    normals: list[np.ndarray] = []
    offsets: list[float] = []
    for i, j, k in combinations(range(points.shape[0]), 3):
        normal = np.cross(points[j] - points[i], points[k] - points[i])
        length = float(np.linalg.norm(normal))
        if length < 1e-12:  # collinear triple spans no plane
            continue
        normal = normal / length
        offset = float(-normal @ points[i])
        distances = points @ normal + offset
        if np.all(distances <= 1e-9):
            normals.append(normal)
            offsets.append(offset)
        elif np.all(distances >= -1e-9):
            normals.append(-normal)
            offsets.append(-offset)
    return np.array(normals, dtype=np.float32), np.array(offsets, dtype=np.float32)


def delta_e_matrix() -> np.ndarray:
    """Pairwise CIEDE2000 distance matrix (NUM_COLOURS, NUM_COLOURS)."""
    lab = palette_lab_np()
    n = lab.shape[0]
    d = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            d[i, j] = ciede2000(lab[i], lab[j])
    return d


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> float:
    """CIEDE2000 colour difference between two LAB colours."""
    l1, a1, b1 = lab1
    l2, a2, b2 = lab2

    c1 = np.hypot(a1, b1)
    c2 = np.hypot(a2, b2)
    cbar = (c1 + c2) / 2.0
    cbar7 = cbar**7
    g = 0.5 * (1.0 - np.sqrt(cbar7 / (cbar7 + 25.0**7)))
    a1p = (1.0 + g) * a1
    a2p = (1.0 + g) * a2
    c1p = np.hypot(a1p, b1)
    c2p = np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dl = l2 - l1
    dc = c2p - c1p
    dh = 0.0
    if c1p * c2p != 0.0:
        dhp = h2p - h1p
        if dhp > 180.0:
            dhp -= 360.0
        elif dhp < -180.0:
            dhp += 360.0
        dh = 2.0 * np.sqrt(c1p * c2p) * np.sin(np.radians(dhp) / 2.0)

    lbar = (l1 + l2) / 2.0
    cbarp = (c1p + c2p) / 2.0
    hbar = (h1p + h2p) / 2.0
    if c1p * c2p != 0.0:
        if abs(h1p - h2p) > 180.0:
            hbar = (h1p + h2p + 360.0) / 2.0 if h1p + h2p < 360.0 else (h1p + h2p - 360.0) / 2.0
    t = (
        1.0
        - 0.17 * np.cos(np.radians(hbar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hbar))
        + 0.32 * np.cos(np.radians(3.0 * hbar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hbar - 63.0))
    )
    dtheta = 30.0 * np.exp(-(((hbar - 275.0) / 25.0) ** 2))
    rc = 2.0 * np.sqrt(cbarp**7 / (cbarp**7 + 25.0**7))
    sl = 1.0 + (0.015 * (lbar - 50.0) ** 2) / np.sqrt(20.0 + (lbar - 50.0) ** 2)
    sc = 1.0 + 0.045 * cbarp
    rt = -np.sin(np.radians(2.0 * dtheta)) * rc
    sh = 1.0 + 0.015 * cbarp * t

    dl /= sl
    dc /= sc
    dh /= sh
    return float(np.sqrt(dl**2 + dc**2 + dh**2 + rt * dc * dh))


def ciede2000_vectorized(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """Elementwise CIEDE2000 between two (..., 3) LAB arrays.

    Matches ``ciede2000`` exactly but operates on whole arrays, so image-wide
    Delta-E maps don't need a per-pixel Python loop.
    """
    l1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    l2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    c1 = np.hypot(a1, b1)
    c2 = np.hypot(a2, b2)
    cbar = (c1 + c2) / 2.0
    cbar7 = cbar**7
    g = 0.5 * (1.0 - np.sqrt(cbar7 / (cbar7 + 25.0**7)))
    a1p = (1.0 + g) * a1
    a2p = (1.0 + g) * a2
    c1p = np.hypot(a1p, b1)
    c2p = np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0

    dl = l2 - l1
    dc = c2p - c1p
    both_chromatic = (c1p * c2p) != 0.0
    dhp = h2p - h1p
    dhp = np.where(dhp > 180.0, dhp - 360.0, np.where(dhp < -180.0, dhp + 360.0, dhp))
    dh = np.where(both_chromatic, 2.0 * np.sqrt(c1p * c2p) * np.sin(np.radians(dhp) / 2.0), 0.0)

    lbar = (l1 + l2) / 2.0
    cbarp = (c1p + c2p) / 2.0
    hsum = h1p + h2p
    hbar = hsum / 2.0
    opposite_hues = both_chromatic & (np.abs(h1p - h2p) > 180.0)
    hbar = np.where(opposite_hues, np.where(hsum < 360.0, (hsum + 360.0) / 2.0, (hsum - 360.0) / 2.0), hbar)
    t = (
        1.0
        - 0.17 * np.cos(np.radians(hbar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hbar))
        + 0.32 * np.cos(np.radians(3.0 * hbar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hbar - 63.0))
    )
    dtheta = 30.0 * np.exp(-(((hbar - 275.0) / 25.0) ** 2))
    rc = 2.0 * np.sqrt(cbarp**7 / (cbarp**7 + 25.0**7))
    sl = 1.0 + (0.015 * (lbar - 50.0) ** 2) / np.sqrt(20.0 + (lbar - 50.0) ** 2)
    sc = 1.0 + 0.045 * cbarp
    rt = -np.sin(np.radians(2.0 * dtheta)) * rc
    sh = 1.0 + 0.015 * cbarp * t

    dl = dl / sl
    dc = dc / sc
    dh = dh / sh
    return np.sqrt(dl**2 + dc**2 + dh**2 + rt * dc * dh)
