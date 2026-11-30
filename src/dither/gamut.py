"""Panel gamut mapping and tensor sRGB conversions."""

from functools import lru_cache

import torch

from .palette import (
    PANEL_BLACK_LSTAR,
    PANEL_WHITE_LSTAR,
    palette_rgb,
    panel_gamut_halfspaces,
)

PANEL_CHROMA_KNEE = 0.2
PANEL_CHROMA_STRENGTH = 1.0
# Print-curve slopes, relative to a contrast-preserving 1.0. Shadows above 1
# because the raised black point bunches them; highlights below because that
# is where the range has to be found.
PANEL_SHADOW_GAIN = 1.6
PANEL_HIGHLIGHT_SHOULDER = 0.25
PANEL_TOE_END = 0.16
PANEL_SHOULDER_START = 0.62
_TONE_CURVE_SAMPLES = 1024

def srgb_to_linear(rgb: torch.Tensor) -> torch.Tensor:
    """Convert normalized sRGB values to linear-light RGB."""
    rgb = rgb.clamp(0.0, 1.0)
    return torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear: torch.Tensor) -> torch.Tensor:
    """Convert linear-light RGB to normalized sRGB."""
    linear = linear.clamp(0.0, 1.0)
    # clamp_min keeps the unselected power branch finite so its masked-out
    # gradient cannot poison the result with NaN.
    safe = linear.clamp_min(torch.finfo(linear.dtype).tiny)
    return torch.where(
        linear <= 0.0031308, 12.92 * linear, 1.055 * safe ** (1.0 / 2.4) - 0.055
    )


# ---------------------------------------------------------------------------
# Panel gamut mapping
# ---------------------------------------------------------------------------
def _lightness_from_luminance(luminance: torch.Tensor) -> torch.Tensor:
    """CIE L* from linear-light luminance."""
    delta = 6.0 / 29.0
    curved = 116.0 * luminance.clamp_min(delta**3) ** (1.0 / 3.0) - 16.0
    return torch.where(
        luminance > delta**3, curved, luminance * 116.0 / (3.0 * delta**2)
    )


def _luminance_from_lightness(lightness: torch.Tensor) -> torch.Tensor:
    """Linear-light luminance from CIE L*."""
    delta = 6.0 / 29.0
    f = (lightness + 16.0) / 116.0
    return torch.where(f > delta, f**3, lightness * 3.0 * delta**2 / 116.0)


def _smoothstep(edge0: float, edge1: float, x: torch.Tensor) -> torch.Tensor:
    t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@lru_cache(maxsize=8)
def _tone_curve(device_type: str, dtype: torch.dtype) -> torch.Tensor:
    """The print curve on [0, 1], sampled uniformly and normalised.

    Built from its slope rather than its values. Shadows run steeper than 1 to
    pull apart tones that the raised black point would otherwise bunch into
    mud, midtones sit near 1 so natural contrast survives, and a shoulder lets
    highlights taper into panel white instead of clipping flat against it.
    Integrating the slope and then normalising makes the result span the panel
    exactly whatever the slopes are, so only their ratio is a free choice.
    """
    u = torch.linspace(0.0, 1.0, _TONE_CURVE_SAMPLES, device=device_type, dtype=dtype)
    slope = (
        PANEL_SHADOW_GAIN
        + (1.0 - PANEL_SHADOW_GAIN) * _smoothstep(0.0, PANEL_TOE_END, u)
        + (PANEL_HIGHLIGHT_SHOULDER - 1.0) * _smoothstep(PANEL_SHOULDER_START, 1.0, u)
    )
    cumulative = torch.cat([u.new_zeros(1), torch.cumulative_trapezoid(slope, u)])
    return cumulative / cumulative[-1]


def _fit_lightness_to_panel(
    lightness: torch.Tensor, low: float, high: float
) -> torch.Tensor:
    """Map L* 0-100 onto [low, high] through the print curve."""
    curve = _tone_curve(lightness.device.type, lightness.dtype)
    position = (lightness / 100.0).clamp(0.0, 1.0) * (curve.numel() - 1)
    index = position.floor().to(torch.int32).clamp(max=curve.numel() - 2)
    frac = position - index
    curved = curve[index] * (1.0 - frac) + curve[index + 1] * frac
    return low + (high - low) * curved


# Caps the shadow gain at 8x so near-black pixels, whose chromaticity is noise,
# are not amplified into saturated colour.
_SHADOW_GAIN_FLOOR = ((PANEL_BLACK_LSTAR + 16.0) / 116.0) ** 3 / 8.0


@lru_cache(maxsize=8)
def _panel_halfspace_tensors(
    device_type: str, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cached (faces, 3) normals and (faces, 1, 1) offsets of the ink hull."""
    normals, offsets = panel_gamut_halfspaces()
    return (
        torch.tensor(normals, device=device_type, dtype=dtype),
        torch.tensor(offsets, device=device_type, dtype=dtype).view(-1, 1, 1),
    )


def _compress_chroma_to_hull(
    linear: torch.Tensor, axis: torch.Tensor, knee: float
) -> torch.Tensor:
    """Roll chroma that no ink mixture can reach back onto the hull.

    Compression runs along the line from the panel's grey axis to the colour,
    which leaves luminance untouched because the axis point already carries the
    colour's luminance. The roll-off is asymptotic, so distinct out-of-gamut
    colours stay distinct instead of collapsing onto a shared boundary point.
    """
    normals, offsets = _panel_halfspace_tensors(linear.device.type, linear.dtype)
    direction = linear - axis
    axis_distance = torch.einsum("...chw,fc->...fhw", axis, normals) + offsets
    step = torch.einsum("...chw,fc->...fhw", direction, normals)
    # How far along `direction` the hull boundary lies; faces the line runs
    # parallel to or away from never bound it.
    eps = torch.finfo(linear.dtype).eps
    reach = torch.where(
        step > eps, -axis_distance / step.clamp_min(eps), torch.full_like(step, 1e9)
    )
    boundary = reach.amin(dim=-3, keepdim=True).clamp_min(eps)

    excess = 1.0 / boundary
    held = excess.clamp_min(1.0 - knee)
    # Power-law roll-off rather than exponential: it approaches the boundary
    # slowly enough that colours far outside the hull stay ordered instead of
    # collapsing onto a shared boundary point.
    rolled = 1.0 - knee * knee / (held - 1.0 + 2.0 * knee)
    scale = torch.where(excess <= 1.0 - knee, torch.ones_like(excess), rolled / held)
    return axis + direction * scale


def gamut_map_to_panel(
    rgb: torch.Tensor,
    chroma_knee: float = PANEL_CHROMA_KNEE,
    chroma_strength: float = PANEL_CHROMA_STRENGTH,
) -> torch.Tensor:
    """Fit a target into the lightness and chroma the panel can reproduce.

    A photograph spans L* 0-100 and the whole sRGB gamut, while the inks span
    roughly L* 1-80 and only the colours inside their convex hull. Scoring a
    render against the raw target therefore asks for lightness and saturation no
    ink mixture can reach, and the optimizer answers by clipping, which is what
    crushed blacks, blown highlights, and blocked colour are.

    Lightness goes through the print curve first, which preserves chromaticity
    because it is a luminance-only rescale. Chroma is then compressed towards
    the grey axis at the colour's own luminance, which preserves lightness.
    `chroma_strength` below 1 pulls reachable colours in too; the panel's chroma
    ceiling swings from C* 6 to 68 across the lightness range, so unlike
    lightness there is no single target range and the per-pixel hull roll-off
    has to carry the fit.
    """
    if not 0.0 < chroma_knee < 1.0:
        raise ValueError("chroma_knee must be in (0, 1)")
    if not 0.0 < chroma_strength <= 1.0:
        raise ValueError("chroma_strength must be in (0, 1]")
    weights = rgb.new_tensor((0.2126729, 0.7151522, 0.0721750)).view(3, 1, 1)
    linear = srgb_to_linear(rgb)
    luminance = (linear * weights).sum(dim=-3, keepdim=True)
    mapped = _fit_lightness_to_panel(
        _lightness_from_luminance(luminance),
        PANEL_BLACK_LSTAR,
        PANEL_WHITE_LSTAR,
    )

    palette = srgb_to_linear(palette_rgb(rgb.device).to(rgb.dtype))
    black = palette[0].view(3, 1, 1)
    white = palette[1].view(3, 1, 1)
    endpoints = (palette[:2] * rgb.new_tensor((0.2126729, 0.7151522, 0.0721750))).sum(1)
    # Additive over the ink black, not a pure gain: the panel cannot emit less
    # than its black, and a multiplicative rescale can never lift zero off zero.
    lift = (_luminance_from_lightness(mapped) - endpoints[0]).clamp_min(0.0)
    toned = black + linear * (lift / luminance.clamp_min(_SHADOW_GAIN_FLOOR))

    mix = ((toned * weights).sum(dim=-3, keepdim=True) - endpoints[0]) / (
        endpoints[1] - endpoints[0]
    )
    axis = black + mix.clamp(0.0, 1.0) * (white - black)
    if chroma_strength < 1.0:
        toned = axis + (toned - axis) * chroma_strength
    return linear_to_srgb(_compress_chroma_to_hull(toned, axis, chroma_knee))


