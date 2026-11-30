"""Palette-exact dithering for six-colour e-paper displays."""


from pillow_heif import register_heif_opener

from .palette import (
    NUM_COLOURS,
    PALETTE_NAMES,
    PALETTE_RGB_255,
    delta_e_matrix,
    palette_rgb,
    rgb_to_lab,
)
from .render import hard_argmax, render, render_hard

# Let PIL open .heic/.heif photos (e.g. iPhone shots) anywhere in the package.
register_heif_opener()

__all__ = [
    "NUM_COLOURS",
    "PALETTE_NAMES",
    "PALETTE_RGB_255",
    "delta_e_matrix",
    "palette_rgb",
    "rgb_to_lab",
    "render",
    "render_hard",
    "hard_argmax",
]
