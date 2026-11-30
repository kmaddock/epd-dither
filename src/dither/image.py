"""Load photos into working sRGB and resize them to fit the panel."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import ExifTags, Image, ImageCms, ImageFile, ImageOps

from .palette import linear_to_srgb

ImageFile.LOAD_TRUNCATED_IMAGES = True

# Photo frame limits: 1600x1200 (landscape) or 1200x1600 (portrait).
FRAME_LANDSCAPE = (1600, 1200)  # (W, H)
FRAME_PORTRAIT = (1200, 1600)


@lru_cache(maxsize=1)
def _srgb_profile() -> ImageCms.ImageCmsProfile:
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))


def _exif_is_adobe_rgb(image: Image.Image) -> bool:
    exif = image.getexif()
    exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
    colour_space = exif_ifd.get(ExifTags.Base.ColorSpace, exif.get(ExifTags.Base.ColorSpace))
    if colour_space in (1, 2):
        return colour_space == 2
    # DCF tags Adobe RGB as uncalibrated (65535) with interoperability index R03.
    if ExifTags.IFD.Interop not in exif_ifd:
        return False
    index = exif.get_ifd(ExifTags.IFD.Interop).get(ExifTags.Interop.InteropIndex)
    return index in ("R03", b"R03", b"R03\x00")


def _adobe_rgb_to_srgb(image: Image.Image) -> Image.Image:
    # Adobe RGB (1998) and sRGB share a D65 white point. Convert their linear primaries.
    r, g, b = ((np.asarray(image, dtype=np.float32) / 255.0) ** (563 / 256)).transpose(2, 0, 1)
    linear = np.stack((r + 0.398283 * (r - g), g, b + 0.042938 * (b - g)), axis=-1)
    return Image.fromarray(np.rint(linear_to_srgb(linear) * 255).astype(np.uint8))


def load_srgb(path: str | Path) -> Image.Image:
    """Decode and orient a photo, converting its declared colour space to sRGB."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source)
        profile = image.info.get("icc_profile")
        if profile:
            try:
                icc = ImageCms.ImageCmsProfile(BytesIO(profile))
                cms_input = image if image.mode in {"L", "CMYK", "LAB"} else image.convert("RGB")
                converted = ImageCms.profileToProfile(
                    cms_input, icc, _srgb_profile(),
                    renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC, outputMode="RGB",
                )
                if converted is not None:
                    return converted
            except (ImageCms.PyCMSError, OSError):
                # An unusable profile does not prevent loading via the remaining metadata.
                pass

        rgb = image.convert("RGB")
        if "srgb" not in image.info and _exif_is_adobe_rgb(image):
            return _adobe_rgb_to_srgb(rgb)
        return rgb


def fit_to_frame(img: Image.Image) -> Image.Image:
    """Resize an image so it fits the frame's max dimensions.

    Landscape-oriented images are constrained to 1600x1200, portrait ones to
    1200x1600. Aspect ratio is preserved; images already within bounds are
    returned unchanged.
    """
    max_w, max_h = FRAME_LANDSCAPE if img.width >= img.height else FRAME_PORTRAIT
    if img.width <= max_w and img.height <= max_h:
        return img
    scale = min(max_w / img.width, max_h / img.height)
    new_size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    return img.resize(new_size, Image.LANCZOS)
