"""Resize photos to fit the panel."""

from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

# Photo frame limits: 1600x1200 (landscape) or 1200x1600 (portrait).
FRAME_LANDSCAPE = (1600, 1200)  # (W, H)
FRAME_PORTRAIT = (1200, 1600)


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
