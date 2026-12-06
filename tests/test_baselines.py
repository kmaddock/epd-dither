"""Tests for the classical baselines."""

from argparse import Namespace
from struct import pack_into, unpack_from

import numpy as np
import pytest
from PIL import ExifTags, Image, ImageCms

from dither.baselines import (
    PALETTE_LINEAR,
    PALETTE_NP,
    _edge_gated_floyd_steinberg_indices_numpy,
    _floyd_steinberg_indices_numpy,
    _render_one,
    bayer_matrix,
    blue_noise_dither_rgb as blue_noise_dither,
    coverage_dither,
    dizzy_dither_indices,
    edge_gate_floyd_steinberg,
    edge_gate_floyd_steinberg_indices,
    edge_map,
    floyd_steinberg,
    floyd_steinberg_indices,
    floyd_steinberg_reference_indices,
    halftone_dither,
    main,
    ordered_dither,
)
from dither.native import load_extension
from dither.palette import linear_to_srgb, srgb_to_linear


def test_bayer_matrix_normalised():
    m = bayer_matrix(8)
    assert m.shape == (8, 8)
    assert m.min() >= 0.0 and m.max() <= 1.0


def test_floyd_steinberg_palette_exact():
    img = np.random.rand(32, 32, 3).astype(np.float32)
    out = floyd_steinberg(img)
    assert out.shape == img.shape
    # Every pixel must be one of the palette colours.
    for c in range(3):
        vals = set(np.round(out[..., c] * 255).astype(int).flatten().tolist())
        assert vals <= set(np.round(PALETTE_NP[:, c] * 255).astype(int).tolist())


@pytest.mark.parametrize(
    ("options", "error"),
    [
        (["--kernel", "iterative"], "invalid choice: 'iterative'"),
        (["--iterations", "4"], "unrecognized arguments: --iterations 4"),
    ],
)
def test_cli_rejects_removed_iterative_options(options, error, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["input.png", *options])
    assert exc.value.code == 2
    assert error in capsys.readouterr().err


def _adobe_rgb_profile(srgb_profile):
    # Build a portable matrix profile using Adobe RGB (1998)'s D50 PCS values.
    profile = bytearray(srgb_profile)
    colorants = {
        b"rXYZ": (0x9C18, 0x4FA5, 0x04FC),
        b"gXYZ": (0x348D, 0xA02C, 0x0F95),
        b"bXYZ": (0x2631, 0x102F, 0xBE9C),
    }
    for i in range(unpack_from(">I", profile, 128)[0]):
        tag, offset, _ = unpack_from(">4sII", profile, 132 + 12 * i)
        if tag in colorants:
            pack_into(">3i", profile, offset + 8, *colorants[tag])
        elif tag in {b"rTRC", b"gTRC", b"bTRC"}:
            pack_into(">4sIHHI", profile, offset, b"para", 0, 0, 0, 563 * 256)
    return bytes(profile)


@pytest.mark.parametrize("profile_space", ["adobe", "srgb", "invalid"])
def test_render_one_honours_embedded_profile(tmp_path, profile_space):
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    profile, exif_space, expected = {
        "adobe": (_adobe_rgb_profile(srgb), 1, (113, 161, 92)),
        "srgb": (srgb, 2, (128, 160, 96)),
        "invalid": (b"not an ICC profile", 1, (128, 160, 96)),
    }[profile_space]
    source = tmp_path / "input.png"
    output = tmp_path / "output.png"
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 6
    exif[ExifTags.IFD.Exif] = {ExifTags.Base.ColorSpace: exif_space}
    Image.new("RGB", (2, 1), (128, 160, 96)).save(source, icc_profile=profile, exif=exif)

    _render_one(str(source), str(output), False, "nop", Namespace())

    with Image.open(output) as result:
        assert result.size == (1, 2)
        np.testing.assert_array_equal(np.asarray(result)[:, 0], [expected, expected])


def test_ordered_dither_palette_exact():
    img = np.random.rand(32, 32, 3).astype(np.float32)
    out = ordered_dither(img)
    assert out.shape == img.shape


def test_halftone_dither_palette_exact():
    img = np.random.default_rng(2).random((32, 32, 3), dtype=np.float32)
    out = halftone_dither(img)
    assert out.shape == img.shape
    assert np.all(np.any(np.all(out[..., None, :] == PALETTE_NP, axis=-1), axis=-1))


def test_halftone_dot_grows_with_coverage():
    """A flat tint must hold its tone: ink count tracks the target luminance."""
    luma = PALETTE_LINEAR @ np.array([0.2126729, 0.7151522, 0.0721750], dtype=np.float32)
    black, white = int(np.argmin(luma)), int(np.argmax(luma))
    for grey in (0.25, 0.5):
        img = np.full((64, 64, 3), grey, dtype=np.float32)
        out = halftone_dither(img, cell=4.0)
        # A neutral grey well inside the hull screens as the two neutral inks,
        # not an exact but busy rosette of chromatic ones.
        inks = {tuple(row) for row in np.unique(out.reshape(-1, 3), axis=0).tolist()}
        assert inks <= {
            tuple(PALETTE_NP[black].tolist()),
            tuple(PALETTE_NP[white].tolist()),
        }
        target_y = srgb_to_linear(img)[..., 0].mean()  # grey: r == luminance
        out_y = (srgb_to_linear(out) * [0.2126729, 0.7151522, 0.0721750]).sum(-1).mean()
        assert out_y == pytest.approx(target_y, abs=0.01)


def test_halftone_forms_regular_dots():
    """On a flat mid grey the screen must cluster: runs of same-ink pixels."""
    img = np.full((64, 64, 3), 0.5, dtype=np.float32)
    out = halftone_dither(img, cell=6.0)
    same_ink = np.all(out[:, 1:] == out[:, :-1], axis=-1)
    # Chance clustering for a ~60/40 two-ink field is 0.52; the screen should
    # leave most horizontal neighbours sharing an ink.
    assert same_ink.mean() > 0.7


def test_blue_noise_dither_palette_exact():
    img = np.random.rand(32, 32, 3).astype(np.float32)
    out = blue_noise_dither(img)
    assert out.shape == img.shape


def test_floyd_steinberg_preserves_linear_light_luminance():
    """Error must be diffused in linear light, not in sRGB or Lab."""
    luminance_weights = np.array([0.2126729, 0.7151522, 0.0721750], dtype=np.float32)
    # Greys chosen inside the panel gamut, which tops out well below white.
    for grey in (0.25, 0.45, 0.65):
        img = np.full((64, 64, 3), grey, dtype=np.float32)
        out = floyd_steinberg(img)
        target_y = (srgb_to_linear(img) * luminance_weights).sum(-1).mean()
        out_y = (srgb_to_linear(out) * luminance_weights).sum(-1).mean()
        assert out_y == pytest.approx(target_y, abs=0.01)


@pytest.mark.parametrize("scan", [floyd_steinberg_indices, floyd_steinberg_reference_indices])
def test_floyd_steinberg_preserves_colour_next_to_diagonal_edge(scan):
    left = np.array([0.68, 0.01, 0.07, 0.01, 0.23, 0], dtype=np.float32) @ PALETTE_LINEAR
    right = np.array([0.59, 0, 0.04, 0.24, 0.12, 0.01], dtype=np.float32) @ PALETTE_LINEAR
    y, x = np.indices((48, 64))
    edge = 38 - y // 2
    target = np.where((x < edge)[..., None], left, right)
    output = PALETTE_LINEAR[scan(linear_to_srgb(target))]
    patch = (y >= 16) & (x >= edge + 4) & (x < edge + 20)
    np.testing.assert_allclose(output[patch].mean(axis=0), right, atol=0.006, rtol=0)


@pytest.mark.skipif(load_extension() is None, reason="no C++ toolchain available")
@pytest.mark.parametrize(
    "image",
    [
        np.random.default_rng(2).random((48, 48, 3), dtype=np.float32),
        np.full((32, 32, 3), 0.5, dtype=np.float32),
        np.zeros((16, 16, 3), dtype=np.float32),
        np.ones((16, 16, 3), dtype=np.float32),
        # Non-square and odd-sized: exercises the row/column edge branches.
        np.random.default_rng(3).random((17, 41, 3), dtype=np.float32),
    ],
)
def test_native_floyd_steinberg_matches_numpy_reference(image):
    """The kernel is a rewrite of a float32 scan, so it must agree exactly."""
    reference = _floyd_steinberg_indices_numpy(srgb_to_linear(image).astype(np.float32))
    assert np.array_equal(floyd_steinberg_indices(image), reference)


@pytest.mark.skipif(load_extension() is None, reason="no C++ toolchain available")
def test_native_floyd_steinberg_custom_palette_matches_numpy_reference():
    """A custom palette must run through the accelerated backend, agreeing exactly."""
    image = np.random.default_rng(11).random((32, 32, 3), dtype=np.float32)
    palette = np.array(
        [[0.0, 0.0, 0.0], [0.2, 0.1, 0.05], [0.5, 0.4, 0.3], [0.8, 0.7, 0.6], [1.0, 1.0, 1.0]],
        dtype=np.float32,
    )
    linear = srgb_to_linear(image).astype(np.float32)
    palette_linear = srgb_to_linear(palette).astype(np.float32)
    reference = _floyd_steinberg_indices_numpy(linear, palette_linear)
    assert np.array_equal(floyd_steinberg_indices(image, palette), reference)
    # The returned image must be palette-exact.
    out = floyd_steinberg(image, palette)
    assert np.all(np.any(np.all(out[..., None, :] == palette, axis=-1), axis=-1))


def test_edge_map_range_and_shape():
    img = np.random.default_rng(4).random((32, 24, 3), dtype=np.float32)
    edge = edge_map(img)
    assert edge.shape == (32, 24)
    assert edge.min() >= 0.0 and edge.max() <= 1.0


def test_edge_map_zero_on_flat_image():
    img = np.full((16, 16, 3), 0.5, dtype=np.float32)
    assert np.all(edge_map(img) == 0.0)


def test_edge_map_peaks_on_a_step():
    img = np.zeros((16, 16, 3), dtype=np.float32)
    img[:, 8:] = 1.0
    edge = edge_map(img)
    assert edge[:, 7:9].max() > edge[:, :4].max()


def test_edge_gate_floyd_steinberg_palette_exact():
    img = np.random.default_rng(5).random((32, 32, 3), dtype=np.float32)
    out = edge_gate_floyd_steinberg(img)
    assert out.shape == img.shape
    assert np.all(np.any(np.all(out[..., None, :] == PALETTE_NP, axis=-1), axis=-1))


def test_edge_gate_floyd_steinberg_flat_matches_plain():
    """No edges means every gate is open, so the scan is plain Floyd-Steinberg."""
    img = np.full((24, 24, 3), 0.4, dtype=np.float32)
    assert np.array_equal(
        edge_gate_floyd_steinberg_indices(img), floyd_steinberg_indices(img)
    )


def test_edge_gate_floyd_steinberg_reduces_bleed_at_a_hard_edge():
    """Gating should keep the dark side darker than the plain scan does."""
    img = np.zeros((32, 32, 3), dtype=np.float32)
    img[:, 16:] = 1.0
    out = edge_gate_floyd_steinberg(img, threshold=0.05)
    # The left half has no light ink to borrow from across the gate, so it must
    # stay far darker than plain Floyd-Steinberg, which pulls white over.
    gated_y = (srgb_to_linear(out[:, :16]) * [0.2126729, 0.7151522, 0.0721750]).sum(-1).mean()
    plain_y = (
        srgb_to_linear(floyd_steinberg(img)[:, :16]) * [0.2126729, 0.7151522, 0.0721750]
    ).sum(-1).mean()
    assert gated_y < plain_y


def test_edge_gate_floyd_steinberg_threshold_one_matches_plain():
    """A threshold of one never gates: the map spans [0, 1], so all is open."""
    img = np.random.default_rng(6).random((20, 20, 3), dtype=np.float32)
    assert np.array_equal(
        edge_gate_floyd_steinberg_indices(img, threshold=1.0),
        floyd_steinberg_indices(img),
    )


@pytest.mark.skipif(load_extension() is None, reason="no C++ toolchain available")
@pytest.mark.parametrize(
    "image",
    [
        np.random.default_rng(7).random((48, 48, 3), dtype=np.float32),
        np.zeros((16, 16, 3), dtype=np.float32),
        # Non-square and odd-sized: exercises the row/column edge branches.
        np.random.default_rng(8).random((17, 41, 3), dtype=np.float32),
    ],
)
def test_native_edge_gate_floyd_steinberg_matches_numpy_reference(image):
    """The gated native kernel must agree with the numpy scan index for index."""
    from dither.baselines import _edge_gate

    linear = srgb_to_linear(image).astype(np.float32)
    gates = _edge_gate(edge_map(image), 0.15)
    reference = _edge_gated_floyd_steinberg_indices_numpy(linear, gates)
    assert np.array_equal(edge_gate_floyd_steinberg_indices(image, 0.15), reference)


def test_edge_gate_dizzy_palette_exact():
    img = np.random.default_rng(9).random((16, 16, 3), dtype=np.float32)
    out = dizzy_dither_indices(img, edge_threshold=0.15, device="cpu")
    assert out.shape == (16, 16)
    assert np.all(out < len(PALETTE_NP))


def test_edge_gate_dizzy_flat_matches_plain():
    """On a flat image the gate is always open, so dizzy is unchanged."""
    img = np.full((16, 16, 3), 0.4, dtype=np.float32)
    assert np.array_equal(
        dizzy_dither_indices(img, device="cpu", edge_threshold=0.15),
        dizzy_dither_indices(img, device="cpu"),
    )


@pytest.mark.parametrize("kernel", ["edge-floyd-steinberg", "dizzy", "edge-dizzy"])
def test_diffusion_preserves_channel_means_on_diagonal_stripes(kernel, monkeypatch):
    from dither import baselines

    light = np.array([0.54, 0.01, 0.09, 0.12, 0.23, 0.01], dtype=np.float32) @ PALETTE_LINEAR
    dark = np.array([0.71, 0, 0.02, 0.10, 0.17, 0], dtype=np.float32) @ PALETTE_LINEAR
    y, x = np.indices((64, 96))
    target = np.where((((x + 2 * y) % 21) < 10)[..., None], dark, light)
    image = linear_to_srgb(target)

    def render():
        if kernel == "edge-floyd-steinberg":
            return edge_gate_floyd_steinberg_indices(image)
        return dizzy_dither_indices(
            image, device="cpu", edge_threshold=0.15 if kernel == "edge-dizzy" else None,
        )

    indices = render()
    np.testing.assert_allclose((PALETTE_LINEAR[indices] - target).mean((0, 1)), 0, atol=0.008)
    monkeypatch.setattr(baselines, "load_extension", lambda: None)
    np.testing.assert_array_equal(render(), indices)


# ---------------------------------------------------------------------------
# Coverage index output and its CUDA parity
# ---------------------------------------------------------------------------
def test_coverage_dither_indices_matches_rgb_form():
    """The index form must agree with the RGB form it replaces."""
    from dither.baselines import _blue_noise_threshold, coverage_dither_indices

    img = np.random.default_rng(21).random((32, 32, 3), dtype=np.float32)
    threshold = _blue_noise_threshold(*img.shape[:2])
    indices = coverage_dither_indices(img, threshold)
    rgb = coverage_dither(img, threshold)
    assert np.array_equal(PALETTE_NP[indices], rgb)


def test_coverage_dither_indices_are_valid_uint8():
    from dither.baselines import _blue_noise_threshold, coverage_dither_indices

    img = np.random.default_rng(22).random((17, 41, 3), dtype=np.float32)
    threshold = _blue_noise_threshold(*img.shape[:2])
    indices = coverage_dither_indices(img, threshold)
    assert indices.dtype == np.uint8
    assert indices.shape == (17, 41)
    assert int(indices.min()) >= 0 and int(indices.max()) < len(PALETTE_NP)
    assert np.array_equal(indices, coverage_dither_indices(img, threshold))


def test_coverage_dither_indices_torch_matches_numpy():
    """The CUDA-equivalent solver must reproduce the NumPy reference exactly."""
    torch = pytest.importorskip("torch")
    from dither.baselines import (
        _blue_noise_threshold,
        coverage_dither_indices,
        coverage_dither_indices_torch,
    )

    img = np.random.default_rng(23).random((24, 40, 3), dtype=np.float32)
    # A smooth image so the simplex solves land on stable ties, which is where
    # a differing clamp or tie-break would show up as an index mismatch.
    smooth = img
    for _ in range(3):
        smooth = 0.25 * smooth + 0.75 * np.roll(smooth, 1, axis=0)
    smooth = smooth.astype(np.float32)
    threshold = _blue_noise_threshold(*smooth.shape[:2])

    reference = coverage_dither_indices(smooth, threshold)
    linear = torch.from_numpy(srgb_to_linear(smooth))
    variate = torch.from_numpy(np.ascontiguousarray(threshold))
    accelerated = coverage_dither_indices_torch(linear, variate).numpy()
    assert np.array_equal(accelerated, reference)
    assert accelerated.dtype == np.uint8

