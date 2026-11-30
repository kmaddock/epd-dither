# epd-dither

Convert a photo into a PNG using only the six nominal Spectra 6 e-paper colours. The annealer starts from a coverage blue-noise dither and refines it to match the photo as it would look after spatial blending. It optimizes each image independently; no training data or model checkpoint is required.

## Quick start

Install [uv](https://docs.astral.sh/uv/) and use Python 3.10 or newer. From the checkout, run:

```bash
./anneal.sh 'input photo.jpg' --out 'output photo.png' --sweeps 100
```

The script installs the project and its runtime dependencies on first use. It runs headless with importance sampling, blue-noise proposals, Metropolis acceptance, and stochastic weights. Pass `--help` for all options. It also accepts an input directory and skips images whose output PNG already exists.

The annealer selects CUDA, then Apple Metal (MPS), then CPU. Use `--device cpu`, `--device cuda`, or `--device mps` to override detection. To use a particular CUDA-enabled PyTorch build, follow the [PyTorch installation instructions](https://pytorch.org/get-started/locally/) for your platform. The optional native Floyd–Steinberg kernel requires a C++ compiler; fused CUDA kernels also require a compatible CUDA toolkit. Without these, the annealer uses slower fallback paths.

The first run builds a full-panel blue-noise mask on CPU, even for small inputs, and may take several minutes. Subsequent runs reuse the mask from the per-user cache. Set `EPD_DITHER_CACHE_DIR` to override its location.

## Outputs and resume

The PNG contains only palette RGB values. An accompanying `<output>.anneal.pt` saves the optimization state. Resume only from a state you created or trust:

```bash
./anneal.sh --resume 'output photo.png.anneal.pt' --sweeps 200
```

`--sweeps` is the total sweep target, not the number of additional sweeps. Use `--sweeps 0` to run until interrupted. Photos are resized to fit 1600×1200 (or 1200×1600 in portrait), preserving aspect ratio. Panel gamut mapping is enabled by default; use `--skip-gamut-map` to disable it.

## Other modes

```bash
# Interactive four-way preview (source, current dither, starting dither, reconstruction)
uv run --extra preview epd-anneal input.jpg --out output.png --sweeps 100

# Baseline dithering without iterative refinement
uv run epd-dither --help

# Alternative per-image optimizers; neither trains a reusable model
uv run python -m dither.gradient --help
uv run python -m dither.hybrid --help
```

The annealer defaults to an alpha-stable model of human spatial vision. Use `--hvs-model gaussian` or `--hvs-model bilateral` for a different reconstruction model, or `--no-fused-hvs` to force the reference implementation.

## Tests

```bash
uv run pytest
```

CUDA, Metal, and native-extension tests skip when their prerequisites are unavailable. To inspect the blue-noise mask separately, run `uv run python tools/analyze_blue_noise.py --help`.
