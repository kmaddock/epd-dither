# epd-dither

This vibe-coded slop implements several dithering algorithms with the goal of converting a photo for display on a Spectra 6 e-paper display. 

Several algorithms are implemented:
 - Floyd-Steinberg
 - Ordered (Bayer)
 - Dizzy-dithering
 - Blue noise 
 - Half-toning

Dither optimization using Simulated Annealing is also implemented. 

## Quick start

Install [uv](https://docs.astral.sh/uv/) and use Python 3.10 or newer. From the checkout, run:

```bash
./anneal.sh 'input photo.jpg' --out 'output photo.png' 
```

The first run builds a full-panel blue-noise mask on CPU, even for small inputs, and may take several minutes. Subsequent runs reuse the mask from the per-user cache. Set `EPD_DITHER_CACHE_DIR` to override its location.

## Pipeline

The pipeline has three stages:

 1. Gamut remap
 2. Dither kernel
 3. Simulated annealing

### Gamut remap

All input loaders use embedded ICC profiles, including Adobe RGB (1998) and sRGB, to convert photos to working sRGB before dithering. Adobe RGB identified by EXIF is also supported when no usable ICC profile is present. Photos without a recognised colour space are treated as sRGB. This conversion still runs when panel gamut mapping is disabled.

The Spectra 6 gamut is severly limited compared to common render formats such as sRGB. The first step, is to map the input gamut to the Spectra 6 colour space. This stage brings the photo's colours into the range the panel can display.

A tone curve maps the photo's darkest and brightest tones to the panel's black and white. It spreads out dark tones so shadow details stay visible, keeps midtone contrast close to the original, and gently rolls off bright tones so highlights don't all turn white at once.

### Dither kernel

Each pixel can show only one of the panel's six colours. Dithering places those colours next to each other so they look like a wider range of colours at a normal viewing distance.

Floyd–Steinberg chooses palette colours and passes the remaining error to nearby pixels in linear light. It alternates the scan direction on each row to reduce streaks. Dizzy Dither diffuses error in a less regular order to reduce visible patterns. Bayer uses a repeating grid, blue noise spreads dots without an obvious grid, and halftoning groups them into dots that grow or shrink with the tone, for a graphic novel, newspaper feel.

The annealer starts from a blue-noise coverage dither, which uses the estimated mix of panel colours to choose one colour for each pixel.

### Simulated annealing

This is the highest quality dither implemented.

Simulated annealing tries changing individual pixels to other panel colours. It keeps changes that improve the match and may accept worse changes early on so it doesn't get stuck. It becomes more selective as the run goes on.

To score a change, the annealer uses a model of human vision to estimate how nearby dots blend together, then compares that result with the target photo. It uses an [alpha-stable model](https://doi.org/10.1117/1.2898122) by default, with Gaussian and edge-aware bilateral alternatives.

## Coverage dither

The blue-noise and ordered Bayer implementations use an interesting technique for proper dithering of colour images. The implementation computes the percentage of each ink required to mix to the target colour. The percentages are then used as a probability distribution, which is sampled by a random function (eg blue noise, or the ordered dither kernel).

## Results

The same crop from the Sam photo, shown before and after each method. 

| Version | Result |
| --- | --- |
| Original | ![Original Sam crop](./docs/Sam.jpeg) |
| Gamut remap only (no dithering) | ![Sam crop with colours mapped to the panel](./docs/Sam.nop.png) |
| Floyd–Steinberg | ![Sam crop with Floyd–Steinberg dithering](./docs/Sam.floyd-steinberg.png) |
| Edge-aware Floyd–Steinberg | ![Sam crop with edge-gated Floyd–Steinberg dithering](./docs/Sam.edge-floyd-steinberg.png) |
| Dizzy | ![Sam crop with Dizzy dithering](./docs/Sam.dizzy.png) |
| Edge-aware Dizzy | ![Sam crop with edge-gated Dizzy dithering](./docs/Sam.edge-dizzy.png) |
| Bayer dither | ![Sam crop with Bayer coverage dithering](./docs/Sam.coverage-ordered.png) |
| Dizzy dither | ![Sam crop with Dizzy coverage dithering](./docs/Sam.coverage-dizzy.png) |
| Halftone | ![Sam crop with halftoning](./docs/Sam.halftone.png) |
| Blue noise dither | ![Sam crop with blue-noise coverage dithering](./docs/Sam.coverage-blue-noise.png) |
| Simulated annealing | ![Sam crop after simulated annealing](./docs/Sam.annealed.png) |

## Hardware support

GPU kernel support is implemented for Metal and CUDA. This completes the default simulated annealing pass in about 10 s, tested on M3 Pro and RTX 3090.

The fused CUDA extension requires a CUDA toolkit matching PyTorch (currently CUDA
13.0 / cu130) and a C++ compiler. On Windows, install the CUDA 13.0 toolkit and
Visual Studio 2022 C++ build tools. The loader prefers the installed toolkit matching
PyTorch over a stale `CUDA_PATH`; set `CUDA_HOME` to explicitly select a custom
toolkit. It registers the toolkit's runtime DLL directories for both cached imports
and new builds, and caches binaries separately for each toolkit path. Adding the
toolkit to `PATH` alone is not sufficient for Python's DLL loader. If the extension
cannot load, annealing uses the PyTorch implementation.

## Colour Spaces

Colour is mixed in linear space, which gives better results (to my eyes) and is physically correct. The option to measure colour difference in OKlab is available.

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

# List the available baseline dithering kernels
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

## References
- [Alpha stable modeling of human visual systems for digital halftoning](https://doi.org/10.1117/1.2898122) explains how to model the way the eye blends nearby pixels.
- [Liam Appelbe's Dizzy Dither example](https://gist.github.com/liamappelbe/c2c76ad1ba655aa1caae5da40bcadc7e) shows how to spread brightness error while visiting pixels in a random order.
- [Robert Ulichney's void-and-cluster method](https://doi.org/10.1117/12.152707) describes how to build a blue-noise mask by finding crowded and empty areas in a noise pattern.