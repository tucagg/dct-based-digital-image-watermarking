# IZLAB — DCT Watermark Robustness Lab

IZLAB is an interactive image-watermarking laboratory built around block-based
Discrete Cosine Transform (DCT) embedding. It hides a binary watermark inside a
grayscale image, applies controlled image-processing attacks, extracts the mark,
and reports objective quality and recovery metrics.

**Live demo:** [Open IZLAB in your browser](https://tucagg.github.io/dct-based-digital-image-watermarking/)

The repository provides two interfaces backed by the same algorithmic model:

- a full Streamlit application for local analysis;
- a dependency-free browser edition in `docs/`, suitable for GitHub Pages and
  mobile devices.

All browser-edition processing runs locally on the user's device. Images are not
uploaded to an external service.

## Highlights

- 8×8 orthonormal block DCT and inverse DCT
- one binary watermark sample per complete image block
- configurable embedding strength
- non-blind coefficient-difference extraction
- JPEG, Gaussian noise, salt-and-pepper noise, Gaussian filtering, median
  filtering, and subsampling attacks
- MSE, PSNR, and bit error rate (BER) measurements
- predefined 13-case robustness suite
- PNG and CSV exports
- responsive static interface for phones, tablets, and desktop browsers
- deterministic noise tests for reproducible results

## How it works

### 1. Build the carrier grid

The cover image is converted to 8-bit grayscale and divided into complete 8×8
blocks. A binary watermark is resized with nearest-neighbor sampling so that each
block carries exactly one watermark bit. Pixels outside the complete block grid
are preserved unchanged.

For an image of width `W` and height `H`, the payload capacity is:

```text
floor(W / 8) × floor(H / 8) bits
```

### 2. Embed in the DCT domain

Each block is transformed with an orthonormal two-dimensional DCT. The default
carrier coefficient is `(3, 2)`, which avoids the DC component while remaining
inside the block's mid-frequency region.

Given coefficient `C(3,2)`, strength `α`, and watermark bit `b`:

```text
C'(3,2) = C(3,2) + α    when b = 1
C'(3,2) = C(3,2) - α    when b = 0
```

The inverse DCT reconstructs the watermarked block. Values are rounded and
clipped to the 8-bit range.

### 3. Extract the watermark

Extraction is non-blind: it compares the selected DCT coefficient in the
candidate image with the corresponding coefficient in the original cover.

```text
recovered bit = 1 when Ccandidate(3,2) - Coriginal(3,2) >= 0
recovered bit = 0 otherwise
```

This direct difference makes the embedded signal easy to inspect, but requires
the original image and matching block alignment.

### 4. Measure quality and robustness

IZLAB reports three complementary metrics:

- **MSE** — mean squared pixel error;
- **PSNR** — logarithmic signal quality in decibels;
- **BER** — fraction of recovered watermark bits that differ from the target.

```text
MSE  = mean((original - modified)²)
PSNR = 10 × log10(255² / MSE)
BER  = incorrect watermark bits / total watermark bits
```

Perfect equality produces `MSE = 0`, infinite PSNR, and `BER = 0`.

## Supported attacks

| Category | Operation | Main parameters |
| --- | --- | --- |
| Compression | JPEG encode/decode | Quality |
| Additive noise | Gaussian noise | Standard deviation, seed |
| Impulse noise | Salt-and-pepper noise | Corruption probability, seed |
| Linear filtering | Gaussian low-pass filter | Standard deviation |
| Nonlinear filtering | Median filter | Odd window size |
| Resampling | Subsample and repeat | Sampling factor |

The default suite evaluates JPEG quality levels 90, 70, and 50; Gaussian noise
at σ=5 and σ=10; salt-and-pepper probabilities 0.01 and 0.03; Gaussian filters
at σ=0.8 and σ=1.2; median windows 3×3 and 5×5; and subsampling factors 2 and 4.

## Project structure

```text
.
├── Home.py                     # Main Streamlit workflow
├── pages/
│   └── 1_Extract_Watermark.py  # Standalone extraction interface
├── src/
│   ├── algorithms/dct.py       # DCT embedding and extraction
│   ├── attacks.py              # Robustness attacks and presets
│   ├── components/             # Reusable Streamlit components
│   └── utils/                  # Image, metric, and session helpers
├── docs/
│   ├── index.html              # GitHub Pages interface
│   ├── styles.css              # Responsive design system
│   └── app.js                  # Browser DCT engine and UI logic
├── tests/
│   └── test_watermark.py       # Algorithm and attack regression tests
├── assets/                     # UI styling and sample watermark
├── requirements.txt
└── run.sh
```

## Local installation

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/<username>/<repository>.git
cd <repository>
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
./run.sh
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
streamlit run Home.py
```

## GitHub Pages deployment

The `docs/` directory is a self-contained static application. No build command
or package installation is required.

Preview it locally:

```bash
python3 -m http.server 4173 --directory docs
```

To publish it with GitHub Pages:

1. push the repository's default branch;
2. open **Settings → Pages**;
3. choose **Deploy from a branch**;
4. select the default branch and the `/docs` folder;
5. save the configuration.

The resulting URL follows this pattern:

```text
https://<username>.github.io/<repository>/
```

The browser edition scales uploaded cover images to a maximum dimension of 512
pixels to keep DCT processing responsive on mobile devices.

## Running tests

```bash
python -m unittest discover -s tests -v
```

The test suite covers:

- clean embed/extract round trips;
- preservation of image dimensions;
- non-multiple-of-eight image sizes;
- metric definitions and binary threshold behavior;
- JPEG and Gaussian-noise recovery checks;
- attack output type and shape contracts;
- a negative control using an unwatermarked cover.

## Python API example

```python
import numpy as np
from PIL import Image

from src.algorithms.dct import DCTWatermark
from src.attacks import jpeg_compression
from src.utils.metrics import quality_metrics

cover = np.asarray(Image.open("cover.png").convert("L"), dtype=np.uint8)
mark = np.asarray(Image.open("watermark.png").convert("L"), dtype=np.uint8)

algorithm = DCTWatermark(strength=24, coefficient=(3, 2))
watermarked, prepared = algorithm.embed(cover, mark)
attacked = jpeg_compression(watermarked, quality=70)
recovered, confidence = algorithm.extract(
    cover,
    attacked,
    output_shape=mark.shape,
)

target = algorithm.expand_bits(prepared, mark.shape)
print(quality_metrics(target, recovered))
```

## Design decisions and limitations

- **Non-blind extraction:** the original cover is required.
- **Alignment sensitivity:** candidate dimensions and block alignment must match
  the original image.
- **Binary payload:** watermark pixels are thresholded at 128.
- **Fixed coefficient:** the default implementation modifies one coefficient per
  block; it does not use adaptive texture selection.
- **No error-correcting code:** bit errors are exposed directly in the recovered
  mark and BER result.
- **Grayscale processing:** color uploads are converted to luminance before
  embedding.
- **Demonstration scope:** the implementation exposes robustness trade-offs and
  is not a replacement for a production copyright-protection system.

## Privacy and security

The local Streamlit application processes files on the machine running the app.
The GitHub Pages edition performs all operations in browser memory and does not
send images to a backend. Avoid publishing private sample images as repository
assets, and never commit Streamlit secrets or environment files.

## Contributing

Contributions should preserve deterministic tests and keep the Python and browser
implementations behaviorally aligned. When adding an attack or metric:

1. implement the operation in the relevant core module;
2. document parameter ranges and boundary behavior;
3. add regression tests for dimensions, dtype, and deterministic output;
4. update both interfaces when feature parity is expected;
5. run the complete test suite before opening a pull request.
