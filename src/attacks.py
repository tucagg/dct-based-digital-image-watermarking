"""Deterministic image-processing attacks for watermark robustness tests."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter as scipy_gaussian_filter
from scipy.ndimage import median_filter as scipy_median_filter


ATTACK_LABELS = {
    "jpeg": "JPEG compression",
    "gaussian_noise": "Gaussian noise",
    "salt_pepper": "Salt-and-pepper noise",
    "gaussian_filter": "Gaussian low-pass filter",
    "median_filter": "Median filter",
    "subsampling": "Subsampling",
}


def jpeg_compression(image: np.ndarray, quality: int = 70) -> np.ndarray:
    """Round-trip an image through the JPEG codec at the requested quality."""
    quality = int(np.clip(quality, 1, 100))
    buffer = BytesIO()
    Image.fromarray(image.astype(np.uint8)).save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return np.asarray(Image.open(buffer).convert("L"), dtype=np.uint8)


def gaussian_noise(
    image: np.ndarray, sigma: float = 10.0, seed: int = 42
) -> np.ndarray:
    """Add reproducible zero-mean Gaussian noise and clip to 8-bit range."""
    rng = np.random.default_rng(seed)
    noisy = image.astype(np.float64) + rng.normal(0.0, float(sigma), image.shape)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def salt_pepper_noise(
    image: np.ndarray, amount: float = 0.02, seed: int = 42
) -> np.ndarray:
    """Replace a fraction of pixels with equal-probability black or white values."""
    if not 0 <= amount <= 1:
        raise ValueError("Salt-and-pepper amount must be between 0 and 1")
    rng = np.random.default_rng(seed)
    attacked = image.copy().astype(np.uint8)
    samples = rng.random(image.shape)
    attacked[samples < amount / 2] = 0
    attacked[(samples >= amount / 2) & (samples < amount)] = 255
    return attacked


def gaussian_low_pass(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Smooth an image with a Gaussian low-pass filter."""
    filtered = scipy_gaussian_filter(image.astype(np.float64), sigma=float(sigma))
    return np.clip(np.rint(filtered), 0, 255).astype(np.uint8)


def median_filter(image: np.ndarray, size: int = 3) -> np.ndarray:
    """Apply a square median filter with a positive odd window size."""
    size = int(size)
    if size < 1 or size % 2 == 0:
        raise ValueError("Median-filter size must be a positive odd number")
    return scipy_median_filter(image, size=size, mode="nearest").astype(np.uint8)


def subsample_and_restore(image: np.ndarray, factor: int = 2) -> np.ndarray:
    """Throw away rows/columns, then repeat samples to restore dimensions."""
    factor = int(factor)
    if factor < 2:
        raise ValueError("Subsampling factor must be at least 2")
    reduced = image[::factor, ::factor]
    restored = np.repeat(np.repeat(reduced, factor, axis=0), factor, axis=1)
    return restored[: image.shape[0], : image.shape[1]].astype(np.uint8)


def apply_attack(name: str, image: np.ndarray, **params) -> np.ndarray:
    """Dispatch an attack by its stable programmatic name."""
    functions = {
        "jpeg": jpeg_compression,
        "gaussian_noise": gaussian_noise,
        "salt_pepper": salt_pepper_noise,
        "gaussian_filter": gaussian_low_pass,
        "median_filter": median_filter,
        "subsampling": subsample_and_restore,
    }
    try:
        return functions[name](image, **params)
    except KeyError as exc:
        raise ValueError(f"Unknown attack: {name}") from exc


def default_attack_suite() -> list[tuple[str, dict]]:
    """Return the reproducible parameter matrix used by both UI and tests."""
    return [
        ("jpeg", {"quality": 90}),
        ("jpeg", {"quality": 70}),
        ("jpeg", {"quality": 50}),
        ("gaussian_noise", {"sigma": 5.0, "seed": 42}),
        ("gaussian_noise", {"sigma": 10.0, "seed": 42}),
        ("salt_pepper", {"amount": 0.01, "seed": 42}),
        ("salt_pepper", {"amount": 0.03, "seed": 42}),
        ("gaussian_filter", {"sigma": 0.8}),
        ("gaussian_filter", {"sigma": 1.2}),
        ("median_filter", {"size": 3}),
        ("median_filter", {"size": 5}),
        ("subsampling", {"factor": 2}),
        ("subsampling", {"factor": 4}),
    ]


def attack_description(name: str, params: dict) -> str:
    values = ", ".join(f"{key}={value}" for key, value in params.items() if key != "seed")
    return f"{ATTACK_LABELS[name]} ({values})"
