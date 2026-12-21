"""Objective image-quality and binary watermark-recovery metrics."""

from __future__ import annotations

import numpy as np


def _matching_arrays(first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    first = np.asarray(first)
    second = np.asarray(second)
    if first.shape != second.shape:
        raise ValueError("Metric inputs must have identical dimensions")
    return first.astype(np.float64), second.astype(np.float64)


def calculate_mse(original: np.ndarray, modified: np.ndarray) -> float:
    """Return mean squared error over identically shaped arrays."""
    original, modified = _matching_arrays(original, modified)
    return float(np.mean((original - modified) ** 2))


def calculate_psnr(original: np.ndarray, modified: np.ndarray) -> float:
    """Return 8-bit peak signal-to-noise ratio in decibels."""
    mse = calculate_mse(original, modified)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10((255.0**2) / mse))


def calculate_ber(target: np.ndarray, recovered: np.ndarray) -> float:
    """Return the fraction of mismatched samples after binary thresholding."""
    target, recovered = _matching_arrays(target, recovered)
    return float(np.mean((target > 127) != (recovered > 127)))


def quality_metrics(original: np.ndarray, modified: np.ndarray) -> dict[str, float]:
    return {
        "mse": calculate_mse(original, modified),
        "psnr": calculate_psnr(original, modified),
        "ber": calculate_ber(original, modified),
    }
