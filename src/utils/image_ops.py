"""Image loading, serialization, and visualization helpers."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image


def load_image(uploaded_file) -> np.ndarray:
    """Load an upload as an 8-bit grayscale image."""
    return np.asarray(Image.open(uploaded_file).convert("L"), dtype=np.uint8)


def image_to_png_bytes(image: np.ndarray) -> bytes:
    """Serialize an array to PNG bytes for Streamlit download controls."""
    buffer = BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def difference_map(original: np.ndarray, modified: np.ndarray) -> np.ndarray:
    """Return an unsigned absolute per-pixel difference image."""
    if original.shape != modified.shape:
        raise ValueError("Difference-map inputs must have identical dimensions")
    return np.abs(original.astype(np.int16) - modified.astype(np.int16)).astype(np.uint8)
