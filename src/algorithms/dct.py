"""Reusable block-DCT watermark embedding and non-blind extraction."""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn


class DCTWatermark:
    """Embed one binary watermark sample in each 8x8 cover-image block.

    Extraction is non-blind and requires the original cover image. This makes the
    coefficient change directly measurable before and after an attack.
    """

    BLOCK_SIZE = 8

    def __init__(self, strength: float = 24.0, coefficient: tuple[int, int] = (3, 2)):
        if strength <= 0:
            raise ValueError("Embedding strength must be positive")
        u, v = coefficient
        if not (0 <= u < self.BLOCK_SIZE and 0 <= v < self.BLOCK_SIZE):
            raise ValueError("DCT coefficient must be inside an 8x8 block")
        if (u, v) == (0, 0):
            raise ValueError("The DC coefficient is not used for watermarking")
        self.strength = float(strength)
        self.coefficient = coefficient

    @staticmethod
    def _as_grayscale_uint8(image: np.ndarray) -> np.ndarray:
        array = np.asarray(image)
        if array.ndim != 2:
            raise ValueError("DCT watermarking expects a grayscale image")
        return np.clip(array, 0, 255).astype(np.uint8)

    @classmethod
    def capacity_shape(cls, image: np.ndarray) -> tuple[int, int]:
        image = cls._as_grayscale_uint8(image)
        return image.shape[0] // cls.BLOCK_SIZE, image.shape[1] // cls.BLOCK_SIZE

    @classmethod
    def prepare_watermark(cls, watermark: np.ndarray, cover: np.ndarray) -> np.ndarray:
        """Resize the watermark to one binary sample per complete DCT block."""
        watermark = cls._as_grayscale_uint8(watermark)
        rows, cols = cls.capacity_shape(cover)
        if rows == 0 or cols == 0:
            raise ValueError("Cover image must be at least 8x8 pixels")
        # Nearest-neighbor interpolation preserves the binary character of a
        # logo; smoother interpolation would create ambiguous gray samples.
        resized = Image.fromarray(watermark).resize(
            (cols, rows), Image.Resampling.NEAREST
        )
        return (np.asarray(resized, dtype=np.uint8) >= 128).astype(np.uint8)

    @staticmethod
    def _dct(block: np.ndarray) -> np.ndarray:
        return dctn(block.astype(np.float64), type=2, norm="ortho")

    @staticmethod
    def _idct(coefficients: np.ndarray) -> np.ndarray:
        return idctn(coefficients, type=2, norm="ortho")

    @staticmethod
    def expand_bits(bits: np.ndarray, output_shape: tuple[int, int]) -> np.ndarray:
        out_height, out_width = output_shape
        return np.asarray(
            Image.fromarray(np.asarray(bits, dtype=np.uint8) * 255).resize(
                (out_width, out_height), Image.Resampling.NEAREST
            ),
            dtype=np.uint8,
        )

    def embed(self, cover: np.ndarray, watermark: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cover = self._as_grayscale_uint8(cover)
        bits = self.prepare_watermark(watermark, cover)
        result = cover.astype(np.float64).copy()
        u, v = self.coefficient

        for block_row in range(bits.shape[0]):
            for block_col in range(bits.shape[1]):
                y = block_row * self.BLOCK_SIZE
                x = block_col * self.BLOCK_SIZE
                block = cover[y : y + self.BLOCK_SIZE, x : x + self.BLOCK_SIZE]
                coefficients = self._dct(block)
                # A bit is represented by the direction of the coefficient
                # change, not by an absolute coefficient value. This supports
                # direct comparison with the original image during extraction.
                direction = 1.0 if bits[block_row, block_col] else -1.0
                coefficients[u, v] += direction * self.strength
                result[y : y + self.BLOCK_SIZE, x : x + self.BLOCK_SIZE] = self._idct(
                    coefficients
                )

        # Pixels outside complete 8x8 blocks remain unchanged.
        return np.clip(np.rint(result), 0, 255).astype(np.uint8), bits

    def extract(
        self,
        original: np.ndarray,
        candidate: np.ndarray,
        output_shape: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        original = self._as_grayscale_uint8(original)
        candidate = self._as_grayscale_uint8(candidate)
        if original.shape != candidate.shape:
            raise ValueError("Original and candidate images must have identical dimensions")

        rows, cols = self.capacity_shape(original)
        if rows == 0 or cols == 0:
            raise ValueError("Images must be at least 8x8 pixels")

        u, v = self.coefficient
        bits = np.zeros((rows, cols), dtype=np.uint8)
        confidence = np.zeros((rows, cols), dtype=np.float64)

        for block_row in range(rows):
            for block_col in range(cols):
                y = block_row * self.BLOCK_SIZE
                x = block_col * self.BLOCK_SIZE
                original_coefficients = self._dct(
                    original[y : y + self.BLOCK_SIZE, x : x + self.BLOCK_SIZE]
                )
                candidate_coefficients = self._dct(
                    candidate[y : y + self.BLOCK_SIZE, x : x + self.BLOCK_SIZE]
                )
                # Non-blind extraction reads the sign of the known coefficient
                # change. Magnitude is retained as a confidence map for callers.
                difference = candidate_coefficients[u, v] - original_coefficients[u, v]
                bits[block_row, block_col] = 1 if difference >= 0 else 0
                confidence[block_row, block_col] = abs(difference)

        recovered = bits * 255
        if output_shape is not None:
            recovered = self.expand_bits(bits, output_shape)
        return recovered, confidence


DCT = DCTWatermark
