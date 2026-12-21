from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from src.algorithms.dct import DCTWatermark
from src.attacks import apply_attack, default_attack_suite
from src.utils.metrics import calculate_ber, calculate_mse, calculate_psnr, quality_metrics


class DCTWatermarkTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[0:256, 0:256]
        self.cover = ((x * 0.65 + y * 0.35 + 30 * np.sin(x / 12)) % 256).astype(
            np.uint8
        )
        watermark_path = (
            Path(__file__).resolve().parents[1]
            / "assets"
            / "watermark.png"
        )
        with Image.open(watermark_path) as watermark:
            self.watermark = np.asarray(watermark.convert("L"), dtype=np.uint8)
        self.algorithm = DCTWatermark(strength=24)

    def _watermarked_case(self):
        watermarked, prepared = self.algorithm.embed(self.cover, self.watermark)
        target = self.algorithm.expand_bits(prepared, self.watermark.shape)
        return watermarked, target

    def test_clean_round_trip(self):
        watermarked, prepared = self.algorithm.embed(self.cover, self.watermark)
        recovered, confidence = self.algorithm.extract(
            self.cover, watermarked, output_shape=self.watermark.shape
        )
        expected = self.algorithm.expand_bits(prepared, self.watermark.shape)
        self.assertTrue(np.array_equal(recovered, expected))
        self.assertGreater(float(confidence.min()), 10.0)

    def test_embedding_preserves_dimensions_and_reasonable_quality(self):
        watermarked, _ = self.algorithm.embed(self.cover, self.watermark)
        self.assertEqual(watermarked.shape, self.cover.shape)
        self.assertGreater(calculate_psnr(self.cover, watermarked), 35.0)

    def test_non_multiple_dimensions_are_preserved(self):
        cover = self.cover[:253, :251]
        watermarked, _ = self.algorithm.embed(cover, self.watermark)
        recovered, _ = self.algorithm.extract(
            cover, watermarked, output_shape=self.watermark.shape
        )
        self.assertEqual(watermarked.shape, cover.shape)
        self.assertEqual(recovered.shape, self.watermark.shape)

    def test_metric_definitions(self):
        self.assertEqual(calculate_mse(self.cover, self.cover), 0.0)
        self.assertTrue(np.isinf(calculate_psnr(self.cover, self.cover)))

    def test_jpeg_quality_70_preserves_watermark_bits(self):
        watermarked, target = self._watermarked_case()
        attacked = apply_attack("jpeg", watermarked, quality=70)
        recovered, _ = self.algorithm.extract(
            self.cover, attacked, output_shape=self.watermark.shape
        )
        self.assertEqual(calculate_ber(target, recovered), 0.0)

    def test_gaussian_noise_sigma_5_preserves_watermark_bits(self):
        watermarked, target = self._watermarked_case()
        attacked = apply_attack("gaussian_noise", watermarked, sigma=5.0, seed=42)
        recovered, _ = self.algorithm.extract(
            self.cover, attacked, output_shape=self.watermark.shape
        )
        self.assertEqual(calculate_ber(target, recovered), 0.0)

    def test_unwatermarked_cover_does_not_match_logo(self):
        _, target = self._watermarked_case()
        recovered, _ = self.algorithm.extract(
            self.cover, self.cover, output_shape=self.watermark.shape
        )
        self.assertFalse(np.array_equal(target, recovered))

    def test_ber_uses_binary_threshold_and_quality_metrics_includes_it(self):
        target = np.array([[0, 127], [128, 255]], dtype=np.uint8)
        recovered = np.array([[127, 128], [127, 255]], dtype=np.uint8)
        self.assertEqual(calculate_ber(target, recovered), 0.5)
        self.assertEqual(quality_metrics(target, recovered)["ber"], 0.5)

    def test_all_default_attacks_preserve_dimensions(self):
        watermarked, _ = self.algorithm.embed(self.cover, self.watermark)
        for name, params in default_attack_suite():
            with self.subTest(name=name, params=params):
                attacked = apply_attack(name, watermarked, **params)
                self.assertEqual(attacked.shape, watermarked.shape)
                self.assertEqual(attacked.dtype, np.uint8)
                recovered, _ = self.algorithm.extract(
                    self.cover, attacked, output_shape=self.watermark.shape
                )
                self.assertEqual(recovered.shape, self.watermark.shape)


if __name__ == "__main__":
    unittest.main()
