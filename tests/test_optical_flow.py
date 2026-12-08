"""Numerical behavior checks, runnable with python -m unittest discover -s tests."""

import io
import unittest

import numpy as np

from optical_flow import full_result, optical_flow, read_pnm


def texture(x, y):
    """Analytic 2D texture permits exact signed subpixel image translation."""
    return (0.5 + 0.16 * np.sin(0.34 * x + 0.23 * y)
            + 0.15 * np.cos(0.19 * x - 0.37 * y)
            + 0.12 * np.sin(0.29 * x - 0.17 * y))


class LucasKanadeTests(unittest.TestCase):
    def setUp(self):
        self.y, self.x = np.mgrid[:96, :104]
        self.first = texture(self.x, self.y)

    def test_zero_motion_is_zero_in_textured_regions(self):
        result = full_result(self.first, self.first, (15, 15))
        self.assertGreater(result["valid"].sum(), 5000)
        np.testing.assert_allclose(result["u"][result["valid"]], 0, atol=1e-12)
        np.testing.assert_allclose(result["v"][result["valid"]], 0, atol=1e-12)

    def test_signed_subpixel_translation_and_coordinate_order(self):
        for dx, dy in ((0.45, -0.3), (-0.4, 0.55)):
            with self.subTest(dx=dx, dy=dy):
                second = texture(self.x - dx, self.y - dy)
                result = full_result(self.first, second, (15, 15))
                self.assertGreater(result["valid"].sum(), 5000)
                self.assertAlmostEqual(float(np.nanmedian(result["u"])), dx, delta=0.025)
                self.assertAlmostEqual(float(np.nanmedian(result["v"])), dy, delta=0.025)
                endpoint_error = np.hypot(result["u"] - dx, result["v"] - dy)
                self.assertLess(float(np.nanmedian(endpoint_error)), 0.03)

    def test_flat_and_aperture_regions_are_rejected_even_at_zero_threshold(self):
        for image in (np.full((64, 64), 0.5), np.tile(np.linspace(0, 1, 64), (64, 1))):
            result = full_result(image, image, (9, 9), threshold=0)
            self.assertFalse(result["valid"].any())
            self.assertTrue(np.isnan(result["u"]).all())
            self.assertTrue(np.isnan(result["v"]).all())

    def test_threshold_uses_summed_structure_tensor(self):
        reference = full_result(self.first, self.first, (9, 9), threshold=0)
        larger = full_result(self.first, self.first, (15, 15), threshold=0)
        # The sum over a larger nested window cannot decrease either eigenvalue.
        interior = np.isfinite(larger["min_eigenvalue"])
        self.assertTrue(np.all(larger["min_eigenvalue"][interior]
                               >= reference["min_eigenvalue"][interior] - 1e-12))
        cutoff = float(np.nanmedian(reference["min_eigenvalue"]))
        filtered = full_result(self.first, self.first, (9, 9), threshold=cutoff)
        expected = (reference["min_eigenvalue"] >= cutoff) & reference["valid"]
        np.testing.assert_array_equal(filtered["valid"], expected)
        rejected = full_result(self.first, self.first, (9, 9), threshold=1e6)
        self.assertFalse(rejected["valid"].any())
        self.assertIsNone(rejected["diagnostics"]["median_u"])

    def test_rectangular_window_order_and_full_derivative_support(self):
        result = full_result(self.first, self.first, (9, 15), threshold=0)
        interior = np.isfinite(result["min_eigenvalue"])
        expected = np.zeros(self.first.shape, dtype=bool)
        expected[8:-8, 5:-5] = True
        np.testing.assert_array_equal(interior, expected)
        self.assertTrue(np.isnan(result["u"][~expected]).all())
        u, v = optical_flow(self.first, self.first, [9, 15], threshold=0)
        np.testing.assert_allclose(u, result["u"], equal_nan=True)
        np.testing.assert_allclose(v, result["v"], equal_nan=True)

    def test_input_validation(self):
        for window in ((4, 5), (3, 1001), (3.5, 9), (True, 9), (1, 3), 9):
            with self.subTest(window=window), self.assertRaises(ValueError):
                optical_flow(self.first, self.first, window)
        for threshold in (-1, float("nan"), float("inf")):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                optical_flow(self.first, self.first, (9, 9), threshold=threshold)
        with self.assertRaises(ValueError):
            optical_flow(self.first * 255, self.first, (9, 9))
        with self.assertRaises(ValueError):
            optical_flow(self.first, self.first[:-1], (9, 9))
        with self.assertRaises(ValueError):
            optical_flow(self.first, self.first, (9, 9), sigma=-1)


class PnmTests(unittest.TestCase):
    def test_16_bit_pgm_uses_declared_maxval_and_big_endian(self):
        pixels = np.array([[0, 256], [32768, 16384]], dtype=">u2")
        image = read_pnm(b"P5\n# 16-bit corridor-like test\n2 2\n65535\n" + pixels.tobytes())
        np.testing.assert_allclose(image, pixels.astype(float) / 65535)
        self.assertLess(float(image.max()), 0.501)  # not renormalized to 1

    def test_pgm_preserves_whitespace_and_hash_as_first_pixel_bytes(self):
        for first in (9, 10, 13, 32, 35):
            with self.subTest(first=first):
                pixels = bytes([first, 0, 128, 255])
                image = read_pnm(io.BytesIO(b"P5\r\n2 2\r\n255\r\n" + pixels))
                np.testing.assert_allclose(image.ravel(), np.array([first, 0, 128, 255]) / 255)

    def test_ppm_color_and_grayscale(self):
        data = b"P6\n# RGB\n3 1\n255\n" + bytes([255, 0, 0, 0, 255, 0, 0, 0, 255])
        np.testing.assert_allclose(read_pnm(data), [[0.299, 0.587, 0.114]])
        np.testing.assert_allclose(read_pnm(data, grayscale=False), np.eye(3)[None, :, :])

    def test_invalid_rasters(self):
        for data in (b"P2\n1 1\n255\n0", b"P5\n2 2\n255\n\x00", b"P5\n1 1\n10\n\xff"):
            with self.subTest(data=data), self.assertRaises(ValueError):
                read_pnm(data)


if __name__ == "__main__":
    unittest.main()
