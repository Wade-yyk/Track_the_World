"""Independent energy, dense-reference and motion tests for Part B."""

import unittest

import numpy as np

from horn_schunck import (
    _CosineTransform,
    _apply_operator,
    _laplacian,
    energy_terms,
    full_result,
    horn_schunck,
)


def texture(x, y):
    return (0.5 + 0.16 * np.sin(0.34 * x + 0.23 * y)
            + 0.15 * np.cos(0.19 * x - 0.37 * y)
            + 0.12 * np.sin(0.29 * x - 0.17 * y))


def explicit_laplacian(height, width):
    """Build D.T@D independently by enumerating each undirected grid edge."""
    matrix = np.zeros((height * width, height * width))
    for y in range(height):
        for x in range(width):
            p = y * width + x
            for q in ([p + 1] if x + 1 < width else []) + ([p + width] if y + 1 < height else []):
                matrix[p, p] += 1
                matrix[q, q] += 1
                matrix[p, q] -= 1
                matrix[q, p] -= 1
    return matrix


def literal_energy(flow, Ix, Iy, It, lam):
    """Plain loops independently encode exactly the assignment's energy."""
    u, v = flow
    value = float(np.sum((Ix * u + Iy * v + It) ** 2))
    for y in range(u.shape[0]):
        for x in range(u.shape[1]):
            if x + 1 < u.shape[1]:
                value += lam * ((u[y, x + 1] - u[y, x]) ** 2 + (v[y, x + 1] - v[y, x]) ** 2)
            if y + 1 < u.shape[0]:
                value += lam * ((u[y + 1, x] - u[y, x]) ** 2 + (v[y + 1, x] - v[y, x]) ** 2)
    return float(value)


class HornSchunckMathTests(unittest.TestCase):
    def test_natural_boundary_graph_and_no_wraparound(self):
        field = np.arange(6, dtype=float).reshape(2, 3)
        np.testing.assert_allclose(_laplacian(field), [[-4, -3, -2], [2, 3, 4]])
        self.assertAlmostEqual(float(_laplacian(field).sum()), 0)
        np.testing.assert_allclose(_laplacian(np.ones((5, 6))), 0)
        matrix = explicit_laplacian(2, 3)
        np.testing.assert_allclose(_laplacian(field).ravel(), matrix @ field.ravel())

    def test_cosine_preconditioner_basis_matches_exact_neumann_laplacian(self):
        rng = np.random.default_rng(21)
        for shape in ((2, 3), (3, 5), (8, 10)):
            with self.subTest(shape=shape):
                field = rng.normal(size=shape)
                transform = _CosineTransform(shape)
                coefficients = transform.forward(field)
                np.testing.assert_allclose(transform.inverse(coefficients), field, atol=1e-14)
                self.assertAlmostEqual(float(np.sum(coefficients ** 2)), float(np.sum(field ** 2)), places=11)
                eigenvalues = ((2 - 2 * np.cos(np.pi * np.arange(shape[0]) / shape[0]))[:, None]
                               + (2 - 2 * np.cos(np.pi * np.arange(shape[1]) / shape[1]))[None, :])
                np.testing.assert_allclose(transform.forward(_laplacian(field)),
                                           coefficients * eigenvalues, atol=2e-14)

    def test_literal_energy_and_directional_gradient_use_lambda_once(self):
        rng = np.random.default_rng(30)
        shape = (4, 5)
        Ix, Iy, It = (rng.normal(size=shape) for _ in range(3))
        flow = rng.normal(size=(2, *shape))
        direction = rng.normal(size=flow.shape)
        lam = 150.0
        terms = energy_terms(*flow, Ix, Iy, It, lam)
        self.assertAlmostEqual(terms["total_energy"], literal_energy(flow, Ix, Iy, It, lam), places=10)
        self.assertAlmostEqual(terms["smoothness_energy"], lam * terms["roughness"], places=10)
        h = 1e-5
        numerical = (literal_energy(flow + h * direction, Ix, Iy, It, lam)
                     - literal_energy(flow - h * direction, Ix, Iy, It, lam)) / (2 * h)
        rhs = np.stack((-Ix * It, -Iy * It))
        exact = 2 * float(np.sum((_apply_operator(flow, Ix, Iy, lam) - rhs) * direction))
        self.assertAlmostEqual(numerical / exact, 1, places=8)

    def test_solver_matches_independent_dense_linear_system(self):
        rng = np.random.default_rng(42)
        first, second = rng.random((4, 5)), rng.random((4, 5))
        Iy, Ix = np.gradient(0.5 * (first + second))
        It = second - first
        size = first.size
        graph = explicit_laplacian(*first.shape)
        cross = np.diag((Ix * Iy).ravel())
        rhs = np.concatenate(((-Ix * It).ravel(), (-Iy * It).ravel()))
        for lam in (0.03, 150):
            with self.subTest(lam=lam):
                matrix = np.block([[np.diag((Ix * Ix).ravel()) + lam * graph, cross],
                                   [cross, np.diag((Iy * Iy).ravel()) + lam * graph]])
                exact = np.linalg.solve(matrix, rhs)
                result = full_result(first, second, lam, sigma=0, tolerance=1e-10)
                estimate = np.concatenate((result["u"].ravel(), result["v"].ravel()))
                np.testing.assert_allclose(estimate[:size], exact[:size], rtol=1e-7, atol=2e-9)
                np.testing.assert_allclose(estimate[size:], exact[size:], rtol=1e-7, atol=2e-9)
                actual_residual = np.linalg.norm(rhs - matrix @ estimate) / np.linalg.norm(rhs)
                self.assertTrue(result["diagnostics"]["converged"])
                self.assertLess(actual_residual, 2e-10)
                self.assertAlmostEqual(result["diagnostics"]["relative_residual"], actual_residual, delta=1e-12)


class HornSchunckBehaviorTests(unittest.TestCase):
    def setUp(self):
        self.y, self.x = np.mgrid[:64, :72]
        self.first = texture(self.x, self.y)

    def test_zero_motion_and_flat_unidentifiable_case(self):
        for first in (self.first, np.full_like(self.first, 0.5)):
            result = full_result(first, first)
            self.assertTrue(result["diagnostics"]["converged"])
            self.assertEqual(result["diagnostics"]["iterations"], 0)
            np.testing.assert_allclose(result["u"], 0)
            np.testing.assert_allclose(result["v"], 0)
            self.assertTrue(result["valid"].all())
        self.assertEqual(result["diagnostics"]["global_gradient_rank"], 0)

    def test_signed_subpixel_translation(self):
        for dx, dy in ((0.45, -0.3), (-0.4, 0.55)):
            with self.subTest(dx=dx, dy=dy):
                second = texture(self.x - dx, self.y - dy)
                result = full_result(self.first, second, smoothness=150)
                self.assertTrue(result["diagnostics"]["converged"])
                self.assertAlmostEqual(float(np.median(result["u"])), dx, delta=0.03)
                self.assertAlmostEqual(float(np.median(result["v"])), dy, delta=0.03)
                self.assertLess(result["diagnostics"]["final_energy"], result["diagnostics"]["initial_energy"])

    def test_rank_one_aperture_case_does_not_invent_unconstrained_motion(self):
        first = np.tile(0.5 + 0.3 * np.sin(0.2 * np.arange(64)), (48, 1))
        second = np.tile(0.5 + 0.3 * np.sin(0.2 * (np.arange(64) - 0.4)), (48, 1))
        result = full_result(first, second, smoothness=150)
        self.assertEqual(result["diagnostics"]["global_gradient_rank"], 1)
        self.assertTrue(result["diagnostics"]["converged"])
        self.assertAlmostEqual(float(np.median(result["u"])), 0.4, delta=0.025)
        np.testing.assert_allclose(result["v"], 0, atol=1e-12)

    def test_dense_finite_flow_propagates_through_a_textureless_patch(self):
        first = self.first.copy()
        second = texture(self.x - 0.4, self.y + 0.2)
        first[24:40, 28:44] = second[24:40, 28:44] = 0.5
        result = full_result(first, second, smoothness=0.05)
        self.assertTrue(np.isfinite(result["u"]).all())
        self.assertTrue(np.isfinite(result["v"]).all())
        self.assertTrue(result["valid"].all())
        self.assertGreater(float(np.median(result["u"][28:36, 32:40])), 0.1)
        self.assertTrue(result["diagnostics"]["converged"])

    def test_larger_lambda_reduces_roughness_while_retaining_literal_energy(self):
        # Opposite horizontal shifts create a motion boundary, so the
        # regularization tradeoff is observable rather than a constant flow.
        dx = np.where(self.x < 36, 0.6, -0.6)
        second = texture(self.x - dx, self.y + 0.1)
        low = full_result(self.first, second, smoothness=0.01)
        high = full_result(self.first, second, smoothness=150)
        self.assertTrue(low["diagnostics"]["converged"])
        self.assertTrue(high["diagnostics"]["converged"])
        self.assertLess(high["diagnostics"]["roughness"], low["diagnostics"]["roughness"])
        self.assertGreater(high["diagnostics"]["data_energy"], low["diagnostics"]["data_energy"])
        for result in (low, high):
            d = result["diagnostics"]
            self.assertAlmostEqual(d["final_energy"], d["data_energy"] + d["smoothness_energy"])
            energies = [entry["energy"] for entry in d["history"]]
            self.assertTrue(all(b <= a + 1e-10 for a, b in zip(energies, energies[1:])))

    def test_iteration_limit_is_reported_without_claiming_convergence(self):
        second = texture(self.x - np.where(self.x < 36, 0.6, -0.6), self.y)
        result = full_result(self.first, second, 0.01, max_iterations=1, tolerance=1e-12)
        d = result["diagnostics"]
        self.assertFalse(d["converged"])
        self.assertEqual(d["iterations"], 1)
        self.assertEqual(d["termination"], "iteration_limit")
        self.assertGreater(d["relative_residual"], d["tolerance"])
        self.assertLess(d["final_energy"], d["initial_energy"])
        self.assertTrue(np.isfinite(result["u"]).all())

    def test_public_wrapper_and_validation(self):
        u, v = horn_schunck(self.first, self.first)
        np.testing.assert_allclose(u, 0)
        np.testing.assert_allclose(v, 0)
        for invalid in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(smoothness=invalid), self.assertRaises(ValueError):
                full_result(self.first, self.first, invalid)
        for iterations in (0, -1, 1.5, True):
            with self.subTest(max_iterations=iterations), self.assertRaises(ValueError):
                full_result(self.first, self.first, max_iterations=iterations)
        for tolerance in (0, -1, 1, float("nan")):
            with self.subTest(tolerance=tolerance), self.assertRaises(ValueError):
                full_result(self.first, self.first, tolerance=tolerance)
        with self.assertRaises(ValueError):
            full_result(self.first, self.first[:-1])
        with self.assertRaises(ValueError):
            full_result(self.first * 255, self.first)
        with self.assertRaises(ValueError):
            full_result(np.ones((1, 5)), np.ones((1, 5)))


if __name__ == "__main__":
    unittest.main()
