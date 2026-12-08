"""Single-scale Horn-Schunck flow for SYDE 671 Assignment 5, Part B.

This implements the quadratic energy printed in the assignment literally::

    E = sum((Ix*u + Iy*v + It)**2)
        + lambda * sum_edges((delta_u)**2 + (delta_v)**2)

``lambda`` is ``smoothness`` here. It is NOT squared, and the image intensities
remain in [0, 1]. Each undirected horizontal/vertical edge is counted once.
The graph Laplacian gives natural/no-flux image boundaries (no padded flow).

The sparse normal equations are solved by matrix-free preconditioned conjugate
gradients. A cosine-transform preconditioner uses the mean 2-by-2 gradient
tensor and the EXACT same Neumann Laplacian. NumPy FFTs implement the cosine
transforms; SciPy and black-box flow solvers are not required. This is a linear
solver preconditioner, not an image pyramid, warping or motion refinement.
"""

from __future__ import annotations

import math

import numpy as np

from optical_flow import _gaussian_blur


def _laplacian(field: np.ndarray) -> np.ndarray:
    """Apply D.T @ D for forward x/y differences with natural boundaries."""
    result = np.zeros_like(field)
    horizontal = field[:, :-1] - field[:, 1:]
    result[:, :-1] += horizontal
    result[:, 1:] -= horizontal
    vertical = field[:-1, :] - field[1:, :]
    result[:-1, :] += vertical
    result[1:, :] -= vertical
    return result


def _apply_operator(flow: np.ndarray, Ix: np.ndarray, Iy: np.ndarray,
                    smoothness: float) -> np.ndarray:
    """Apply half the energy Hessian, in component-first (2,H,W) ordering."""
    projection = Ix * flow[0] + Iy * flow[1]
    return np.stack((Ix * projection + smoothness * _laplacian(flow[0]),
                     Iy * projection + smoothness * _laplacian(flow[1])))


def energy_terms(u: np.ndarray, v: np.ndarray, Ix: np.ndarray, Iy: np.ndarray,
                 It: np.ndarray, smoothness: float) -> dict[str, float]:
    """Return the literal objective, including weighted and raw smoothness."""
    residual = Ix * u + Iy * v + It
    data = float(np.sum(residual * residual))
    roughness = float(np.sum(np.diff(u, axis=0) ** 2)
                      + np.sum(np.diff(u, axis=1) ** 2)
                      + np.sum(np.diff(v, axis=0) ** 2)
                      + np.sum(np.diff(v, axis=1) ** 2))
    regularization = float(smoothness * roughness)
    return {"data_energy": data, "smoothness_energy": regularization,
            "roughness": roughness, "total_energy": data + regularization}


class _CosineTransform:
    """Orthonormal 2D DCT-II and its inverse, implemented with NumPy FFTs."""

    def __init__(self, shape: tuple[int, int]):
        self.shape = shape
        self.phases = []
        self.scales = []
        for axis, size in enumerate(shape):
            broadcast = [1, 1]
            broadcast[axis] = size
            phases = np.exp(-0.5j * np.pi * np.arange(size) / size)
            scales = np.full(size, 1 / math.sqrt(2 * size))
            scales[0] = 1 / (2 * math.sqrt(size))
            self.phases.append(phases.reshape(broadcast))
            self.scales.append(scales.reshape(broadcast))

    def forward(self, field: np.ndarray) -> np.ndarray:
        result = field
        for axis, size in enumerate(self.shape):
            even = np.concatenate((result, np.flip(result, axis=axis)), axis=axis)
            spectrum = np.fft.rfft(even, axis=axis)
            slices = [slice(None), slice(None)]
            slices[axis] = slice(0, size)
            result = (spectrum[tuple(slices)] * self.phases[axis]).real * self.scales[axis]
        return result

    def inverse(self, coefficients: np.ndarray) -> np.ndarray:
        result = coefficients
        for axis in (1, 0):
            size = self.shape[axis]
            spectrum_shape = list(result.shape)
            spectrum_shape[axis] = size + 1
            spectrum = np.zeros(spectrum_shape, dtype=np.complex128)
            slices = [slice(None), slice(None)]
            slices[axis] = slice(0, size)
            spectrum[tuple(slices)] = (result / self.scales[axis]) * self.phases[axis].conjugate()
            even = np.fft.irfft(spectrum, n=2 * size, axis=axis)
            result = even[tuple(slices)]
        return result


def _preconditioner(Ix: np.ndarray, Iy: np.ndarray, smoothness: float):
    """Invert mean tensor + lambda*L using the natural Laplacian eigenbasis."""
    tensor = np.array([[np.mean(Ix * Ix), np.mean(Ix * Iy)],
                       [np.mean(Ix * Iy), np.mean(Iy * Iy)]])
    eigenvalues, rotation = np.linalg.eigh(tensor)
    eigenvalues = np.maximum(eigenvalues, 0)
    height, width = Ix.shape
    laplacian_eigenvalues = ((2 - 2 * np.cos(np.pi * np.arange(height) / height))[:, None]
                             + (2 - 2 * np.cos(np.pi * np.arange(width) / width))[None, :])
    denominators = smoothness * laplacian_eigenvalues[None, :, :] + eigenvalues[:, None, None]
    # A globally rank-deficient image has a true constant-flow nullspace. Use
    # its pseudoinverse instead of adding an undocumented ridge to the energy.
    cutoff = 64 * np.finfo(float).eps * max(float(eigenvalues[-1]), np.finfo(float).tiny)
    inverses = np.divide(1.0, denominators, out=np.zeros_like(denominators),
                         where=denominators > cutoff)
    cosine = _CosineTransform(Ix.shape)

    def apply(residual: np.ndarray) -> np.ndarray:
        first = rotation[0, 0] * residual[0] + rotation[1, 0] * residual[1]
        second = rotation[0, 1] * residual[0] + rotation[1, 1] * residual[1]
        solved_first = cosine.inverse(cosine.forward(first) * inverses[0])
        solved_second = cosine.inverse(cosine.forward(second) * inverses[1])
        return np.stack((rotation[0, 0] * solved_first + rotation[0, 1] * solved_second,
                         rotation[1, 0] * solved_first + rotation[1, 1] * solved_second))

    gradient_rank = int(np.count_nonzero(eigenvalues > cutoff))
    return apply, gradient_rank


def full_result(I1: np.ndarray, I2: np.ndarray, smoothness: float = 150.0, *,
                sigma: float = 1.0, max_iterations: int = 2000,
                tolerance: float = 1e-6) -> dict:
    """Return dense Horn-Schunck flow and honest linear-solver diagnostics.

    Images must be normalized grayscale arrays of equal shape, at least 2x2.
    Derivatives match Part A: Gaussian sigma=1 by default, central differences
    inside the mean of the smoothed frames and one-sided differences on its
    outermost rows/columns (NumPy gradient); It=second-first. Positive u is
    right; positive v is down. No LK texture threshold or integration window
    is used. Unlike Part A, the outermost pixels participate in the HS solve.

    The stopping criterion is ||b-Ax|| / ||b|| <= tolerance. The final residual
    is recomputed using the actual operator, not just the CG recurrence. All
    pixels receive finite estimates; dense coverage does NOT imply motion
    accuracy or identifiability in flat regions.
    """
    first, second = np.asarray(I1, dtype=np.float64), np.asarray(I2, dtype=np.float64)
    if first.ndim != 2 or first.shape != second.shape or min(first.shape, default=0) < 2:
        raise ValueError("I1 and I2 must be equal-shaped 2D grayscale images of at least 2x2.")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Images must contain only finite values.")
    if np.any(first < 0) or np.any(first > 1) or np.any(second < 0) or np.any(second > 1):
        raise ValueError("Normalize image intensities to [0, 1] first.")
    if isinstance(smoothness, (bool, np.bool_)) or not math.isfinite(smoothness) or smoothness <= 0:
        raise ValueError("smoothness (lambda) must be finite and strictly positive.")
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative.")
    if (isinstance(max_iterations, (bool, np.bool_))
            or not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1):
        raise ValueError("max_iterations must be a positive integer.")
    if not math.isfinite(tolerance) or tolerance <= 0 or tolerance >= 1:
        raise ValueError("tolerance must be finite and between 0 and 1.")

    smoothed_first = _gaussian_blur(first, sigma)
    smoothed_second = _gaussian_blur(second, sigma)
    Iy, Ix = np.gradient(0.5 * (smoothed_first + smoothed_second))
    It = smoothed_second - smoothed_first
    rhs = np.stack((-Ix * It, -Iy * It))
    rhs_norm = float(np.sqrt(np.sum(rhs * rhs)))
    flow = np.zeros_like(rhs)
    initial_energy = float(np.sum(It * It))
    precondition, gradient_rank = _preconditioner(Ix, Iy, float(smoothness))
    iterations = 0
    relative_residual = 0.0 if rhs_norm == 0 else 1.0
    history = [{"iteration": 0, "relative_residual": relative_residual,
                "energy": initial_energy}]
    termination = "zero_rhs" if rhs_norm == 0 else "iteration_limit"

    if rhs_norm:
        residual = rhs.copy()
        z = precondition(residual)
        direction = z.copy()
        rho = float(np.sum(residual * z))
        for iterations in range(1, int(max_iterations) + 1):
            applied = _apply_operator(direction, Ix, Iy, float(smoothness))
            curvature = float(np.sum(direction * applied))
            if curvature <= 0 or not math.isfinite(curvature) or rho <= 0:
                termination = "numerical_breakdown"
                iterations -= 1
                break
            step = rho / curvature
            flow += step * direction
            residual -= step * applied
            relative_residual = float(np.sqrt(np.sum(residual * residual)) / rhs_norm)
            # Recheck the true residual before claiming convergence, and at
            # intervals to avoid accumulated recurrence round-off at large λ.
            restarted = relative_residual <= tolerance or iterations % 50 == 0
            if restarted:
                residual = rhs - _apply_operator(flow, Ix, Iy, float(smoothness))
                relative_residual = float(np.sqrt(np.sum(residual * residual)) / rhs_norm)
            if iterations % 10 == 0 or relative_residual <= tolerance or iterations == max_iterations:
                history.append({"iteration": iterations, "relative_residual": relative_residual,
                                "energy": energy_terms(*flow, Ix, Iy, It, smoothness)["total_energy"]})
            if relative_residual <= tolerance:
                termination = "tolerance"
                break
            z = precondition(residual)
            next_rho = float(np.sum(residual * z))
            if restarted:
                direction = z.copy()
            else:
                direction = z + (next_rho / rho) * direction
            rho = next_rho

    true_residual = rhs - _apply_operator(flow, Ix, Iy, float(smoothness))
    relative_residual = (float(np.sqrt(np.sum(true_residual * true_residual)) / rhs_norm)
                         if rhs_norm else 0.0)
    converged = relative_residual <= tolerance
    if not np.isfinite(flow).all():
        raise ArithmeticError("Horn-Schunck solver produced non-finite flow.")
    terms = energy_terms(*flow, Ix, Iy, It, float(smoothness))
    if history[-1]["iteration"] != iterations:
        history.append({"iteration": iterations, "relative_residual": relative_residual,
                        "energy": terms["total_energy"]})
    else:
        history[-1]["relative_residual"] = relative_residual
        history[-1]["energy"] = terms["total_energy"]
    magnitude = np.hypot(*flow)
    height, width = first.shape
    diagnostics = {
        "width": width, "height": height,
        "smoothness": float(smoothness), "lambda": float(smoothness),
        "sigma": float(sigma), "max_iterations": int(max_iterations),
        "tolerance": float(tolerance), "iterations": int(iterations),
        "converged": bool(converged), "termination": termination,
        "relative_residual": relative_residual,
        "initial_energy": initial_energy, "final_energy": terms["total_energy"],
        "data_energy": terms["data_energy"], "smoothness_energy": terms["smoothness_energy"],
        "roughness": terms["roughness"],
        "linear_residual_rmse": math.sqrt(terms["data_energy"] / first.size),
        "global_gradient_rank": gradient_rank,
        "total_pixels": int(first.size), "eligible_pixels": int(first.size),
        "valid_pixels": int(first.size), "valid_fraction": 1.0,
        "interior_valid_fraction": 1.0,
        "median_u": float(np.median(flow[0])), "median_v": float(np.median(flow[1])),
        "median_magnitude": float(np.median(magnitude)),
        "mean_magnitude": float(np.mean(magnitude)),
        "history": history,
        "solver": "matrix-free PCG with mean-tensor Neumann cosine preconditioner",
    }
    return {"u": flow[0], "v": flow[1], "valid": np.ones(first.shape, dtype=bool),
            "diagnostics": diagnostics}


def horn_schunck(I1: np.ndarray, I2: np.ndarray, smoothness: float = 150.0, *,
                 sigma: float = 1.0, max_iterations: int = 2000,
                 tolerance: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Return the horizontal and vertical dense flow components (u, v)."""
    result = full_result(I1, I2, smoothness, sigma=sigma,
                         max_iterations=max_iterations, tolerance=tolerance)
    return result["u"], result["v"]
