"""Single-scale Lucas-Kanade optical flow for SYDE 671, Assignment 5 Part A.

Only NumPy is needed. No optical-flow library, pyramid, warping or iterative
refinement is used. The local normal matrix contains SUMS, so the assignment's
minimum-eigenvalue threshold of 0.01 applies to that matrix, not its average.

Coordinates follow image conventions: u is positive right, v positive down,
and both are measured in pixels from I1 to I2. Invalid flow is represented by
NaN, rather than an apparently valid zero-motion estimate.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import BinaryIO

import numpy as np


def read_pnm(source: str | Path | bytes | BinaryIO, grayscale: bool = True) -> np.ndarray:
    """Read binary PGM/PPM (P5/P6), including big-endian 16-bit PGM.

    Values are divided by the header's declared maxval, never the observed
    image maximum. P6 is converted with Rec. 601 luminance weights unless
    ``grayscale=False``. Comments and CRLF headers are supported. A byte string
    is treated as file contents, which also allows reading ZIP entries directly.
    """
    if isinstance(source, bytes):
        data = source
    elif hasattr(source, "read"):
        data = source.read()
    else:
        data = Path(source).read_bytes()
    if not isinstance(data, bytes):
        raise ValueError("PNM input must be binary bytes.")

    position = 0
    whitespace = b" \t\r\n\v\f"

    def token() -> bytes:
        nonlocal position
        while position < len(data):
            if data[position] in whitespace:
                position += 1
            elif data[position] == ord("#"):
                newline = data.find(b"\n", position)
                position = len(data) if newline < 0 else newline + 1
            else:
                break
        start = position
        while position < len(data) and data[position] not in whitespace + b"#":
            position += 1
        if start == position:
            raise ValueError("Incomplete PNM header.")
        return data[start:position]

    magic = token()
    if magic not in (b"P5", b"P6"):
        raise ValueError("Only binary P5 (PGM) and P6 (PPM) images are supported.")
    try:
        width, height, maxval = int(token()), int(token()), int(token())
    except ValueError as exc:
        raise ValueError("PNM dimensions and maxval must be integers.") from exc
    if width < 1 or height < 1 or not 1 <= maxval <= 65535:
        raise ValueError("Invalid PNM dimensions or maxval (must be 1..65535).")
    if position >= len(data) or data[position] not in whitespace:
        raise ValueError("PNM header must end with whitespace.")
    # Consume exactly the raster separator; pixel bytes can themselves be
    # whitespace or '#', so lstrip() would silently corrupt some valid images.
    if data[position:position + 2] == b"\r\n":
        position += 2
    else:
        position += 1
    channels = 1 if magic == b"P5" else 3
    bytes_per_sample = 1 if maxval < 256 else 2
    count = width * height * channels
    if len(data) - position < count * bytes_per_sample:
        raise ValueError("Truncated PNM raster.")
    dtype = np.uint8 if bytes_per_sample == 1 else np.dtype(">u2")
    pixels = np.frombuffer(data, dtype=dtype, count=count, offset=position)
    if np.any(pixels > maxval):
        raise ValueError("PNM raster contains a sample larger than maxval.")
    shape = (height, width) if channels == 1 else (height, width, channels)
    image = pixels.astype(np.float64).reshape(shape) / maxval
    if channels == 3 and grayscale:
        image = image @ np.array([0.299, 0.587, 0.114], dtype=np.float64)
    return image


def _gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian convolution with reflected image boundaries."""
    if sigma == 0:
        return image.copy()
    radius = max(1, int(math.ceil(3 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights /= weights.sum()
    result = image
    for axis in (1, 0):
        padding = [(0, 0), (0, 0)]
        padding[axis] = (radius, radius)
        padded = np.pad(result, padding, mode="reflect")
        blurred = np.zeros_like(image)
        for offset, weight in enumerate(weights):
            slices = [slice(None), slice(None)]
            slices[axis] = slice(offset, offset + image.shape[axis])
            blurred += weight * padded[tuple(slices)]
        result = blurred
    return result


def _window_sum(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Return full-window sums at window centers using an integral image."""
    integral = np.pad(image.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    sums = (integral[height:, width:] - integral[:-height, width:]
            - integral[height:, :-width] + integral[:-height, :-width])
    result = np.zeros_like(image)
    half_h, half_w = height // 2, width // 2
    result[half_h:image.shape[0] - half_h,
           half_w:image.shape[1] - half_w] = sums
    return result


def full_result(I1: np.ndarray, I2: np.ndarray, windowSize: tuple[int, int] | list[int],
                threshold: float = 0.01, *, sigma: float = 1.0) -> dict:
    """Estimate dense single-scale LK flow with a validity mask and diagnostics.

    Inputs must be equal-shaped 2D grayscale arrays normalized to [0, 1].
    ``windowSize`` is (WIDTH, HEIGHT), with odd sizes >= 3. Each frame receives
    optional Gaussian presmoothing (sigma=1 pixel by default). Ix and Iy are
    central differences of the mean of the smoothed frames; It = I2 - I1.

    Every local matrix is formed from the unweighted sum of the gradient
    products over its window. A pixel is accepted only if its smallest
    eigenvalue is >= threshold AND its matrix has numerical rank 2. A border
    of half the window plus one derivative pixel is excluded. min_eigenvalue
    is NaN outside this eligible interior. No ridge term is added.
    """
    first, second = np.asarray(I1, dtype=np.float64), np.asarray(I2, dtype=np.float64)
    if first.ndim != 2 or first.shape != second.shape:
        raise ValueError("I1 and I2 must be equal-shaped 2D grayscale images.")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Images must contain only finite values.")
    if np.any(first < 0) or np.any(first > 1) or np.any(second < 0) or np.any(second > 1):
        raise ValueError("Normalize image intensities to [0, 1] first.")
    try:
        if len(windowSize) != 2:
            raise ValueError
        width, height = windowSize
        if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
               for value in (width, height)):
            raise ValueError
        width, height = int(width), int(height)
    except (TypeError, ValueError) as exc:
        raise ValueError("windowSize must be two odd integer sizes: (width, height).") from exc
    image_h, image_w = first.shape
    if (width < 3 or height < 3 or width % 2 != 1 or height % 2 != 1
            or width > image_w - 2 or height > image_h - 2):
        raise ValueError("Odd window dimensions >= 3 must fit inside the derivative-valid image.")
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative.")
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative.")

    smoothed_first = _gaussian_blur(first, sigma)
    smoothed_second = _gaussian_blur(second, sigma)
    average = 0.5 * (smoothed_first + smoothed_second)
    Iy, Ix = np.gradient(average)
    It = smoothed_second - smoothed_first
    Sxx, Syy, Sxy, Sxt, Syt = (
        _window_sum(product, width, height)
        for product in (Ix * Ix, Iy * Iy, Ix * Iy, Ix * It, Iy * It)
    )
    trace = Sxx + Syy
    discriminant = np.sqrt(np.maximum((Sxx - Syy) ** 2 + 4 * Sxy ** 2, 0))
    eigenvalue = np.maximum(0.5 * (trace - discriminant), 0)
    determinant = Sxx * Syy - Sxy ** 2

    eligible = np.zeros(first.shape, dtype=bool)
    border_y, border_x = height // 2 + 1, width // 2 + 1
    eligible[border_y:image_h - border_y, border_x:image_w - border_x] = True
    rank_tolerance = 64 * np.finfo(np.float64).eps * trace
    valid = (eligible & (eigenvalue >= threshold)
             & (eigenvalue > rank_tolerance) & (determinant > 0))
    u = np.full(first.shape, np.nan, dtype=np.float64)
    v = np.full(first.shape, np.nan, dtype=np.float64)
    np.divide(Sxy * Syt - Syy * Sxt, determinant, out=u, where=valid)
    np.divide(Sxy * Sxt - Sxx * Syt, determinant, out=v, where=valid)
    eigenvalue = np.where(eligible, eigenvalue, np.nan)
    valid_count, eligible_count = int(valid.sum()), int(eligible.sum())
    magnitude = np.hypot(u[valid], v[valid])
    residual = Ix[valid] * u[valid] + Iy[valid] * v[valid] + It[valid]
    diagnostics = {
        "width": image_w,
        "height": image_h,
        "window": [width, height],
        "threshold": float(threshold),
        "sigma": float(sigma),
        "total_pixels": int(first.size),
        "eligible_pixels": eligible_count,
        "valid_pixels": valid_count,
        "valid_fraction": valid_count / first.size,
        "interior_valid_fraction": valid_count / eligible_count if eligible_count else 0.0,
        "median_u": float(np.median(u[valid])) if valid_count else None,
        "median_v": float(np.median(v[valid])) if valid_count else None,
        "median_magnitude": float(np.median(magnitude)) if valid_count else None,
        "mean_magnitude": float(np.mean(magnitude)) if valid_count else None,
        "linear_residual_rmse": float(np.sqrt(np.mean(residual ** 2))) if valid_count else None,
    }
    return {"u": u, "v": v, "valid": valid, "min_eigenvalue": eigenvalue,
            "diagnostics": diagnostics}


def optical_flow(I1: np.ndarray, I2: np.ndarray, windowSize: tuple[int, int] | list[int],
                 threshold: float = 0.01, *, sigma: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Assignment interface: return horizontal/vertical flow arrays (u, v)."""
    result = full_result(I1, I2, windowSize, threshold, sigma=sigma)
    return result["u"], result["v"]
