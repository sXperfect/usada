"""3D Hilbert space-filling curve initialization for polymer coordinates."""

from __future__ import annotations

import numpy as np


def _rot(
    n: int, x: int, y: int, z: int, rx: int, ry: int, rz: int
) -> tuple[int, int, int]:
    if ry == 0:
        if rz == 1:
            x, y = n - 1 - y, n - 1 - x
        x, y = y, x
    if rx == 1:
        x, y = n - 1 - x, n - 1 - y
    return x, y, z


def _d2xyz(n: int, d: int) -> tuple[int, int, int]:
    """Convert 1D index along a 3D Hilbert curve to integer (x, y, z) coordinates."""
    x = y = z = 0
    s = 1
    t = d
    while s < n:
        rx = 1 & (t // 2)
        ry = 1 & (t ^ rx)
        rz = 1 & (t // 4)
        x, y, z = _rot(s, x, y, z, rx, ry, rz)
        x += s * rx
        y += s * ry
        z += s * rz
        t //= 8
        s *= 2
    return x, y, z


def generate_hilbert_curve(n_points: int, scale: float = 1.0) -> np.ndarray:
    """Generate a centered, scaled 3D Hilbert curve with ``n_points`` vertices."""
    if n_points <= 0:
        raise ValueError(f"n_points must be positive, got {n_points}")
    order = max(1, int(np.ceil(np.log2(max(n_points, 2) ** (1.0 / 3.0)))))
    side = 2**order
    pts = np.array([_d2xyz(side, i) for i in range(n_points)], dtype=np.float64)
    pts -= np.mean(pts, axis=0)
    pts /= float(np.max(pts) - np.min(pts)) + 1e-8
    pts *= scale
    return pts
