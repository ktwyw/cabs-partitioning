"""Per-conformation acceptance fractions for the five pore geometries.

Every function takes

``proj``  : array (..., 3, k), the coordinates of the k (hull) beads of each
            conformation along three orthonormal axes, measured from a point
            fixed in the molecule, and
``sizes`` : array (S,), the pore sizes d,

and returns an array (..., S): for each conformation, orientation and pore size,
the fraction of positions of the chain inside the pore at which no bead crosses
a wall.  Averaging this fraction over conformations and orientations gives the
equilibrium partition coefficient K0 (equation (16) of the 2008 paper).

The size d is the wall-to-wall distance for a slit, the side for a channel or
a box, and the DIAMETER for a cylinder or a sphere.

The reference point does not affect the spans.  For the cylinder and the
sphere any point fixed in the molecule gives the same average; the package uses
the centre of mass, as the 2010 paper does, because it lies inside the pore
whenever the chain does and gives the smallest statistical error.
"""
from __future__ import annotations

from itertools import permutations

import numpy as np

__all__ = ["GEOMETRIES", "spans", "slit", "channel", "box", "cylinder", "sphere"]

GEOMETRIES = ("slit", "channel", "box", "cylinder", "sphere")


def _ramp(x):
    return np.maximum(x, 0.0)


def spans(proj: np.ndarray) -> np.ndarray:
    """Span of each conformation along each of the three axes, shape (..., 3)."""
    return proj.max(axis=-1) - proj.min(axis=-1)


def slit(span: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Slit of width d: R(1 - X/d), averaged over the three axes.  2008 paper, eq. (23)."""
    return _ramp(1.0 - span[..., :, None] / sizes).mean(axis=-2)


def channel(span: np.ndarray, sizes: np.ndarray, aspect: float = 1.0) -> np.ndarray:
    """Channel of cross-section d x (aspect d).  2008 paper, eq. (24).

    The two pairs of walls are assigned to the pairs of the three axes: the three
    unordered pairs for a square channel, all six ordered pairs otherwise.
    """
    total = 0.0
    pairs = [(0, 1), (1, 2), (2, 0)] if aspect == 1.0 else list(permutations(range(3), 2))
    for a, b in pairs:
        total = total + (_ramp(1.0 - span[..., a, None] / sizes)
                         * _ramp(1.0 - span[..., b, None] / (aspect * sizes)))
    return total / len(pairs)


def box(span: np.ndarray, sizes: np.ndarray, aspect=(1.0, 1.0)) -> np.ndarray:
    """Box of size d x (aspect[0] d) x (aspect[1] d).  2008 paper, eq. (25)."""
    factors = (1.0, float(aspect[0]), float(aspect[1]))
    orders = [(0, 1, 2)] if factors == (1.0, 1.0, 1.0) else list(permutations(range(3)))
    total = 0.0
    for order in orders:
        term = 1.0
        for axis, factor in zip(order, factors):
            term = term * _ramp(1.0 - span[..., axis, None] / (factor * sizes))
        total = total + term
    return total / len(orders)


def _radial_interval(x, half_chord_sq, radius, power):
    """Shared kernel of the cylinder and the sphere.

    The centre of mass sits at distance r from the pore axis (or centre) along a
    ray; bead i is then at distance sqrt((r + x_i)^2 + t_i^2) from it, where t_i
    is the part of its position perpendicular to the ray.  With
    s_i = sqrt(Rp^2 - t_i^2), the chain is inside for r_minus < r < r_plus with

        r_plus  = min_i (-x_i + s_i),      r_minus = max(0, max_i (-x_i - s_i)).

    For the opposite ray x_i changes sign, so both rays need only the two
    minima A = min_i (s_i - x_i) and B = min_i (s_i + x_i):

        ray:           r_plus = A,   r_minus = max(0, -B)
        opposite ray:  r_plus = B,   r_minus = max(0, -A)

    ``half_chord_sq`` holds s_i^2 with shape (..., k, S) and is overwritten;
    ``x`` has shape (..., k) and ``radius`` shape (S,).  Where a bead cannot fit
    at all, s_i^2 is negative, its square root is NaN, the NaN survives the
    minimum and the comparison below is False, so that the contribution is zero.
    Returns the sum of (r_plus/Rp)^p - (r_minus/Rp)^p over the two rays, shape
    (..., S).
    """
    x = x[..., None]
    with np.errstate(invalid="ignore"):
        s = np.sqrt(half_chord_sq, out=half_chord_sq)
        s -= x
        a = s.min(axis=-2) / radius
        s += 2 * x
        b = s.min(axis=-2) / radius
        out = 0.0
        for r_plus, other in ((a, b), (b, a)):
            r_minus = np.maximum(-other, 0.0)
            out = out + np.where(r_plus > r_minus, r_plus**power - r_minus**power, 0.0)
    return out


def cylinder(proj: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Infinitely long cylinder of diameter d.  2010 paper, eqs. (14) to (17).

    Each of the three axes serves in turn as the cylinder axis; in the plane of
    the other two, four rays (plus and minus each in-plane axis) are used.
    """
    radius = 0.5 * np.asarray(sizes, dtype=float)
    total = 0.0
    for axis in range(3):
        u, v = [a for a in range(3) if a != axis]
        for along, across in ((u, v), (v, u)):
            x = proj[..., along, :]
            t = proj[..., across, :]
            half_chord_sq = radius**2 - (t**2)[..., None]
            total = total + _radial_interval(x, half_chord_sq, radius, 2)
    return total / 12.0


def sphere(proj: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """Spherical cavity of diameter d.  2010 paper, eqs. (18) to (20).

    Six rays are used: plus and minus each of the three axes.
    """
    radius = 0.5 * np.asarray(sizes, dtype=float)
    dist_sq = (proj**2).sum(axis=-2)                       # squared distance of each bead from the centre of mass
    total = 0.0
    for axis in range(3):
        x = proj[..., axis, :]
        half_chord_sq = radius**2 - (dist_sq - x**2)[..., None]
        total = total + _radial_interval(x, half_chord_sq, radius, 3)
    return total / 6.0
