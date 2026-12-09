"""Bulk conformations of a freely jointed chain and random orientations."""
from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, QhullError

__all__ = ["generate_fjc", "random_frames", "hull_points", "radius_of_gyration_fjc"]

# Below this number of beads the convex hull is not worth computing.
_HULL_THRESHOLD = 32


def generate_fjc(n_beads: int, n_chains: int, rng: np.random.Generator,
                 bond_length: float = 1.0) -> np.ndarray:
    """Return ``n_chains`` freely jointed chains as an array (n_chains, n_beads, 3).

    A chain has ``n_beads`` point beads joined by ``n_beads - 1`` bonds of fixed
    length ``bond_length`` and independent, isotropic orientations.  Each chain is
    returned with its centre of mass at the origin.
    """
    if n_beads < 2:
        raise ValueError("a chain needs at least two beads")
    if n_chains < 1:
        raise ValueError("n_chains must be at least 1")
    bond_length = float(bond_length)
    if not (np.isfinite(bond_length) and bond_length > 0):
        raise ValueError("bond_length must be positive and finite")
    steps = rng.standard_normal((n_chains, n_beads - 1, 3))
    steps /= np.linalg.norm(steps, axis=2, keepdims=True)
    positions = np.zeros((n_chains, n_beads, 3))
    np.cumsum(steps, axis=1, out=positions[:, 1:])
    positions *= bond_length
    positions -= positions.mean(axis=1, keepdims=True)
    return positions


def random_frames(shape, rng: np.random.Generator) -> np.ndarray:
    """Uniformly distributed right-handed orthonormal frames, shape ``shape + (3, 3)``.

    The rows of each 3 x 3 matrix are three orthonormal unit vectors.  The frames
    are drawn from the uniform (Haar) distribution on rotations by way of random
    unit quaternions.
    """
    q = rng.standard_normal(tuple(np.atleast_1d(shape)) + (4,))
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    frames = np.empty(q.shape[:-1] + (3, 3))
    frames[..., 0, 0] = 1 - 2 * (y * y + z * z)
    frames[..., 0, 1] = 2 * (x * y - z * w)
    frames[..., 0, 2] = 2 * (x * z + y * w)
    frames[..., 1, 0] = 2 * (x * y + z * w)
    frames[..., 1, 1] = 1 - 2 * (x * x + z * z)
    frames[..., 1, 2] = 2 * (y * z - x * w)
    frames[..., 2, 0] = 2 * (x * z - y * w)
    frames[..., 2, 1] = 2 * (y * z + x * w)
    frames[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return frames


def hull_points(positions: np.ndarray) -> np.ndarray:
    """Reduce each chain to the vertices of its convex hull.

    Whether a conformation fits into a convex pore depends only on the beads at
    the vertices of its convex hull, so all other beads can be dropped before
    the geometry is tested.  The result has shape (n_chains, k, 3), where k is
    the largest number of hull vertices in the batch; chains with fewer vertices
    are padded by repeating one of their vertices, which changes nothing.

    Short chains (up to 32 beads) are returned unchanged.
    """
    n_chains, n_beads, _ = positions.shape
    if n_beads <= _HULL_THRESHOLD:
        return positions
    vertex_lists = []
    for chain in positions:
        try:
            vertex_lists.append(ConvexHull(chain).vertices)
        except QhullError:                       # degenerate (flat) conformation: keep every bead
            vertex_lists.append(np.arange(n_beads))
    k = max(len(v) for v in vertex_lists)
    reduced = np.empty((n_chains, k, 3))
    for i, vertices in enumerate(vertex_lists):
        reduced[i, :len(vertices)] = positions[i, vertices]
        reduced[i, len(vertices):] = positions[i, vertices[0]]
    return reduced


def radius_of_gyration_fjc(n_beads: int, bond_length: float = 1.0):
    """Exact root-mean-square radius of gyration of a freely jointed chain.

    <Rg^2> = b^2 (N^2 - 1) / (6 N) for N beads; equation (48) of the 2008 paper.
    """
    n = np.asarray(n_beads, dtype=float)
    b = np.asarray(bond_length, dtype=float)
    if not np.isfinite(n).all() or (n < 2).any():
        raise ValueError("n_beads must be finite and at least 2")
    if not np.isfinite(b).all() or (b <= 0).any():
        raise ValueError("bond_length must be positive and finite")
    out = b * np.sqrt((n**2 - 1) / (6.0 * n))
    return float(out) if np.ndim(n_beads) == 0 and np.ndim(bond_length) == 0 else out
