"""CABS for a rigid body of any shape, given as a set of points.

A rigid molecule or particle has no conformations to sample, only orientations.
The body is described by points on its surface (or by all its atoms: only the
vertices of the convex hull matter), and the same closed-form fractions as for
the chain are averaged over random orientations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from . import geometry
from .chains import random_frames
from .estimator import _as_int

__all__ = ["RigidResult", "partition_coefficients_rigid", "ellipsoid_points"]


@dataclass(eq=False)
class RigidResult:
    """Outcome of :func:`partition_coefficients_rigid`.

    sizes        pore sizes d
    K, K_err     dictionaries: geometry name -> K0 and its standard error
    Rs, Rs_err   steric exclusion radius, half the mean width of the convex hull of the points
    C2, C2_err   roundness parameter (mean projected area of the hull over pi Rs^2)
    n_points     number of hull vertices used
    """
    sizes: np.ndarray
    K: dict
    K_err: dict
    Rs: float
    Rs_err: float
    C2: float
    C2_err: float
    n_points: int
    n_orientations: int
    n_blocks: int
    seed: int

    @property
    def Rs_over_d(self) -> np.ndarray:
        return self.Rs / self.sizes


def ellipsoid_points(axes, n_points: int = 4000) -> np.ndarray:
    """Points on the surface of an ellipsoid with semi-axes ``axes``, spread by a Fibonacci spiral.

    The convex hull of the points lies inside the ellipsoid; its mean width falls short of
    the true one by a fraction of about 1 / n_points, so K0 comes out slightly too large.
    """
    a = np.asarray(axes, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError("axes must be three positive, finite semi-axes")
    n_points = _as_int(n_points, "n_points", 4)
    i = np.arange(n_points) + 0.5
    z = 1 - 2 * i / n_points
    phi = i * np.pi * (3 - np.sqrt(5))
    r = np.sqrt(1 - z**2)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1) * a


def partition_coefficients_rigid(points, sizes, geometries=geometry.GEOMETRIES, *,
                                 n_orientations=20_000, aspect=(1.0, 1.0), seed=None,
                                 n_blocks=10) -> RigidResult:
    """Equilibrium partition coefficients K0 of a rigid body in pores.

    Parameters
    ----------
    points : array (n, 3)
        Points that span the body.  Only the vertices of their convex hull are used.
    sizes : array_like
        Pore sizes d in the unit of the coordinates: slit width, side of the channel
        or box, or DIAMETER of the cylinder or sphere.
    geometries : str or sequence of str
        Any of "slit", "channel", "box", "cylinder", "sphere".
    n_orientations : int
        Number of random orientations (rounded up to a multiple of ``n_blocks``).  Each
        gives 3 slit, 3 channel, 1 box, 12 cylinder and 6 sphere samples.
    aspect, seed, n_blocks
        As in :func:`cabs_partition.partition_coefficients`.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 1 or not np.isfinite(points).all():
        raise ValueError("points must be a finite array of shape (n, 3)")
    sizes = np.atleast_1d(np.asarray(sizes, dtype=float))
    if sizes.ndim != 1 or sizes.size == 0 or not np.isfinite(sizes).all() or (sizes <= 0).any():
        raise ValueError("sizes must be a non-empty one-dimensional array of positive, finite numbers")
    names = [geometries] if isinstance(geometries, str) else list(dict.fromkeys(geometries))
    if not names or any(name not in geometry.GEOMETRIES for name in names):
        raise ValueError(f"choose geometries from {geometry.GEOMETRIES}")
    n_orientations = _as_int(n_orientations, "n_orientations", 1)
    n_blocks = _as_int(n_blocks, "n_blocks", 2)
    try:
        if len(aspect) != 2:
            raise ValueError
        aspect = (float(aspect[0]), float(aspect[1]))
    except (TypeError, ValueError):
        raise ValueError("aspect must be a pair of numbers, for example (1.0, 1.0)") from None
    if not (np.isfinite(aspect).all() and min(aspect) > 0):
        raise ValueError("both aspect ratios must be positive and finite")
    if len(points) > 4:
        try:
            points = points[ConvexHull(points).vertices]
        except QhullError:                                   # flat or linear body: keep every point
            pass
    points = points - points.mean(axis=0)
    per_block = -(-int(n_orientations) // n_blocks)
    batch = max(1, int(8e6 / (len(points) * len(sizes))))
    root = np.random.SeedSequence(seed)
    blocks = []
    for child in root.spawn(n_blocks):
        rng = np.random.default_rng(child)
        sums = {name: np.zeros(len(sizes)) for name in names}
        span_sum = beta2 = gamma2 = 0.0
        done = 0
        while done < per_block:
            m = min(batch, per_block - done)
            frames = random_frames((m, 1), rng)
            proj = np.einsum("moac,kc->moak", frames, points)
            span = geometry.spans(proj)
            span_sum += span.mean(axis=(1, 2)).sum()
            rolled = np.roll(proj, -1, axis=-2)
            top = proj.argmax(axis=-1)
            bot = proj.argmin(axis=-1)
            beta_top = np.take_along_axis(proj, top[..., None], axis=-1)[..., 0]
            gamma_top = np.take_along_axis(rolled, top[..., None], axis=-1)[..., 0]
            beta_bot = np.take_along_axis(proj, bot[..., None], axis=-1)[..., 0]
            gamma_bot = np.take_along_axis(rolled, bot[..., None], axis=-1)[..., 0]
            beta2 += 0.5 * (beta_top**2 + beta_bot**2).mean(axis=(1, 2)).sum()
            gamma2 += 0.5 * (gamma_top**2 + gamma_bot**2).mean(axis=(1, 2)).sum()
            for name in names:
                if name == "slit":
                    frac = geometry.slit(span, sizes)
                elif name == "channel":
                    frac = geometry.channel(span, sizes, aspect[0])
                elif name == "box":
                    frac = geometry.box(span, sizes, aspect)
                elif name == "cylinder":
                    frac = geometry.cylinder(proj, sizes)
                else:
                    frac = geometry.sphere(proj, sizes)
                sums[name] += frac.sum(axis=(0, 1))
            done += m
        blocks.append({"K": {name: sums[name] / per_block for name in names}, "span": span_sum / per_block,
                       "beta2": beta2 / per_block, "gamma2": gamma2 / per_block})

    def std_err(values):
        return np.std(np.asarray(values, dtype=float), axis=0, ddof=1) / np.sqrt(n_blocks)

    K = {name: np.mean([b["K"][name] for b in blocks], axis=0) for name in names}
    K_err = {name: std_err([b["K"][name] for b in blocks]) for name in names}
    rs = 0.5 * float(np.mean([b["span"] for b in blocks]))
    if rs == 0.0:
        c2, c2_err = 0.0, 0.0
    else:
        c2 = float(np.mean([b["beta2"] - b["gamma2"] for b in blocks])) / rs**2
        c2_err = float(std_err([(b["beta2"] - b["gamma2"]) / (0.5 * b["span"]) ** 2 for b in blocks]))
    return RigidResult(
        sizes=sizes, K=K, K_err=K_err, Rs=rs, Rs_err=float(0.5 * std_err([b["span"] for b in blocks])),
        C2=c2, C2_err=c2_err,
        n_points=len(points), n_orientations=per_block * n_blocks, n_blocks=int(n_blocks), seed=int(root.entropy),
    )
