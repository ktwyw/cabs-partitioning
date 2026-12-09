"""Theory for the partitioning of a hard ellipsoid into pores.

An ellipsoid with semi-axes (a, b, c) is a convex rigid body; only its
orientation is averaged over.  Its support function along a unit vector u,
given in the body frame, is

    h(u) = sqrt(a^2 u_x^2 + b^2 u_y^2 + c^2 u_z^2),

and its span along u is 2 h(u).  Everything below follows from h.

Sizes
-----
steric exclusion radius   Rs = <h> = R_G(a^2, b^2, c^2)          (half the mean width)
surface area              S  = 4 pi R_G(a^2 b^2, a^2 c^2, b^2 c^2)
volume                    V  = 4 pi a b c / 3
roundness                 C2 = S / (4 pi Rs^2)

with R_G Carlson's symmetric elliptic integral of the second kind.

Wide pores: exact polynomials in 1/d  (d = slit width, side, or DIAMETER)
----------------------------------------------------------------------
slit      K0 = 1 - 2 Rs/d                                         for d >= 2 a_max
channel   K0 = 1 - 4 Rs/d + 4 M2/d^2                              for d >= 2 a_max
box       K0 = 1 - 6 Rs/d + 12 M2/d^2 - 8 M3/d^3                  for d >= 2 a_max
cylinder  K0 = 1 - 2 lam + C2 lam^2,            lam = Rs/Rp       for Rp >= a_max^2 / a_min
sphere    K0 = 1 - 3 lam + 3 C2 lam^2 - a b c / Rp^3              for Rp >= a_max^2 / a_min

M2 = <h(u1) h(u2)> and M3 = <h(u1) h(u2) h(u3)> are averages over orthonormal
triads.  The cylinder and sphere results are Steiner-type formulas: when the
pore radius is at least the largest radius of curvature of the body, the set of
allowed positions has support function Rp - h, and its area or volume is a
polynomial whose coefficients are the mean width, the surface area and the
volume of the body (see docs/ellipsoid_theory.md).

Narrower pores
--------------
slit, channel, box   quadrature over orientations of the same closed-form fractions
cylinder             exact area of a disc eroded by the elliptical shadow, for every
                     radius, averaged over the direction of the pore axis
sphere               for a spheroid the allowed region is a body of revolution, which gives a
                     one-dimensional integral; for a triaxial ellipsoid its volume is
                     integrated over directions with an exact farthest-point condition

Accuracy of the quadratures: the absolute error of K0 is below about 1e-5 (channel, box) and
1e-6 (slit, cylinder, sphere).  Within a few per cent of the smallest pore, where K0 is
itself of that order, the relative error is therefore not controlled; raise ``n`` there.
"""
from __future__ import annotations

import numpy as np
from scipy import special

__all__ = [
    "support", "steric_radius", "surface_area", "volume", "roundness", "second_moments",
    "smallest_pore", "polynomial_range", "wide_pore", "slit", "channel", "box", "cylinder",
    "sphere", "partition", "eroded_disc_area",
]

_GEOMETRIES = ("slit", "channel", "box", "cylinder", "sphere")


def _axes(axes):
    a = np.asarray(axes, dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError("axes must be three positive, finite semi-axes (a, b, c)")
    return a


def _sizes(sizes):
    d = np.atleast_1d(np.asarray(sizes, dtype=float))
    if d.ndim != 1 or d.size == 0 or not np.isfinite(d).all() or (d <= 0).any():
        raise ValueError("sizes must be a non-empty one-dimensional array of positive, finite numbers")
    return d


# ----------------------------------------------------------------------------- size parameters
def support(axes, u):
    """Support function h(u) for unit vectors u (..., 3) given in the body frame."""
    a = _axes(axes)
    return np.sqrt(((np.asarray(u, dtype=float) * a) ** 2).sum(axis=-1))


def steric_radius(axes) -> float:
    """Steric exclusion radius Rs = <h>, half the mean width: R_G(a^2, b^2, c^2)."""
    a = _axes(axes)
    return float(special.elliprg(*(a**2)))


def surface_area(axes) -> float:
    """Surface area: 4 pi R_G(a^2 b^2, a^2 c^2, b^2 c^2)."""
    a, b, c = _axes(axes)
    return float(4 * np.pi * special.elliprg((a * b) ** 2, (a * c) ** 2, (b * c) ** 2))


def volume(axes) -> float:
    """Volume 4 pi a b c / 3."""
    return float(4 * np.pi * np.prod(_axes(axes)) / 3)


def roundness(axes) -> float:
    """C2 = S / (4 pi Rs^2): 1 for a sphere, 0 for a needle, 8/pi^2 for a flat disc."""
    return surface_area(axes) / (4 * np.pi * steric_radius(axes) ** 2)


def smallest_pore(axes) -> dict:
    """Pore size d below which the ellipsoid cannot enter in any orientation (K0 = 0).

    slit      2 a_min
    channel   sqrt(2 (a_mid^2 + a_min^2))       the two shorter axes along the diagonals of the square
    box       2 sqrt((a^2 + b^2 + c^2) / 3)     an orientation in which the three widths are equal
    cylinder  2 a_mid                           the long axis along the pore axis
    sphere    2 a_max
    """
    lo, mid, hi = np.sort(_axes(axes))
    return {"slit": float(2 * lo), "channel": float(np.sqrt(2 * (mid**2 + lo**2))),
            "box": float(2 * np.sqrt((lo**2 + mid**2 + hi**2) / 3)), "cylinder": float(2 * mid),
            "sphere": float(2 * hi)}


def polynomial_range(axes) -> dict:
    """Pore size d from which the wide-pore polynomial of :func:`wide_pore` is exact."""
    lo, _, hi = np.sort(_axes(axes))
    wide, smooth = float(2 * hi), float(2 * hi**2 / lo)
    return {"slit": wide, "channel": wide, "box": wide, "cylinder": smooth, "sphere": smooth}


# ----------------------------------------------------------------------------- orientation quadratures
def _sphere_rule(n=160):
    """Directions on one octant of the unit sphere with weights that sum to one.

    Gauss-Legendre in cos(theta) and in phi.  The integrands are even in every component
    of u, so one octant suffices.
    """
    n = int(n)
    if n < 2:
        raise ValueError("n must be at least 2")
    x, w = np.polynomial.legendre.leggauss(n)
    c = 0.5 * (x + 1)
    phi = 0.5 * (x + 1) * (np.pi / 2)
    s = np.sqrt(1 - c**2)
    u = np.stack([np.outer(s, np.cos(phi)), np.outer(s, np.sin(phi)), np.outer(c, np.ones(n))], axis=-1)
    return u.reshape(-1, 3), (np.outer(w, w) / 4).reshape(-1)


def _rotation_rule(n=48):
    """Rotations (rows are an orthonormal triad) with weights: Euler angles z-y-z.

    Trapezoid rule in the two periodic angles, Gauss-Legendre in cos(beta).
    """
    n = int(n)
    if n < 2:
        raise ValueError("n must be at least 2")
    alpha = (np.arange(2 * n) + 0.5) * np.pi / n
    gamma = (np.arange(2 * n) + 0.5) * np.pi / n
    x, w = np.polynomial.legendre.leggauss(n)
    beta = np.arccos(x)
    A, B, G = np.meshgrid(alpha, beta, gamma, indexing="ij")
    ca, sa, cb, sb, cg, sg = np.cos(A), np.sin(A), np.cos(B), np.sin(B), np.cos(G), np.sin(G)
    frames = np.empty(A.shape + (3, 3))
    frames[..., 0, 0] = ca * cb * cg - sa * sg
    frames[..., 0, 1] = -ca * cb * sg - sa * cg
    frames[..., 0, 2] = ca * sb
    frames[..., 1, 0] = sa * cb * cg + ca * sg
    frames[..., 1, 1] = -sa * cb * sg + ca * cg
    frames[..., 1, 2] = sa * sb
    frames[..., 2, 0] = -sb * cg
    frames[..., 2, 1] = sb * sg
    frames[..., 2, 2] = cb
    weights = np.broadcast_to(w[None, :, None], A.shape) / (2 * (2 * n) ** 2)
    return frames.reshape(-1, 3, 3), weights.reshape(-1)


def second_moments(axes, n=48):
    """M2 = <h(u1) h(u2)> and M3 = <h(u1) h(u2) h(u3)> over orthonormal triads."""
    frames, weights = _rotation_rule(n)
    h = support(axes, frames)                                   # (nodes, 3)
    return float(weights @ (h[:, 0] * h[:, 1])), float(weights @ h.prod(axis=1))


# ----------------------------------------------------------------------------- wide pores
def wide_pore(geometry: str, axes, sizes):
    """The wide-pore polynomial (see the module docstring); exact from :func:`polynomial_range` on."""
    if geometry not in _GEOMETRIES:
        raise ValueError(f"unknown geometry {geometry!r}")
    d = _sizes(sizes)
    rs = steric_radius(axes)
    if geometry == "slit":
        out = 1 - 2 * rs / d
    elif geometry in ("channel", "box"):
        m2, m3 = second_moments(axes)
        out = 1 - 4 * rs / d + 4 * m2 / d**2 if geometry == "channel" else \
            1 - 6 * rs / d + 12 * m2 / d**2 - 8 * m3 / d**3
    else:
        lam = 2 * rs / d
        c2 = roundness(axes)
        out = 1 - 2 * lam + c2 * lam**2 if geometry == "cylinder" else \
            1 - 3 * lam + 3 * c2 * lam**2 - np.prod(_axes(axes)) / (d / 2) ** 3
    return out if np.ndim(sizes) else out[0]


# ----------------------------------------------------------------------------- slit, channel, box
def slit(axes, sizes, n=400):
    """K0 for a slit of width d: <R(1 - 2 h(u)/d)> over directions u."""
    d = _sizes(sizes)
    u, weights = _sphere_rule(n)
    h = support(axes, u)
    out = np.array([weights @ np.maximum(1 - 2 * h / size, 0) for size in d])
    return out if np.ndim(sizes) else out[0]


def _rectangular(axes, sizes, dims, n):
    d = _sizes(sizes)
    frames, weights = _rotation_rule(n)
    h = support(axes, frames)[:, :dims]
    out = np.array([weights @ np.maximum(1 - 2 * h / size, 0).prod(axis=1) for size in d])
    return out if np.ndim(sizes) else out[0]


def channel(axes, sizes, n=64):
    """K0 for a square channel of side d: <R(1 - 2h(u1)/d) R(1 - 2h(u2)/d)> over rotations."""
    return _rectangular(axes, sizes, 2, n)


def box(axes, sizes, n=64):
    """K0 for a cubic box of side d: the product of three ramps, averaged over rotations."""
    return _rectangular(axes, sizes, 3, n)


# ----------------------------------------------------------------------------- disc eroded by an ellipse
def _boundary_arc(p, q, radius, n_t=96):
    """One quarter of the boundary of the set of centres from which a disc covers an ellipse.

    Ellipse x = (p cos t, q sin t), p >= q; disc of the given radius >= p.  A centre c on the
    boundary has the ellipse touching the circle from inside at its farthest point x, so that
    c = x - radius * n(x), with n the outward unit normal.  This holds for |sin t| <= sin t1,

        sin^2 t1 = q^2 (radius^2 / p^2 - 1) / (p^2 - q^2)      (capped at 1),

    beyond which the curve doubles back; the true boundary then has a corner on the minor
    axis.  With X = -c_x >= 0 and Y = -c_y >= 0, returns X, Y, dX/dt, dY/dt at Gauss-Legendre
    nodes t in (0, t1) and the quadrature weights, each of shape (m, n_t) for inputs of shape (m,).
    """
    gap = np.maximum(p**2 - q**2, 1e-300)
    sin_t1 = np.sqrt(np.clip(q**2 * (radius**2 / p**2 - 1) / gap, 0.0, 1.0))
    sin_t1 = np.where(p**2 - q**2 < 1e-12 * p**2, 1.0, sin_t1)                 # a circle: no corner
    t1 = np.arcsin(sin_t1)[:, None]
    nodes, w = np.polynomial.legendre.leggauss(n_t)
    t = 0.5 * (nodes + 1) * t1
    weights = 0.5 * w * t1
    p, q, radius = p[:, None], q[:, None], radius[:, None]
    cos_t, sin_t = np.cos(t), np.sin(t)
    s = np.sqrt((q * cos_t) ** 2 + (p * sin_t) ** 2)
    ds = (p**2 - q**2) * sin_t * cos_t / s
    fx, fy = radius * q / s - p, radius * p / s - q
    dfx, dfy = -radius * q * ds / s**2, -radius * p * ds / s**2
    return cos_t * fx, sin_t * fy, -sin_t * fx + cos_t * dfx, cos_t * fy + sin_t * dfy, weights


def eroded_disc_area(p, q, radius):
    """Area of the set of points c such that the disc of the given radius about c covers the ellipse.

    ``p`` and ``q`` are the positive semi-axes (in either order); below ``p >= q`` denotes the
    sorted pair.  The result is 0 for radius < p and equals

        pi radius^2 - radius * perimeter + pi p q

    for radius >= p^2 / q, the largest radius of curvature of the ellipse.  In between the
    region has two corners and the area is obtained by quadrature along its boundary.
    """
    p_in, q_in, r_in = np.asarray(p, float), np.asarray(q, float), np.asarray(radius, float)
    if not (np.isfinite(p_in).all() and np.isfinite(q_in).all() and np.isfinite(r_in).all()):
        raise ValueError("p, q and radius must be finite")
    if (p_in <= 0).any() or (q_in <= 0).any() or (r_in < 0).any():
        raise ValueError("semi-axes p, q must be positive and radius not negative")
    scalar = p_in.ndim == 0 and q_in.ndim == 0 and r_in.ndim == 0
    p_b, q_b, r_b = np.broadcast_arrays(p_in, q_in, r_in)
    p, q, radius = np.maximum(p_b, q_b), np.minimum(p_b, q_b), r_b
    perimeter = 4 * p * special.ellipe(1 - (q / p) ** 2)
    area = np.array(np.where(radius >= p, np.pi * radius**2 - radius * perimeter + np.pi * p * q, 0.0))
    corners = (radius >= p) & (radius * q < p**2)               # only these need the boundary integral
    index = np.flatnonzero(corners)
    flat_p, flat_q, flat_r, flat_area = p.ravel(), q.ravel(), radius.ravel(), area.reshape(-1)
    for start in range(0, len(index), 50_000):                  # bounded memory
        part = index[start:start + 50_000]
        x, _, _, dy, weights = _boundary_arc(flat_p[part], flat_q[part], flat_r[part])
        flat_area[part] = 4 * (weights * x * dy).sum(axis=1)
    return float(area) if scalar else area


def _shadow(axes, n_dir):
    """Semi-axes p >= q of the shadow of the ellipsoid along each direction of one octant."""
    a2 = _axes(axes) ** 2
    u, weights = _sphere_rule(n_dir)
    u2 = u**2
    total = a2.sum() - u2 @ a2                                  # p^2 + q^2
    product = u2 @ (a2.prod() / a2)                             # p^2 q^2
    root = np.sqrt(np.maximum(total**2 - 4 * product, 0.0))
    return np.sqrt((total + root) / 2), np.sqrt(np.maximum((total - root) / 2, 0.0)), weights


def _cylinder_quadrature(axes, d, n_dir):
    """Average of the eroded-disc area over the direction of the pore axis, for every size."""
    p, q, weights = _shadow(axes, n_dir)
    return np.array([eroded_disc_area(p, q, size / 2) @ weights / (np.pi * (size / 2) ** 2) for size in d])


def cylinder(axes, sizes, n_dir=96):
    """K0 for a cylindrical pore of diameter d.

    For each direction of the pore axis the ellipsoid casts an elliptical shadow; the pore
    axis may pass through the points from which a disc of radius d/2 covers that shadow.
    Their area is known in closed or one-dimensional form (:func:`eroded_disc_area`) and is
    averaged over the direction of the axis; in the range of :func:`polynomial_range` the
    average is the wide-pore polynomial.
    """
    d = _sizes(sizes)
    wide = d >= polynomial_range(axes)["cylinder"]
    out = np.empty_like(d)
    if wide.any():
        out[wide] = wide_pore("cylinder", axes, d[wide])
    if (~wide).any():
        out[~wide] = _cylinder_quadrature(axes, d[~wide], n_dir)
    return out if np.ndim(sizes) else out[0]


def _farthest_distance(axes, c):
    """Distance from each point c (m, 3) to the farthest point of the ellipsoid.

    The farthest point x satisfies x_i = a_i^2 c_i / (a_i^2 - t) with t = a_max^2 + s (s > 0)
    the root of F(s) = sum_i a_i^2 c_i^2 / (s + a_max^2 - a_i^2)^2 = 1, unless c has zero
    projection on the maximal semi-axis eigenspace and sum_{a_i < a_max} a_i^2 c_i^2 /
    (a_max^2 - a_i^2)^2 <= 1, where t = a_max^2 and the exact distance is
    a_max * sqrt(1 + sum_{a_i < a_max} c_i^2 / (a_max^2 - a_i^2)).  Solving the concave
    secular form F(s)^(-1/2) - 1 = 0 from a tight lower bound converges monotonically.
    """
    axes = _axes(axes)
    c = np.asarray(c, dtype=float)
    a2 = axes**2
    top = a2.max()
    a_top = np.sqrt(top)
    d = top - a2
    is_top = d == 0.0
    low = ~is_top
    c_top = np.linalg.norm(c[:, is_top], axis=1)
    tiny_top = c_top <= 1e-18 * a_top
    c_low = c[:, low]
    s_low = ((axes[low] * c_low / d[low]) ** 2).sum(axis=1) if low.any() else np.zeros(len(c))
    degen = tiny_top & (s_low <= 1.0)
    out = np.empty(len(c))
    if degen.any():
        extra = (c_low[degen] ** 2 / d[low]).sum(axis=1) if low.any() else 0.0
        out[degen] = a_top * np.sqrt(1.0 + extra)
    active = ~degen
    if active.any():
        ca = np.abs(c[active]).copy()
        ca[tiny_top[active][:, None] & is_top] = 0.0
        ct = np.where(tiny_top[active], 0.0, c_top[active])
        s = np.maximum(a_top * ct, np.maximum((axes * ca - d).max(axis=1), 0.0))
        s_hi = np.linalg.norm(ca * axes, axis=1)
        nonzero = ca > 0.0
        for _ in range(12):
            gap = np.where(nonzero, s[:, None] + d, 1.0)
            r2 = np.where(nonzero, (axes * ca / gap) ** 2, 0.0)
            f = r2.sum(axis=1)
            fp_pos = (r2 / gap).sum(axis=1)
            s = np.clip(s + (f - np.sqrt(f)) / fp_pos, s, s_hi)
        gap = np.where(nonzero, s[:, None] + d, 1.0)
        out[active] = (top + s) * np.sqrt(np.where(nonzero, (ca / gap) ** 2, 0.0).sum(axis=1))
    return out


def _sphere_quadrature(axes, radius, n_dir=48):
    """Volume fraction of the ball of the given radius eroded by the ellipsoid, by quadrature.

    Along each direction e the centre of the cavity may lie at distance r < r_plus(e) from
    the centre of the particle, where the farthest point of the ellipsoid from r_plus e is
    exactly one radius away; the volume is the integral of r_plus^3 / 3 over directions.
    """
    axes = np.sort(axes)
    u, weights = _sphere_rule(n_dir)
    lo = np.zeros(len(u))
    hi = np.full(len(u), radius - axes[0])                      # the farthest point is at least r + a_min away
    for _ in range(46):                                         # bisection: the distance grows with r
        mid = 0.5 * (lo + hi)
        inside = _farthest_distance(axes, mid[:, None] * u) < radius
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    return float(weights @ lo**3) / radius**3


def sphere(axes, sizes):
    """K0 for a spherical cavity of diameter d.

    No orientation average is needed.  For Rp >= a_max^2 / a_min the polynomial of
    :func:`wide_pore` is exact.  Below that, for a spheroid (two equal semi-axes) the allowed
    region is a body of revolution whose meridian section is the eroded disc of the meridian
    ellipse; for a triaxial ellipsoid its volume is integrated over directions.
    """
    d = _sizes(sizes)
    a = np.sort(_axes(axes))
    lo, mid, hi = a
    radius = d / 2
    out = np.zeros(d.shape)
    wide = radius >= hi**2 / lo
    if wide.any():
        out[wide] = wide_pore("sphere", axes, d[wide])
    rest = ~wide & (radius > hi)
    prolate = mid - lo <= 1e-12 * hi                # two short axes equal: the symmetry axis is the long one
    oblate = hi - mid <= 1e-12 * hi
    if rest.any() and (prolate or oblate):
        r = radius[rest]
        x, y, dx, dy, weights = _boundary_arc(np.full_like(r, hi), np.full_like(r, lo), r)   # x along the long axis
        vol = 2 * np.pi * (weights * (y**2 * -dx if prolate else x**2 * dy)).sum(axis=1)
        out[rest] = vol / (4 * np.pi * r**3 / 3)
    elif rest.any():
        out[rest] = [_sphere_quadrature(a, r) for r in radius[rest]]
    return out if np.ndim(sizes) else out[0]


def partition(geometry: str, axes, sizes):
    """K0 of the ellipsoid in the named pore, by the best available route for each size."""
    functions = {"slit": slit, "channel": channel, "box": box, "cylinder": cylinder, "sphere": sphere}
    if geometry not in functions:
        raise ValueError(f"unknown geometry {geometry!r}")
    return functions[geometry](axes, sizes)
