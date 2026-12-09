"""Exact and limiting results used to validate the CABS calculations.

Throughout, ``x`` denotes a ratio of a molecular size to the pore size d, where
d is the slit width, the side of a square channel or cubic box, or the DIAMETER
of a cylinder or sphere.
"""
from __future__ import annotations

import numpy as np
from scipy import integrate, special

__all__ = [
    "casassa", "hard_sphere", "rod", "wide_pore",
    "rs_ideal", "rs_fjc_fit", "span_pdf_ideal", "span_cdf_ideal", "C2_IDEAL",
]

#: Roundness parameter of a long ideal chain, from the short-time expansion of
#: Casassa's result for a cylinder (the 2010 paper estimated 0.8 by fitting).
C2_IDEAL = np.pi / 4


# --------------------------------------------------------------------------------------
# Long ideal chains: Casassa's results
# --------------------------------------------------------------------------------------
def _bessel_j0_zeros(n: int) -> np.ndarray:
    """First n positive zeros of J0: McMahon's expansion refined by Newton's method."""
    a = (np.arange(1, n + 1) - 0.25) * np.pi
    beta = a + 1 / (8 * a) - 31 / (384 * a**3) + 3779 / (15360 * a**5)
    for _ in range(3):
        beta += special.j0(beta) / special.j1(beta)
    return beta


def _n_terms(x_min: float) -> int:
    return int(np.clip(np.ceil(4.0 / x_min), 60, 100_000))


def _series(x, term_sum):
    """Evaluate ``term_sum(x_chunk, n_terms)`` over x in chunks of bounded memory.

    The number of terms a point needs grows like 1/x, so the points are sorted
    and handled in groups with a similar need.
    """
    out = np.empty_like(x)
    order = np.argsort(x)
    start = 0
    while start < len(order):
        n = _n_terms(x[order[start]])
        stop = start + max(1, int(2e6 // n))
        chunk = order[start:stop]
        out[chunk] = term_sum(x[chunk], n)
        start = stop
    return out


def casassa(geometry: str, rg_over_d) -> np.ndarray:
    """Partition coefficient of a long ideal (random-walk) chain.

    ``rg_over_d`` is Rg / d.  Slit, cylinder and sphere are Casassa's series
    (E. F. Casassa, J. Polym. Sci., Part B: Polym. Lett. 5, 773 (1967)).  For the
    square channel and the cubic box the confinement acts independently in each
    direction, which gives K_slit**2 and K_slit**3 (2008 paper, eq. 51).

    For narrow strips of the argument the series is replaced by its short-time
    form: for the slit and the sphere this form is exact up to terms of order
    exp(-d^2 / (4 Rg^2)); for the cylinder it is used only below Rg/d = 1e-4.
    """
    x = np.atleast_1d(np.asarray(rg_over_d, dtype=float))
    if (x < 0).any() or not np.isfinite(x).all():
        raise ValueError("rg_over_d must be finite and not negative")
    out = np.ones_like(x)
    root_pi = np.sqrt(np.pi)
    if geometry in ("slit", "channel", "box"):
        small = x < 0.1
        out[small] = 1 - 4 * x[small] / root_pi

        def slit_sum(xc, n):
            odd = 2 * np.arange(n) + 1
            return (8 / np.pi**2) * (np.exp(-np.outer(xc**2, (odd * np.pi) ** 2)) / odd**2).sum(axis=1)

        if (~small).any():
            out[~small] = _series(x[~small], slit_sum)
        out = out ** {"slit": 1, "channel": 2, "box": 3}[geometry]
    elif geometry == "cylinder":
        t = 2 * x                                      # Rg / Rp
        small = x < 1e-4
        out[small] = 1 - 4 * t[small] / root_pi + t[small] ** 2 + t[small] ** 3 / (3 * root_pi)

        def cylinder_sum(xc, n):
            beta = _bessel_j0_zeros(n)
            return 4 * (np.exp(-np.outer((2 * xc) ** 2, beta**2)) / beta**2).sum(axis=1)

        if (~small).any():
            out[~small] = _series(x[~small], cylinder_sum)
    elif geometry == "sphere":
        t = 2 * x
        small = x < 0.05
        out[small] = 1 - 6 * t[small] / root_pi + 3 * t[small] ** 2

        def sphere_sum(xc, n):
            m = np.arange(1, n + 1)
            return (6 / np.pi**2) * (np.exp(-np.outer((2 * xc) ** 2, (m * np.pi) ** 2)) / m**2).sum(axis=1)

        if (~small).any():
            out[~small] = _series(x[~small], sphere_sum)
    else:
        raise ValueError(f"unknown geometry {geometry!r}")
    return out if np.ndim(rg_over_d) else out[0]


# --------------------------------------------------------------------------------------
# Rigid bodies
# --------------------------------------------------------------------------------------
def hard_sphere(geometry: str, radius_over_d) -> np.ndarray:
    """Partition coefficient of a hard sphere of the given radius (in units of d).

    With the radius set to Rs this is also the universal wide-pore behaviour of
    any molecule in a slit, a channel or a box (2008 paper, eqs. 29, 52, 53).
    """
    powers = {"slit": 1, "channel": 2, "cylinder": 2, "box": 3, "sphere": 3}
    if geometry not in powers:
        raise ValueError(f"unknown geometry {geometry!r}")
    x = np.asarray(radius_over_d, dtype=float)
    if (x < 0).any() or not np.isfinite(x).all():
        raise ValueError("radius_over_d must be finite and not negative")
    out = np.maximum(1 - 2 * x, 0.0) ** powers[geometry]
    return float(out) if np.ndim(radius_over_d) == 0 else out


def _lens_area(separation, radius):
    """Area common to two discs of equal radius whose centres are ``separation`` apart."""
    s = np.minimum(separation, 2 * radius)
    return 2 * radius**2 * np.arccos(s / (2 * radius)) - 0.5 * s * np.sqrt(4 * radius**2 - s**2)


def _rod_rectangular(q, widths, n=1200):
    """Orientation average of prod_i R(1 - q |u_i| / w_i) for a rod; two or three walls pairs.

    Midpoint rule in the polar angle theta (measured from the third axis, weight
    sin(theta)) and the azimuth, over one octant.  For the channel only directions
    with sin(theta) < sqrt(w_1^2 + w_2^2) / q contribute, and the grid is confined
    to that cap, so that long rods are resolved as well as short ones.
    """
    theta_max = np.pi / 2
    if len(widths) == 2:
        theta_max = np.arcsin(min(1.0, np.hypot(*widths) / q))
    theta = (np.arange(n) + 0.5) / n * theta_max
    phi = (np.arange(n) + 0.5) / n * (np.pi / 2)
    sin_theta = np.sin(theta)[:, None]
    u = (sin_theta * np.cos(phi), sin_theta * np.sin(phi), np.cos(theta)[:, None] * np.ones_like(phi))
    value = 1.0
    for component, width in zip(u, widths):
        value = value * np.maximum(1 - q * component / width, 0.0)
    # (1 / (pi/2)) * integral of sin(theta) d(theta) d(phi) over the octant
    return (value * sin_theta).mean() * theta_max


def rod(geometry: str, length_over_d, aspect=(1.0, 1.0)) -> np.ndarray:
    """Partition coefficient of a thin rigid rod of length L (a chain of two beads).

    ``length_over_d`` is L / d.  Note that Rs = L / 4 for a rod.

    slit      closed form (2008 paper, eq. 33)
    sphere    closed form: the centre of the rod must lie in the lens common to two
              spheres of diameter d whose centres are L apart
    cylinder  one-dimensional quadrature over the angle between rod and axis
    channel, box   two-dimensional quadrature over the orientation of the rod,
              accurate to about six digits (relative) for the channel; the box
              result is exactly zero for L/d above sqrt(1 + a1^2 + a2^2)
    """
    ratio = np.atleast_1d(np.asarray(length_over_d, dtype=float))
    if (ratio < 0).any() or not np.isfinite(ratio).all():
        raise ValueError("length_over_d must be finite and not negative")
    if geometry not in ("slit", "channel", "box", "cylinder", "sphere"):
        raise ValueError(f"unknown geometry {geometry!r}")
    try:
        if len(aspect) != 2:
            raise ValueError
        aspect = (float(aspect[0]), float(aspect[1]))
    except (TypeError, ValueError):
        raise ValueError("aspect must be a pair of numbers, for example (1.0, 1.0)") from None
    if not (np.isfinite(aspect).all() and min(aspect) > 0):
        raise ValueError("both aspect ratios must be positive and finite")
    out = np.empty_like(ratio)
    for i, q in enumerate(ratio):
        if q == 0:
            out[i] = 1.0
        elif geometry == "slit":
            out[i] = 1 - q / 2 if q <= 1 else 1 / (2 * q)
        elif geometry == "sphere":
            out[i] = (1 - q) ** 2 * (1 + q / 2) if q < 1 else 0.0
        elif geometry == "cylinder":
            # d = 1: radius 1/2; projected length q sin(theta); average over cos(theta) in [0, 1]
            def lens_fraction(c, q=q):
                return _lens_area(q * np.sqrt(1 - c * c), 0.5) / (np.pi * 0.25)

            breaks = [np.sqrt(1 - 1 / q**2)] if q > 1 else None
            out[i] = integrate.quad(lens_fraction, 0, 1, points=breaks, limit=200)[0]
        elif geometry == "channel":
            out[i] = _rod_rectangular(q, (1.0, float(aspect[0])))
        else:
            widths = (1.0, float(aspect[0]), float(aspect[1]))
            out[i] = 0.0 if q >= np.sqrt(sum(w * w for w in widths)) else _rod_rectangular(q, widths)
    return out if np.ndim(length_over_d) else out[0]


# --------------------------------------------------------------------------------------
# Wide pores and molecular size
# --------------------------------------------------------------------------------------
def wide_pore(geometry: str, rs_over_d, c2: float = C2_IDEAL) -> np.ndarray:
    """Leading behaviour of K0 for wide pores in terms of Rs / d.

    slit      1 - 2 Rs/d                        (2008 paper, eq. 29; exact while every conformation fits)
    channel   (1 - 2 Rs/d)**2,  box  (...)**3   (2008 paper, eqs. 52, 53; exact for a sphere, a good
                                                approximation for flexible chains)
    cylinder  1 - 2 lam + C2 lam**2,   lam = 2 Rs/d = Rs/Rp   (2010 paper, eq. 22)
    sphere    1 - 3 lam + 3 C2 lam**2  (the same expansion for a spherical cavity; with
              C2 = pi/4 it reproduces Casassa's result for the ideal chain, with
              C2 = 1 that of a hard sphere, up to the cubic term)
    """
    y = np.asarray(rs_over_d, dtype=float)
    if (y < 0).any() or not np.isfinite(y).all():
        raise ValueError("rs_over_d must be finite and not negative")
    if not np.isfinite(c2):
        raise ValueError("c2 must be finite")
    if geometry in ("slit", "channel", "box"):
        return hard_sphere(geometry, rs_over_d)
    lam = 2 * y
    if geometry == "cylinder":
        out = 1 - 2 * lam + c2 * lam**2
    elif geometry == "sphere":
        out = 1 - 3 * lam + 3 * c2 * lam**2
    else:
        raise ValueError(f"unknown geometry {geometry!r}")
    return float(out) if np.ndim(rs_over_d) == 0 else out


def rs_ideal(rg):
    """Steric exclusion radius of a long ideal chain, Rs = 2 Rg / sqrt(pi) (2008 paper, eq. 45)."""
    r = np.asarray(rg, dtype=float)
    if (r < 0).any() or not np.isfinite(r).all():
        raise ValueError("rg must be finite and not negative")
    out = 2 * r / np.sqrt(np.pi)
    return float(out) if np.ndim(rg) == 0 else out


def rs_fjc_fit(n_beads, bond_length: float = 1.0):
    """Empirical fit for the freely jointed chain, Rs/b = 0.4607 N^(1/2) (1 - 0.7329 N^(-1/2)).

    Equation (50) of the 2008 paper, a fit to simulations.  Against the present
    calculations it is low by 0.1 to 0.7 per cent for N between 15 and 5000.
    """
    n = np.asarray(n_beads, dtype=float)
    b = np.asarray(bond_length, dtype=float)
    if not np.isfinite(n).all() or (n < 2).any():
        raise ValueError("n_beads must be finite and at least 2")
    if not np.isfinite(b).all() or (b <= 0).any():
        raise ValueError("bond_length must be positive and finite")
    out = b * 0.4607 * np.sqrt(n) * (1 - 0.7329 / np.sqrt(n))
    return float(out) if np.ndim(n_beads) == 0 and np.ndim(bond_length) == 0 else out


def _span_terms(s, rg):
    """Points at which the series is needed: 0 < s and Rg/s >= 0.05 (beyond that F = 1 to rounding)."""
    rg = float(rg)
    if not (np.isfinite(rg) and rg > 0):
        raise ValueError("rg must be positive and finite")
    s = np.atleast_1d(np.asarray(s, dtype=float))
    if not np.isfinite(s).all():
        raise ValueError("span must be finite")
    with np.errstate(divide="ignore"):
        need = (s > 0) & (rg / np.where(s > 0, s, 1.0) >= 0.05)
    return s, need


def span_cdf_ideal(span, rg):
    """Probability that the span of a long ideal chain is below ``span`` (2008 paper, eq. 42)."""
    s, need = _span_terms(span, rg)
    out = np.where(s > 0, 1.0, 0.0)

    def total(xc, n):                                   # xc = Rg / s
        odd = 2 * np.arange(n) + 1
        q = xc**2
        return (8 / np.pi**2) * ((1 / odd**2 + 2 * np.pi**2 * q[:, None]) * np.exp(-np.outer(q, (odd * np.pi) ** 2))).sum(axis=1)

    if need.any():
        out[need] = _series(rg / s[need], total)
    return out if np.ndim(span) else out[0]


def span_pdf_ideal(span, rg):
    """Probability density of the span of a long ideal chain (2008 paper, eq. 43)."""
    s, need = _span_terms(span, rg)
    out = np.zeros_like(s)

    def total(xc, n):                                   # xc = Rg / s, so s = Rg / xc
        odd = 2 * np.arange(n) + 1
        q = xc**2
        sc = rg / xc
        pref = 32 * np.pi**2 * odd**2 * (q**2 / sc)[:, None] - 16 * (q / sc)[:, None]
        return (pref * np.exp(-np.outer(q, (odd * np.pi) ** 2))).sum(axis=1)

    if need.any():
        out[need] = _series(rg / s[need], total)
    return out if np.ndim(span) else out[0]
