"""The reference formulas are checked against each other and against known limits."""
import numpy as np
import pytest
from scipy import special

from cabs_partition import GEOMETRIES, theory


def test_bessel_zeros():
    assert np.abs(theory._bessel_j0_zeros(40) - special.jn_zeros(0, 40)).max() < 1e-12


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_casassa_limits_and_monotonic(geometry):
    x = np.linspace(0.0, 1.5, 301)
    K = theory.casassa(geometry, x)
    assert K[0] == 1.0
    assert np.all(np.diff(K) < 0) and np.all(K > 0)
    # the switches to the short-time forms leave no step
    for point in (1e-4, 0.05, 0.1):
        a, b = theory.casassa(geometry, [point * (1 - 1e-9), point * (1 + 1e-9)])
        assert abs(a - b) < 1e-8                            # the slope alone accounts for about 1e-9
    assert np.ndim(theory.casassa(geometry, 0.3)) == 0


def test_casassa_short_time_expansions():
    x = np.array([0.005, 0.02])
    t = 2 * x                                               # Rg / Rp
    assert np.abs(theory.casassa("slit", x) - (1 - 4 * x / np.sqrt(np.pi))).max() < 1e-12
    assert np.abs(theory.casassa("sphere", x) - (1 - 6 * t / np.sqrt(np.pi) + 3 * t**2)).max() < 1e-12
    # cylinder: 1 - 4t/sqrt(pi) + t^2 + t^3/(3 sqrt(pi)) + ...; the t^2 term is C2 lam^2 with C2 = pi/4
    remainder = theory.casassa("cylinder", x) - (1 - 4 * t / np.sqrt(np.pi) + t**2)
    assert np.allclose(remainder, t**3 / (3 * np.sqrt(np.pi)), rtol=0.05, atol=0)
    lam = theory.rs_ideal(1.0) * t                          # Rs / Rp for Rg = 1
    assert np.allclose(theory.wide_pore("cylinder", lam / 2), theory.casassa("cylinder", x), rtol=0, atol=2e-5)


def test_channel_and_box_are_powers_of_the_slit():
    x = np.linspace(0.05, 0.8, 7)
    assert np.allclose(theory.casassa("channel", x), theory.casassa("slit", x) ** 2)
    assert np.allclose(theory.casassa("box", x), theory.casassa("slit", x) ** 3)


def test_span_distribution_of_the_ideal_chain():
    rg = 1.7
    s = np.linspace(1e-3, 40 * rg, 200_001)
    pdf = theory.span_pdf_ideal(s, rg)
    assert abs(np.trapezoid(pdf, s) - 1) < 1e-9
    assert abs(np.trapezoid(pdf * s, s) - 2 * theory.rs_ideal(rg)) < 1e-8      # <X> = 2 Rs = 4 Rg / sqrt(pi)
    # the density is the derivative of the distribution function
    h = 1e-5
    slope = (theory.span_cdf_ideal(3.0 + h, rg) - theory.span_cdf_ideal(3.0 - h, rg)) / (2 * h)
    assert abs(slope - theory.span_pdf_ideal(3.0, rg)) < 1e-7
    # K0 + d dK0/dd = F(d), equation (40) of the 2008 paper
    d = 5.0
    k_minus, k_mid, k_plus = theory.casassa("slit", rg / np.array([d - h, d, d + h]))
    assert abs(k_mid + d * (k_plus - k_minus) / (2 * h) - theory.span_cdf_ideal(d, rg)) < 1e-8


def test_rod_closed_forms():
    assert theory.rod("slit", 0.5) == pytest.approx(0.75)
    assert theory.rod("slit", 2.0) == pytest.approx(0.25)                # (Rs/d)^-1 / 8 with Rs = L/4
    assert theory.rod("sphere", 1.0) == 0.0 and theory.rod("sphere", 0.0) == 1.0
    assert theory.rod("cylinder", 1e-3) == pytest.approx(1 - 1e-3, abs=1e-6)   # 1 - 2 lam, lam = L/(2d)
    assert theory.rod("channel", 1e-3) == pytest.approx(1 - 1e-3, abs=1e-6)
    assert theory.rod("box", 1e-3) == pytest.approx(1 - 1.5e-3, abs=1e-6)
    assert theory.rod("sphere", 1e-3) == pytest.approx(1 - 1.5e-3, abs=1e-6)
    # long rod in a channel: only rods nearly parallel to the axis fit, K -> (1 + 1/(6 q^2)) / (2 pi q^2)
    for q in (20.0, 50.0):
        assert theory.rod("channel", q) == pytest.approx((1 + 1 / (6 * q**2)) / (2 * np.pi * q**2), rel=1e-5)
    assert theory.rod("box", 1.8) == 0.0                    # longer than the space diagonal sqrt(3)
    # a very wide second wall turns the channel into a slit
    assert theory.rod("channel", 0.7, aspect=(1e9, 1.0)) == pytest.approx(theory.rod("slit", 0.7), abs=1e-6)


def test_hard_sphere_and_size_relations():
    assert theory.hard_sphere("cylinder", 0.25) == pytest.approx(0.25)
    assert theory.hard_sphere("sphere", 0.6) == 0.0
    assert theory.rs_ideal(1.0) == pytest.approx(2 / np.sqrt(np.pi))
    assert theory.rs_fjc_fit(1e8) / np.sqrt(1e8 / 6) == pytest.approx(2 / np.sqrt(np.pi), rel=2e-4)


def test_wide_pore_expansions_against_casassa():
    lam = 0.04                                              # Rs / Rp
    x = lam * np.sqrt(np.pi) / 4                            # the same pore in terms of Rg / d
    assert theory.wide_pore("sphere", lam / 2) == pytest.approx(theory.casassa("sphere", x), abs=1e-12)
    assert theory.wide_pore("cylinder", lam / 2) == pytest.approx(theory.casassa("cylinder", x), abs=2e-5)
    assert theory.wide_pore("sphere", 0.05, c2=1.0) == pytest.approx(theory.hard_sphere("sphere", 0.05), abs=2e-3)


def test_bad_arguments():
    for function in (theory.casassa, theory.rod, theory.wide_pore, theory.hard_sphere):
        with pytest.raises(ValueError):
            function("triangle", 0.1)
        for bad_x in (-0.1, np.nan, np.inf, [-0.1]):
            with pytest.raises(ValueError):
                function("slit", bad_x)
    for bad_aspect in ((-1.0, 1.0), (1.0, 0.0), (1.0, 1.0, 1.0), 2.0, (np.nan, 1.0)):
        with pytest.raises(ValueError):
            theory.rod("channel", 0.5, aspect=bad_aspect)
    for bad_rg in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            theory.rs_ideal(bad_rg)
    for bad_fit in ((1, 1.0), (10, 0.0), (10, -1.0), (np.nan, 1.0)):
        with pytest.raises(ValueError):
            theory.rs_fjc_fit(*bad_fit)
    for fn in (theory.span_cdf_ideal, theory.span_pdf_ideal):
        for bad_args in (([1.0], 0.0), ([1.0], -1.0), ([np.nan], 1.0), ([1.0], np.inf)):
            with pytest.raises(ValueError):
                fn(*bad_args)
    assert np.ndim(theory.hard_sphere("sphere", 0.1)) == 0 and np.ndim(theory.wide_pore("cylinder", 0.1)) == 0
    assert theory.span_pdf_ideal(0.0, 1.0) == 0.0 and np.array_equal(theory.span_cdf_ideal([0.0, -1.0], 1.0), [0, 0])
