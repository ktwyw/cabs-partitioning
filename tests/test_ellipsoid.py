"""Hard ellipsoids: closed forms, the eroded-disc area, limits, and CABS for a rigid body."""
import numpy as np
import pytest
from scipy import special

import cabs_partition as cp
from cabs_partition import ellipsoid as el
from cabs_partition import theory

GEOMETRIES = ("slit", "channel", "box", "cylinder", "sphere")


def test_size_parameters_in_known_cases():
    assert el.steric_radius((2, 2, 2)) == pytest.approx(2.0)
    assert el.surface_area((2, 2, 2)) == pytest.approx(16 * np.pi)
    assert el.roundness((2, 2, 2)) == pytest.approx(1.0)
    a, c = 1.0, 3.0                                             # prolate spheroid, closed form
    e = np.sqrt(c**2 - a**2)
    assert el.steric_radius((a, a, c)) == pytest.approx(c / 2 + a**2 / (2 * e) * np.arcsinh(e / a))
    assert el.steric_radius((1, 1, 1e-9)) == pytest.approx(np.pi / 4)           # flat disc: Rs = pi R / 4
    assert el.roundness((1, 1, 1e-9)) == pytest.approx(8 / np.pi**2, abs=1e-6)
    assert el.steric_radius((1e-9, 1e-9, 2.0)) == pytest.approx(1.0)            # needle of length 4: Rs = L / 4
    assert el.roundness((1e-6, 1e-6, 2.0)) < 1e-5
    assert el.steric_radius((1, 2, 3.5)) == el.steric_radius((3.5, 1, 2))       # order of the axes is irrelevant
    u = cp.random_frames(200_000, np.random.default_rng(0))[:, 0]
    assert el.support((1, 2, 3.5), u).mean() == pytest.approx(el.steric_radius((1, 2, 3.5)), rel=3e-3)
    with pytest.raises(ValueError):
        el.steric_radius((1, 2))
    with pytest.raises(ValueError):
        el.partition("triangle", (1, 1, 1), 3.0)


@pytest.mark.parametrize("p, q, radius", [(2, 1, 2.5), (2, 1, 3.5), (2, 1, 4.0), (2, 1, 6.0), (3, 0.5, 4.0), (1, 1, 2.0)])
def test_eroded_disc_area_against_a_grid(p, q, radius):
    g = np.linspace(-radius, radius, 501)
    gx, gy = np.meshgrid(g, g)
    farthest = np.zeros_like(gx)
    for t in np.linspace(0, 2 * np.pi, 181):
        farthest = np.maximum(farthest, np.hypot(gx - p * np.cos(t), gy - q * np.sin(t)))
    on_grid = (farthest < radius).sum() * (g[1] - g[0]) ** 2
    assert float(el.eroded_disc_area(p, q, radius)) == pytest.approx(on_grid, abs=0.02 * radius)


def test_eroded_disc_area_limits():
    assert float(el.eroded_disc_area(2, 1, 1.99)) == 0.0                         # the disc cannot cover the ellipse
    assert float(el.eroded_disc_area(2, 1, 2.0)) == pytest.approx(0.0, abs=1e-12)
    perimeter = 4 * 2 * special.ellipe(1 - 0.25)
    for radius in (4.0, 9.0):                                                    # radius >= p^2/q: the polynomial
        assert float(el.eroded_disc_area(2, 1, radius)) == pytest.approx(np.pi * radius**2 - radius * perimeter + 2 * np.pi)
    # continuous where the corners disappear, radius = p^2 / q = 4
    for radius in (4 - 1e-6, 3.99):                                              # and very nearly so just below it
        smooth = np.pi * radius**2 - radius * perimeter + 2 * np.pi
        assert float(el.eroded_disc_area(2, 1, radius)) == pytest.approx(smooth, abs=1e-8)
    assert float(el.eroded_disc_area(2, 1, 3.0)) > np.pi * 9 - 3 * perimeter + 2 * np.pi + 1e-3   # well below: larger
    assert float(el.eroded_disc_area(1.5, 1.5, 4.0)) == pytest.approx(np.pi * 2.5**2)   # a circle inside a circle
    assert np.ndim(el.eroded_disc_area(2.0, 1.0, 3.0)) == 0
    assert el.eroded_disc_area(1.0, 2.0, 3.0) == pytest.approx(el.eroded_disc_area(2.0, 1.0, 3.0), rel=0, abs=1e-14)
    arr = el.eroded_disc_area([1.0, 2.0], [2.0, 1.0], [3.0, 3.0])
    assert arr.shape == (2,) and arr[0] == pytest.approx(arr[1], rel=0, abs=1e-14)
    for bad in ((0.0, 1.0, 2.0), (1.0, -1.0, 2.0), (2.0, 1.0, -0.1), (np.nan, 1.0, 2.0), (2.0, 1.0, np.inf)):
        with pytest.raises(ValueError):
            el.eroded_disc_area(*bad)
    for bad_sizes in ([], [0.0], [-1.0], [np.nan], [np.inf]):
        with pytest.raises(ValueError):
            el.slit((1, 2, 3), bad_sizes)
    with pytest.raises(ValueError):
        el.slit((1, 2, 3), 5.0, n=1)
    with pytest.raises(ValueError):
        el.channel((1, 2, 3), 5.0, n=1)


def test_farthest_distance_on_hyperplanes_and_spheroids():
    tri = np.array([1.0, 2.0, 3.5])
    pts_tri = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.4, 0.7, 0.0], [20.0, 0.0, 0.0],
                        [0.1, 0.2, 1e-15], [0.1, 0.2, 1e-155], [0.1, 0.2, 1e-300]])
    got = el._farthest_distance(tri, pts_tri)
    assert np.isfinite(got).all()
    assert got[0] == pytest.approx(3.5, abs=1e-14)
    assert got[1] == pytest.approx(3.5 * np.sqrt(1 + 0.1**2 / (3.5**2 - 1.0**2)), abs=1e-13)
    assert got[2] == pytest.approx(3.5 * np.sqrt(1 + 0.4**2 / (3.5**2 - 1.0**2) + 0.7**2 / (3.5**2 - 2.0**2)), abs=1e-13)
    assert got[3] == pytest.approx(21.0, abs=1e-12)
    assert got[5] == pytest.approx(got[6], abs=1e-14)
    for oblate in (np.array([2.0, 2.0, 0.5]), np.array([2.0, 2.0 - 1e-13, 0.5])):
        mesh = cp.ellipsoid_points(oblate, 40_000)
        centres = np.array([[0.0, 1.5, 0.1], [1.5, 0.0, 0.1], [0.0, 0.0, 0.1], [0.0, 0.0, 0.0]])
        approx = np.linalg.norm(mesh[None, :, :] - centres[:, None, :], axis=2).max(axis=1)
        exact = el._farthest_distance(oblate, centres)
        assert np.isfinite(exact).all() and np.allclose(exact, approx, atol=2e-4)
    sph = el._farthest_distance(np.array([1.5, 1.5, 1.5]), np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]]))
    assert np.allclose(sph, [1.5, 6.5], atol=1e-14)


@pytest.mark.parametrize("name", GEOMETRIES)
def test_sphere_is_recovered(name):
    d = np.array([2.5, 4.0, 10.0])
    assert np.allclose(el.partition(name, (1, 1, 1), d), theory.hard_sphere(name, 1 / d), atol=2e-6)
    assert np.allclose(el.wide_pore(name, (1, 1, 1), d), theory.hard_sphere(name, 1 / d), atol=1e-9)


SHAPES = [(1, 1, 3), (2, 2, 0.5), (1, 2, 3.5)]


@pytest.mark.parametrize("axes", SHAPES)
def test_wide_pore_polynomials_against_independent_routes(axes):
    """Inside their range of exactness the polynomials must equal results obtained another way."""
    lo, _, hi = np.sort(axes)
    rng = np.random.default_rng(1)
    frames = cp.random_frames(400_000, rng)
    h = el.support(axes, frames)                                # widths along random orthonormal triads
    m2, m3 = el.second_moments(axes)
    assert m2 == pytest.approx((h[:, 0] * h[:, 1]).mean(), rel=2e-3)        # M2 and M3 by Monte Carlo
    assert m3 == pytest.approx(h.prod(axis=1).mean(), rel=3e-3)
    d = 2 * hi * np.array([1.0, 2.0])
    for name, dims in (("slit", 1), ("channel", 2), ("box", 3)):
        monte_carlo = np.array([np.maximum(1 - 2 * h[:, :dims] / size, 0).prod(axis=1).mean() for size in d])
        assert np.allclose(el.wide_pore(name, axes, d), monte_carlo, atol=2e-3), name
    # cylinder: average of the eroded-disc area over directions (Cauchy's formulas) against the polynomial
    d = 2 * hi**2 / lo * np.array([1.0, 1.7])
    assert np.allclose(el._cylinder_quadrature(axes, d, 96), el.wide_pore("cylinder", axes, d), rtol=0, atol=1e-12)
    # sphere: volume by quadrature over directions with the farthest-point condition against the polynomial
    for size in d:
        assert el._sphere_quadrature(np.array(axes, float), size / 2) == pytest.approx(el.wide_pore("sphere", axes, size), abs=1e-9)
    # just below the range the polynomial is no longer exact, but the error starts from zero
    for name in ("cylinder", "sphere"):
        difference = el.partition(name, axes, 0.6 * d[0]) - el.wide_pore(name, axes, 0.6 * d[0])
        assert 1e-6 < abs(difference) < 5e-3


@pytest.mark.parametrize("axes", SHAPES)
def test_narrow_slit_channel_and_box_against_monte_carlo(axes):
    limits = el.smallest_pore(axes)
    h = el.support(axes, cp.random_frames(400_000, np.random.default_rng(2)))
    for name, dims in (("slit", 1), ("channel", 2), ("box", 3)):
        for size in (1.3 * limits[name], 1.8 * limits[name]):
            fractions = np.maximum(1 - 2 * h[:, :dims] / size, 0).prod(axis=1)
            error = fractions.std() / np.sqrt(len(fractions))
            assert abs(el.partition(name, axes, size) - fractions.mean()) < 5 * error + 1e-5, (name, size)


def test_sphere_three_routes_agree():
    """Body of revolution, quadrature over directions, and (in range) the polynomial."""
    for axes in ((1, 1, 3), (2, 2, 0.5)):                       # prolate and oblate, both with corners
        lo, _, hi = np.sort(axes)
        for radius in (1.1 * hi, 2.0 * hi, 0.8 * hi**2 / lo):
            assert el.sphere(axes, 2 * radius) == pytest.approx(el._sphere_quadrature(np.array(axes, float), radius), abs=2e-9)
    # triaxial ellipsoid below the polynomial range: values from an independent quadrature (referee's code)
    reference = {17.5: 0.372500, 11.375: 0.159591, 9.0: 0.055277, 7.7: 0.009541, 7.35: 0.002645}
    for d, value in reference.items():
        assert el.sphere((1, 2, 3.5), d) == pytest.approx(value, abs=2e-6)
    # and by brute force: random centres in the cavity, farthest of 2000 surface points
    rng = np.random.default_rng(3)
    surface = cp.ellipsoid_points((1, 2, 3.5), 2000)
    direction = rng.standard_normal((40_000, 3))
    centres = direction / np.linalg.norm(direction, axis=1, keepdims=True) * (4.5 * rng.uniform(size=40_000) ** (1 / 3))[:, None]
    farthest = np.sqrt(((surface[None, :, :] - centres[:, None, :]) ** 2).sum(axis=2).max(axis=1))
    hits = (farthest < 4.5).mean()
    assert el.sphere((1, 2, 3.5), 9.0) == pytest.approx(hits, abs=5 * np.sqrt(hits / 40_000) + 3e-4)


@pytest.mark.parametrize("name", GEOMETRIES)
def test_results_do_not_depend_on_the_unit_of_length(name):
    axes = np.array([1.0, 2.0, 3.0])
    d = np.array([5.0, 8.0, 30.0])
    for scale in (1e-9, 1e-7, 1e3):
        assert np.allclose(el.partition(name, scale * axes, scale * d), el.partition(name, axes, d), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("axes", [(1, 1, 3), (2, 2, 0.5), (1, 2, 3.5)])
def test_smallest_pore(axes):
    limits = el.smallest_pore(axes)
    for name in GEOMETRIES:
        assert el.partition(name, axes, 0.999 * limits[name]) == pytest.approx(0.0, abs=1e-9)
        assert el.partition(name, axes, 1.08 * limits[name]) > 0
    assert limits["slit"] <= limits["channel"] < limits["box"] and limits["cylinder"] <= limits["sphere"]


@pytest.mark.parametrize("name", GEOMETRIES)
def test_needle_limit_is_the_rod(name):
    """A very thin prolate spheroid of length 2c behaves as a rod of length L = 2c."""
    d = np.array([1.2, 2.5, 5.0])
    assert np.allclose(el.partition(name, (0.001, 0.001, 1.0), d), theory.rod(name, 2 / d), atol=1.5e-3)


def test_spheroids_in_a_cylinder_follow_the_published_order():
    """Supporting Information of the 2010 article, Fig. 4: at Rs/Rp = 0.4 the order from the top is
    c/a = 1, 1.5, 2, 0 (disc), 3, 5, rod; the disc can no longer enter at Rs/Rp = pi/4."""
    lam = 0.4
    values = []
    for ratio in (1.0, 1.5, 2.0, 1e-6, 3.0, 5.0):
        axes = (1.0, 1.0, ratio)
        values.append(el.cylinder(axes, 2 * el.steric_radius(axes) / lam))
    values.append(theory.rod("cylinder", 2 * lam))              # L = 4 Rs, d = 2 Rs / lam
    assert values == sorted(values, reverse=True)
    roundness = [el.roundness((1.0, 1.0, r)) for r in (1.0, 1.5, 2.0, 1e-6, 3.0, 5.0)]
    assert roundness == sorted(roundness, reverse=True)         # the same order as C2
    disc = (1.0, 1.0, 1e-6)
    assert el.smallest_pore(disc)["cylinder"] == pytest.approx(2.0)
    assert el.steric_radius(disc) / 1.0 == pytest.approx(np.pi / 4)


def test_spheroid_in_a_sphere_two_routes():
    """The body-of-revolution integral reproduces the polynomial where both apply."""
    for axes in ((1, 1, 3), (2, 2, 0.5)):
        lo, _, hi = np.sort(axes)
        radius = 1.3 * hi**2 / lo
        poly = el.wide_pore("sphere", axes, 2 * radius)
        x, y, dx, dy, weights = el._boundary_arc(np.array([hi]), np.array([lo]), np.array([radius]))
        if axes[0] == axes[1] and axes[2] > axes[0]:
            vol = 2 * np.pi * (weights * y**2 * -dx).sum()
        else:
            vol = 2 * np.pi * (weights * x**2 * dy).sum()
        assert vol / (4 * np.pi * radius**3 / 3) == pytest.approx(poly, abs=1e-10)


# ------------------------------------------------------------------ CABS for a rigid body
def test_rigid_body_cabs_against_ellipsoid_theory():
    axes = (1.0, 2.0, 3.5)
    rs = el.steric_radius(axes)
    d = 2 * rs / np.array([0.1, 0.3, 0.5, 0.8])                # 46, 15, 9.2, 5.8: from wide to below 2 a_max = 7
    result = cp.partition_coefficients_rigid(cp.ellipsoid_points(axes, 1500), d, n_orientations=2000, seed=2)
    assert result.Rs == pytest.approx(rs, rel=3e-3)
    assert result.C2 == pytest.approx(el.roundness(axes), abs=0.03)
    for name in GEOMETRIES:
        assert np.allclose(result.K[name], el.partition(name, axes, d), atol=5 * result.K_err[name] + 1.5e-3), name
    assert result.n_points == 1500 and result.seed == 2


def test_rigid_body_cabs_for_two_points_is_a_rod():
    points = np.array([[0.0, 0.0, -0.5], [0.0, 0.0, 0.5]])
    d = np.array([0.8, 1.25, 4.0])
    result = cp.partition_coefficients_rigid(points, d, n_orientations=60_000, seed=3)
    for name in GEOMETRIES:
        assert np.allclose(result.K[name], theory.rod(name, 1 / d), atol=5 * result.K_err[name] + 5e-4), name
    assert result.Rs == pytest.approx(0.25, abs=2e-3) and result.C2 == pytest.approx(0.0, abs=1e-12)


def test_rigid_body_interior_points_do_not_matter():
    rng = np.random.default_rng(4)
    shell = cp.ellipsoid_points((1, 1.5, 2), 300)
    filled = np.vstack([shell, 0.5 * shell[rng.permutation(300)[:200]], np.zeros((1, 3))])
    a = cp.partition_coefficients_rigid(shell, [4.0, 6.0], n_orientations=300, seed=5)
    b = cp.partition_coefficients_rigid(filled, [4.0, 6.0], n_orientations=300, seed=5)
    assert b.n_points == a.n_points == 300
    for name in GEOMETRIES:
        assert np.allclose(a.K[name], b.K[name], atol=2e-3)     # the reference point moves slightly, the average does not
    with pytest.raises(ValueError):
        cp.partition_coefficients_rigid(np.zeros((3, 2)), [1.0])


def test_rigid_body_single_point_cube_and_bad_inputs():
    point = cp.partition_coefficients_rigid(np.zeros((1, 3)), [0.5, 2.0], n_orientations=40, seed=7)
    assert point.Rs == 0.0 and point.Rs_err == 0.0 and point.C2 == 0.0 and point.C2_err == 0.0
    for name in GEOMETRIES:
        assert np.allclose(point.K[name], 1.0)
    cube = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])
    cube_res = cp.partition_coefficients_rigid(cube, [8.0], n_orientations=20_000, seed=8)
    assert cube_res.Rs == pytest.approx(1.5, abs=5 * cube_res.Rs_err + 1e-4)
    assert cube_res.C2 == pytest.approx(8 / (3 * np.pi), abs=5 * cube_res.C2_err + 1e-3)
    for bad_pts in (((1, 1, 1), 3), ((1, 1, np.inf), 100), ((1, -1, 1), 100)):
        with pytest.raises(ValueError):
            cp.ellipsoid_points(*bad_pts)
    for bad_kw in (dict(aspect=(-1.0, 1.0)), dict(aspect=(1.0, 1.0, 1.0)), dict(aspect=2.0),
                   dict(n_orientations=2.5), dict(n_blocks=1)):
        with pytest.raises(ValueError):
            cp.partition_coefficients_rigid(cube, [5.0], **bad_kw)
