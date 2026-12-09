"""CABS results against exact results, brute-force insertion and the published values."""
import numpy as np
import pytest

import cabs_partition as cp
from cabs_partition import geometry, theory
from cabs_partition.cli import main


# ------------------------------------------------------------------ building blocks
def test_chain_generator():
    rng = np.random.default_rng(0)
    chains = cp.generate_fjc(50, 4000, rng, bond_length=1.5)
    bonds = np.linalg.norm(np.diff(chains, axis=1), axis=2)
    assert np.allclose(bonds, 1.5)
    assert np.abs(chains.mean(axis=1)).max() < 1e-12                  # centre of mass at the origin
    rg2 = (chains**2).sum(axis=(1, 2)).mean() / 50
    assert rg2 == pytest.approx(cp.radius_of_gyration_fjc(50, 1.5) ** 2, rel=0.03)
    cosines = (np.diff(chains, axis=1)[:, 1:] * np.diff(chains, axis=1)[:, :-1]).sum(axis=2) / 1.5**2
    assert abs(cosines.mean()) < 0.01                                 # successive bonds are uncorrelated
    with pytest.raises(ValueError):
        cp.generate_fjc(1, 10, rng)
    with pytest.raises(ValueError):
        cp.generate_fjc(5, 0, rng)
    with pytest.raises(ValueError):
        cp.generate_fjc(5, 2, rng, bond_length=-1.0)
    with pytest.raises(ValueError):
        cp.radius_of_gyration_fjc(1)
    with pytest.raises(ValueError):
        cp.radius_of_gyration_fjc(10, bond_length=0.0)


def test_random_frames_are_rotations_and_isotropic():
    frames = cp.random_frames((20000,), np.random.default_rng(1))
    assert np.allclose(frames @ np.swapaxes(frames, -1, -2), np.eye(3), atol=1e-12)
    assert np.allclose(np.linalg.det(frames), 1.0)
    assert np.abs(frames.mean(axis=0)).max() < 0.02
    second_moment = np.einsum("nai,naj->aij", frames, frames) / len(frames)
    assert np.allclose(second_moment, np.eye(3) / 3, atol=0.01)


def test_convex_hull_reduction_changes_nothing():
    rng = np.random.default_rng(2)
    chains = cp.generate_fjc(200, 30, rng)
    reduced = cp.hull_points(chains)
    assert reduced.shape[1] < 100
    frames = cp.random_frames((30, 2), rng)
    sizes = np.linspace(6.0, 40.0, 12)
    full = np.einsum("moac,mkc->moak", frames, chains)
    hull = np.einsum("moac,mkc->moak", frames, reduced)
    assert np.allclose(geometry.spans(full), geometry.spans(hull), atol=1e-12)
    for kernel in (geometry.cylinder, geometry.sphere):
        assert np.allclose(kernel(full, sizes), kernel(hull, sizes), atol=1e-12)
    assert cp.hull_points(chains[:, :20]).shape[1] == 20                      # short chains are left alone


def test_kernels_for_a_single_point():
    """A molecule that is a single point fits everywhere: every kernel returns exactly 1."""
    proj = np.zeros((1, 1, 3, 1))
    sizes = np.array([0.5, 2.0])
    span = geometry.spans(proj)
    assert np.allclose(geometry.slit(span, sizes), 1) and np.allclose(geometry.channel(span, sizes), 1)
    assert np.allclose(geometry.box(span, sizes), 1)
    assert np.allclose(geometry.cylinder(proj, sizes), 1) and np.allclose(geometry.sphere(proj, sizes), 1)


# ------------------------------------------------------------------ exact results
@pytest.fixture(scope="module")
def rod_result():
    sizes = np.array([0.5, 0.8, 1.0, 1.25, 2.0, 4.0, 10.0])        # in units of the rod length
    return cp.partition_coefficients(2, sizes, n_conformations=200_000, n_orientations=1, seed=11)


@pytest.mark.parametrize("name", cp.GEOMETRIES)
def test_rigid_rod_against_exact_result(rod_result, name):
    exact = theory.rod(name, 1.0 / rod_result.sizes)
    deviation = np.abs(rod_result.K[name] - exact)
    assert np.all(deviation < 5 * rod_result.K_err[name] + 2e-4)
    assert np.all(deviation < 2e-3)


def test_rod_size_parameters(rod_result):
    assert rod_result.Rs == pytest.approx(0.25, abs=5 * rod_result.Rs_err + 1e-4)     # Rs = L/4
    assert rod_result.Rg == pytest.approx(0.5) and rod_result.Rg_exact == pytest.approx(0.5)
    assert rod_result.C2 == pytest.approx(0.0, abs=1e-12)                             # C2 = 0 for a thin rod
    # the span of a rod is uniformly distributed between 0 and L (2008 paper, eq. 32)
    coarse = rod_result.span_pdf.reshape(40, -1).mean(axis=1)                         # 40 bins of width L/40
    assert np.allclose(coarse, 1.0, atol=0.04)


def _insert(n_beads, d, name, n_trials, rng):
    """Brute force: put randomly oriented chains at random positions in the pore and count the fits."""
    chains = cp.generate_fjc(n_beads, n_trials, rng)
    rotated = np.einsum("mac,mkc->mka", cp.random_frames(n_trials, rng), chains)
    if name in ("slit", "channel", "box"):
        dims = {"slit": 1, "channel": 2, "box": 3}[name]
        shifted = rotated[:, :, :dims] + rng.uniform(0, d, (n_trials, 1, dims))
        return ((shifted > 0) & (shifted < d)).all(axis=(1, 2)).mean()
    radius = d / 2
    if name == "cylinder":
        r, phi = radius * np.sqrt(rng.uniform(size=n_trials)), rng.uniform(0, 2 * np.pi, n_trials)
        shifted = rotated[:, :, :2] + np.stack([r * np.cos(phi), r * np.sin(phi)], axis=1)[:, None, :]
    else:
        direction = rng.standard_normal((n_trials, 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        shifted = rotated + (direction * (radius * rng.uniform(size=n_trials) ** (1 / 3))[:, None])[:, None, :]
    return ((shifted**2).sum(axis=2) < radius**2).all(axis=1).mean()


@pytest.mark.parametrize("n_beads, sizes", [(5, (2.0, 5.0)), (40, (8.0, 20.0))])
def test_against_brute_force_insertion(n_beads, sizes):
    """n_beads = 40 goes through the convex-hull reduction, n_beads = 5 does not."""
    result = cp.partition_coefficients(n_beads, sizes, n_conformations=30_000, seed=3)
    rng = np.random.default_rng(4)
    n_trials = 150_000
    for name in cp.GEOMETRIES:
        for i, d in enumerate(sizes):
            direct = _insert(n_beads, d, name, n_trials, rng)
            sigma = np.hypot(np.sqrt(direct * (1 - direct) / n_trials), result.K_err[name][i])
            assert abs(result.K[name][i] - direct) < 5 * sigma + 1e-4, (name, d)


def test_slit_is_exactly_linear_once_every_conformation_fits():
    """For d above the contour length, K0 = 1 - 2 Rs / d holds identically (2008 paper, eq. 29)."""
    result = cp.partition_coefficients(10, [9.0, 12.0, 50.0], ["slit"], n_conformations=5000, seed=5)
    assert np.allclose(result.K["slit"], 1 - 2 * result.Rs / result.sizes, atol=1e-12)
    assert np.allclose(result.K["slit"], theory.wide_pore("slit", result.Rs_over_d), atol=1e-12)


def test_aspect_ratio_limits():
    sizes = [3.0, 6.0]
    kwargs = dict(n_conformations=4000, seed=6)
    square = cp.partition_coefficients(12, sizes, ["slit", "channel"], **kwargs)
    wide_channel = cp.partition_coefficients(12, sizes, ["channel"], aspect=(1e12, 1.0), **kwargs)
    flat_box = cp.partition_coefficients(12, sizes, ["box"], aspect=(1e12, 1e12), **kwargs)
    long_box = cp.partition_coefficients(12, sizes, ["box"], aspect=(1.0, 1e12), **kwargs)
    assert np.allclose(wide_channel.K["channel"], square.K["slit"], atol=1e-9)
    assert np.allclose(flat_box.K["box"], square.K["slit"], atol=1e-9)
    assert np.allclose(long_box.K["box"], square.K["channel"], atol=1e-9)


# ------------------------------------------------------------------ published values
@pytest.mark.parametrize("n_beads, published", [(15, 0.919), (40, 1.005), (93, 1.049)])
def test_rs_over_rg_against_table_4_of_the_2010_paper(n_beads, published):
    result = cp.partition_coefficients(n_beads, [1.0], ["slit"], n_conformations=40_000, n_orientations=4, seed=n_beads)
    assert result.Rs_over_Rg == pytest.approx(published, abs=5 * result.Rs_over_Rg_err + 1.5e-3)


@pytest.fixture(scope="module")
def long_chain():
    n_beads = 400
    rs = theory.rs_fjc_fit(n_beads)
    return cp.partition_coefficients(n_beads, rs / np.array([0.025, 0.05, 0.1, 0.2]),
                                     n_conformations=30_000, n_orientations=2, seed=8)


def test_long_chain_size_parameters(long_chain):
    assert long_chain.Rs == pytest.approx(theory.rs_fjc_fit(400), rel=0.01)            # 2008 paper, eq. (50)
    assert long_chain.Rg == pytest.approx(long_chain.Rg_exact, rel=0.01)               # 2008 paper, eq. (48)
    assert 1.05 < long_chain.Rs_over_Rg < theory.rs_ideal(1.0)                         # below 2/sqrt(pi) for finite N
    assert long_chain.C2 == pytest.approx(theory.C2_IDEAL, abs=0.03)


def test_universal_wide_pore_behaviour(long_chain):
    """K0 as a function of Rs/d follows the universal curves for wide pores."""
    y = long_chain.Rs_over_d
    assert np.allclose(long_chain.K["slit"][:3], 1 - 2 * y[:3], atol=5e-4)             # eq. (29) of 2008
    lam = 2 * y[:2]                                                                    # Rs / Rp
    assert np.allclose(long_chain.K["cylinder"][:2], 1 - 2 * lam + long_chain.C2 * lam**2, atol=1.5e-3)   # eq. (22) of 2010
    assert np.allclose(long_chain.K["channel"][:2], (1 - 2 * y[:2]) ** 2, atol=3e-3)   # eq. (52) of 2008
    assert np.allclose(long_chain.K["box"][:2], (1 - 2 * y[:2]) ** 3, atol=5e-3)       # eq. (53) of 2008


def test_long_chain_approaches_casassa(long_chain):
    """A chain of 400 beads lies a few per cent above the long-chain limit at equal Rg/d (2008 paper, Fig. 6)."""
    x = long_chain.Rg_over_d
    order = [long_chain.K[name][-1] for name in ("slit", "channel", "cylinder", "box", "sphere")]
    assert order == sorted(order, reverse=True)                                        # 2008 paper, Fig. 5
    for name in cp.GEOMETRIES:
        ratio = long_chain.K[name] / theory.casassa(name, x)
        assert np.all(ratio > 0.999) and np.all(ratio < 1.12)
    assert np.allclose(long_chain.K["channel"], long_chain.K["slit"] ** 2, rtol=0.03)  # eq. (51) of 2008


def test_span_distribution_of_a_long_chain(long_chain):
    centres = 0.5 * (long_chain.span_edges[1:] + long_chain.span_edges[:-1])
    # compare in the reduced variable X / Rs, where finite-N effects largely cancel
    reduced_pdf = long_chain.span_pdf * long_chain.Rs
    ideal = theory.span_pdf_ideal(centres / long_chain.Rs, np.sqrt(np.pi) / 2)          # Rs = 1 means Rg = sqrt(pi)/2
    assert np.abs(reduced_pdf - ideal).max() < 0.06                                    # the peak height is about 0.77
    assert np.trapezoid(long_chain.span_pdf, centres) == pytest.approx(1.0, abs=0.01)


# ------------------------------------------------------------------ interface
def test_reproducible_and_independent_of_workers():
    kwargs = dict(n_conformations=2000, seed=42)
    a = cp.partition_coefficients(20, [4.0, 8.0], **kwargs)
    b = cp.partition_coefficients(20, [4.0, 8.0], workers=2, **kwargs)
    c = cp.partition_coefficients(20, [4.0, 8.0], n_conformations=2000, seed=43)
    for name in cp.GEOMETRIES:
        assert np.array_equal(a.K[name], b.K[name])
        assert not np.array_equal(a.K[name], c.K[name])


def test_same_seed_gives_same_conformations_whatever_the_sizes():
    """Chains and orientations come from separate streams, so the size list does not disturb them."""
    one = cp.partition_coefficients(100, [10.0], n_conformations=600, seed=5)
    many = cp.partition_coefficients(100, np.linspace(5.0, 30.0, 401), ["slit", "sphere"], n_conformations=600, seed=5)
    index = np.argmin(np.abs(many.sizes - 10.0))
    assert many.sizes[index] == 10.0
    assert one.K["slit"][0] == pytest.approx(many.K["slit"][index], rel=1e-12)
    assert one.K["sphere"][0] == pytest.approx(many.K["sphere"][index], rel=1e-12)
    assert one.Rs == pytest.approx(many.Rs, rel=1e-12) and one.seed == many.seed == 5


def test_repeated_geometry_is_counted_once():
    once = cp.partition_coefficients(10, [6.0], "slit", n_conformations=500, seed=1)
    twice = cp.partition_coefficients(10, [6.0], ["slit", "slit"], n_conformations=500, seed=1)
    assert np.array_equal(once.K["slit"], twice.K["slit"]) and twice.n_fits["slit"][0] <= 500


def test_central_values_do_not_depend_on_the_number_of_blocks():
    few = cp.partition_coefficients(10, [3.0], ["slit"], n_conformations=2000, n_blocks=2, seed=3)
    many = cp.partition_coefficients(10, [3.0], ["slit"], n_conformations=2000, n_blocks=1000, seed=4)
    assert many.Rg == pytest.approx(many.Rg_exact, rel=0.03)            # no bias from tiny blocks
    assert many.Rs_over_Rg == pytest.approx(few.Rs_over_Rg, rel=0.03)


def test_seed_is_recorded_when_none_is_given():
    first = cp.partition_coefficients(5, [3.0], ["slit"], n_conformations=200)
    again = cp.partition_coefficients(5, [3.0], ["slit"], n_conformations=200, seed=first.seed)
    assert np.array_equal(first.K["slit"], again.K["slit"])


def test_bond_length_only_sets_the_length_scale():
    a = cp.partition_coefficients(30, [5.0, 10.0], n_conformations=2000, seed=9)
    b = cp.partition_coefficients(30, [15.0, 30.0], n_conformations=2000, seed=9, bond_length=3.0)
    for name in cp.GEOMETRIES:
        assert np.allclose(a.K[name], b.K[name], atol=1e-10)
    assert b.Rs == pytest.approx(3 * a.Rs) and b.Rg_exact == pytest.approx(3 * a.Rg_exact)


def test_unresolved_sizes_are_flagged():
    result = cp.partition_coefficients(200, [0.5, 200.0], ["sphere"], n_conformations=200, seed=10)
    assert result.K["sphere"][0] == 0.0 and not result.resolved["sphere"][0]
    assert result.resolved["sphere"][1] and result.K["sphere"][1] > 0.5


def test_invalid_input():
    with pytest.raises(ValueError):
        cp.partition_coefficients(1, [1.0])
    with pytest.raises(ValueError):
        cp.partition_coefficients(10, [1.0, -2.0])
    with pytest.raises(ValueError):
        cp.partition_coefficients(10, [1.0], ["triangle"])
    with pytest.raises(ValueError):
        cp.partition_coefficients(10, [1.0], n_blocks=1)
    for bad in (dict(sizes=[]), dict(sizes=[np.nan]), dict(sizes=[np.inf]), dict(sizes=[1e200]),
                dict(aspect=(-2.0, 1.0)), dict(aspect=(1.0, 1.0, 1.0)), dict(aspect=2.0), dict(bond_length=0.0),
                dict(n_conformations=0), dict(n_orientations=0), dict(workers=0), dict(n_beads=2.5),
                dict(min_fits=0), dict(geometries=[])):
        arguments = dict(n_beads=10, sizes=[1.0])
        arguments.update(bad)
        with pytest.raises(ValueError):
            cp.partition_coefficients(**arguments)


def test_command_line(tmp_path, capsys):
    out = tmp_path / "k0.csv"
    assert main(["-N", "20", "--rg-over-d", "0.1", "0.5", "--points", "4", "-n", "2000", "--seed", "1",
                 "-g", "slit", "cylinder", "-o", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "K_slit" in printed and "K_cylinder" in printed and "K_box" not in printed
    table = np.genfromtxt(out, delimiter=",", names=True, skip_header=5)
    assert len(table) == 4 and np.all(np.diff(table["K_slit"]) < 0)
    assert np.allclose(table["Rg_over_d"], np.linspace(0.1, 0.5, 4))
    assert np.all(table["fits_slit"] > 0) and np.all(table["err_cylinder"] > 0)
    text = out.read_bytes()
    assert text.count(b"#") == 5 and b"\r" not in text and b"seed = 1" in text
    # repeated -g options accumulate; errors are printed on request
    assert main(["-N", "5", "-d", "3", "-n", "200", "-g", "slit", "-g", "box", "--errors"]) == 0
    printed = capsys.readouterr().out
    assert "K_slit" in printed and "K_box" in printed and "err_box" in printed and "K_sphere" not in printed


@pytest.mark.parametrize("arguments", [
    ["-N", "1", "-d", "3"], ["-N", "5", "-d", "-3"], ["-N", "5", "-d", "3", "-n", "0"],
    ["-N", "5", "-d", "3", "-n", "nan"], ["-N", "5", "-d", "3", "-n", "inf"],
    ["-N", "5", "-d", "3", "--blocks", "1"], ["-N", "5", "-d", "3", "--aspect", "0", "1"],
    ["-N", "5", "--rg-over-d", "0.5", "0.1"], ["-N", "5", "--rg-over-d", "0.1", "0.5", "--points", "1"],
    ["-N", "5", "-d", "3", "-o", "/nonexistent-folder/k0.csv"],
])
def test_command_line_rejects_bad_input_without_a_traceback(arguments, capsys):
    with pytest.raises(SystemExit) as stop:
        main(arguments)
    assert stop.value.code == 2 and "error:" in capsys.readouterr().err
