"""Partition coefficients of a freely jointed chain by the CABS method.

CABS (confinement analysis from bulk structures) samples conformations of the
free chain once and obtains the equilibrium partition coefficient K0 for every
pore size from that one sample:

    Y. Wang, G. H. Peters, F. Y. Hansen, O. Hassager,
    J. Chem. Phys. 128, 124904 (2008)            slit, channel, box
    Y. Wang, I. Teraoka, F. Y. Hansen, G. H. Peters, O. Hassager,
    Macromolecules 43, 1651 (2010)               cylinder, sphere
"""
from __future__ import annotations

import csv
import operator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import geometry
from .chains import generate_fjc, hull_points, radius_of_gyration_fjc, random_frames

__all__ = ["PartitionResult", "partition_coefficients"]

_HIST_BINS = 400


@dataclass(eq=False)
class PartitionResult:
    """Outcome of :func:`partition_coefficients`.

    All lengths are in the unit of ``bond_length``.

    sizes            pore sizes d, as given
    K, K_err         dictionaries: geometry name -> K0 and its standard error, one entry per size
    n_fits           dictionaries: geometry name -> number of sampled conformations that fitted
    resolved         dictionaries: geometry name -> ``n_fits >= min_fits``.  Where this is False
                     the estimate, although unbiased, rests on too few events to be trusted.
    Rs, Rs_err       steric exclusion radius, half the mean span dimension
    Rg, Rg_err       sampled root-mean-square radius of gyration; ``Rg_exact`` is its exact value
    Rs_over_Rg       ratio of the two sampled values, in which much of the sampling noise cancels
    C2, C2_err       roundness parameter (2010 paper, eq. 23)
    span_edges, span_pdf   probability density of the span on bins with these edges.  The bins
                     cover 0 to min(N - 1, 4 sqrt(N)) bond lengths; the few spans beyond are left out.
    seed             the seed that reproduces the run (the entropy drawn if none was given)

    Central values are computed from all conformations together; the blocks serve
    only to estimate the standard errors.
    """
    n_beads: int
    bond_length: float
    sizes: np.ndarray
    K: dict
    K_err: dict
    resolved: dict
    n_fits: dict
    Rs: float
    Rs_err: float
    Rg: float
    Rg_err: float
    Rg_exact: float
    Rs_over_Rg: float
    Rs_over_Rg_err: float
    C2: float
    C2_err: float
    span_edges: np.ndarray
    span_pdf: np.ndarray
    n_conformations: int
    n_orientations: int
    n_blocks: int
    min_fits: int
    aspect: tuple
    seed: int

    @property
    def mean_span(self) -> float:
        """Mean span dimension, twice the steric exclusion radius Rs."""
        return 2.0 * self.Rs

    @property
    def Rs_over_d(self) -> np.ndarray:
        """Rs / d for each pore size, with the sampled Rs (d is the diameter for cylinder and sphere)."""
        return self.Rs / self.sizes

    @property
    def Rg_over_d(self) -> np.ndarray:
        """Rg / d for each pore size, with the exact Rg of the freely jointed chain."""
        return self.Rg_exact / self.sizes

    def table(self):
        """Header and rows of a table with one row per pore size."""
        header = ["d", "Rg_over_d", "Rs_over_d"]
        columns = [self.sizes, self.Rg_over_d, self.Rs_over_d]
        for name in self.K:
            header += [f"K_{name}", f"err_{name}", f"fits_{name}"]
            columns += [self.K[name], self.K_err[name], self.n_fits[name]]
        return header, np.column_stack(columns)

    def save_csv(self, path) -> None:
        """Write :meth:`table` to a CSV file, preceded by five comment lines with the run parameters."""
        header, rows = self.table()
        with open(path, "w", newline="", encoding="utf-8") as handle:
            handle.write("# CABS partition coefficients of a freely jointed chain\n")
            handle.write(f"# n_beads = {self.n_beads}, bond_length = {self.bond_length}, aspect = {self.aspect}\n")
            handle.write(f"# n_conformations = {self.n_conformations}, n_orientations = {self.n_orientations}, "
                         f"n_blocks = {self.n_blocks}, seed = {self.seed}\n")
            handle.write(f"# Rs = {self.Rs:.6g} +/- {self.Rs_err:.2g}, Rg (sampled) = {self.Rg:.6g} +/- {self.Rg_err:.2g}, "
                         f"Rg (exact) = {self.Rg_exact:.6g}, C2 = {self.C2:.4g} +/- {self.C2_err:.2g}\n")
            handle.write("# d: slit width, side of the channel or box, or DIAMETER of the cylinder or sphere; "
                         f"err: one standard error; fits: conformations that fitted (below {self.min_fits}: not resolved)\n")
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(header)
            for row in rows:
                writer.writerow([f"{value:.8g}" for value in row])

    def summary(self) -> str:
        """A short human-readable summary."""
        lines = [
            f"freely jointed chain: {self.n_beads} beads, bond length {self.bond_length:g}",
            f"sample: {self.n_conformations} conformations x {self.n_orientations} orientations, "
            f"{self.n_blocks} blocks, seed {self.seed}",
            f"Rs = {self.Rs:.5g} +/- {self.Rs_err:.1g}   (mean span {self.mean_span:.5g})",
            f"Rg = {self.Rg:.5g} +/- {self.Rg_err:.1g}   (exact {self.Rg_exact:.5g})",
            f"Rs/Rg = {self.Rs_over_Rg:.4f} +/- {self.Rs_over_Rg_err:.1g},  C2 = {self.C2:.3f} +/- {self.C2_err:.1g}",
        ]
        return "\n".join(lines)


def _run_block(args):
    """Sample one independent block and return its sums (runs in a worker process)."""
    (n_beads, bond_length, sizes, names, aspect, n_chains, n_orient, seed_seq, batch, hist_max) = args
    # separate streams for chains and orientations: the conformations then do not depend on
    # the batch size, and with it not on the number of pore sizes requested
    chain_rng, frame_rng = (np.random.default_rng(child) for child in seed_seq.spawn(2))
    sums = {name: np.zeros(len(sizes)) for name in names}
    fits = {name: np.zeros(len(sizes), dtype=np.int64) for name in names}
    span_sum = rg2_sum = beta2_sum = gamma2_sum = 0.0
    hist = np.zeros(_HIST_BINS, dtype=np.int64)
    done = 0
    while done < n_chains:
        m = min(batch, n_chains - done)
        chains = generate_fjc(n_beads, m, chain_rng, bond_length)
        rg2_sum += (chains**2).sum() / n_beads
        points = hull_points(chains)
        frames = random_frames((m, n_orient), frame_rng)
        proj = np.einsum("moac,mkc->moak", frames, points)          # (m, n_orient, 3 axes, k beads)
        span = geometry.spans(proj)                                  # (m, n_orient, 3)
        span_sum += span.mean(axis=(1, 2)).sum()
        hist += np.histogram(span, bins=_HIST_BINS, range=(0.0, hist_max))[0]
        # roundness parameter C2 (2010 paper, eq. 23): beta = largest coordinate along plus/minus
        # each triad axis, gamma = coordinate along a second axis of the bead that attains it
        rolled = np.roll(proj, -1, axis=-2)
        top = proj.argmax(axis=-1)                                   # (m, n_orient, 3)
        bot = proj.argmin(axis=-1)
        beta_top = np.take_along_axis(proj, top[..., None], axis=-1)[..., 0]
        gamma_top = np.take_along_axis(rolled, top[..., None], axis=-1)[..., 0]
        beta_bot = np.take_along_axis(proj, bot[..., None], axis=-1)[..., 0]
        gamma_bot = np.take_along_axis(rolled, bot[..., None], axis=-1)[..., 0]
        beta2_sum += 0.5 * (beta_top**2 + beta_bot**2).mean(axis=(1, 2)).sum()
        gamma2_sum += 0.5 * (gamma_top**2 + gamma_bot**2).mean(axis=(1, 2)).sum()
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
            per_chain = frac.mean(axis=1)                            # average over orientations: (m, S)
            sums[name] += per_chain.sum(axis=0)
            fits[name] += (per_chain > 0.0).sum(axis=0)
        done += m
    return {
        "K": {name: sums[name] / n_chains for name in names}, "fits": fits,
        "span": span_sum / n_chains, "rg2": rg2_sum / n_chains,
        "beta2": beta2_sum / n_chains, "gamma2": gamma2_sum / n_chains, "hist": hist,
    }


def _as_int(value, name, minimum):
    try:
        number = operator.index(value)
    except TypeError:
        if isinstance(value, float) and value.is_integer():
            number = int(value)
        else:
            raise ValueError(f"{name} must be an integer, got {value!r}") from None
    if number < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {number}")
    return number


def partition_coefficients(n_beads, sizes, geometries=geometry.GEOMETRIES, *,
                           n_conformations=100_000, n_orientations=2, bond_length=1.0,
                           aspect=(1.0, 1.0), seed=None, n_blocks=10, workers=1,
                           min_fits=20) -> PartitionResult:
    """Equilibrium partition coefficients K0 of a freely jointed chain in pores.

    Parameters
    ----------
    n_beads : int
        Number of point beads N; the chain has N - 1 bonds.  N = 2 is a rigid rod.
    sizes : array_like
        Pore sizes d, in the same unit as ``bond_length``: the slit width, the side
        of the square channel or cubic box, or the DIAMETER of the cylinder or sphere.
    geometries : str or sequence of str
        Any of "slit", "channel", "box", "cylinder", "sphere" (default: all five).
    n_conformations : int
        Number of bulk conformations sampled (rounded up to a multiple of ``n_blocks``).
    n_orientations : int
        Random orientations (orthonormal triads) per conformation.  Each triad
        yields 3 slit, 3 channel, 1 box, 12 cylinder and 6 sphere samples.
    bond_length : float
        Bond length b.
    aspect : (float, float)
        Channel cross-section d x aspect[0] d and box d x aspect[0] d x aspect[1] d.
    seed : int or None
        Seed.  The same seed gives the same conformations and orientations, whatever
        the pore sizes, the geometries and the number of workers.  If None, a seed
        is drawn and stored in the result.
    n_blocks : int
        Independent blocks used to estimate the statistical errors (at least 2).
    workers : int
        Number of processes; the blocks are distributed over them, so more workers
        than blocks do not help.  With ``workers > 1`` a script must call this
        function from inside ``if __name__ == "__main__":`` (as always with
        multiprocessing on Windows, macOS and Python 3.14).
    min_fits : int
        A pore size is flagged as unresolved if fewer conformations than this fit.

    Returns
    -------
    PartitionResult
    """
    n_beads = _as_int(n_beads, "n_beads", 2)
    n_conformations = _as_int(n_conformations, "n_conformations", 1)
    n_orientations = _as_int(n_orientations, "n_orientations", 1)
    n_blocks = _as_int(n_blocks, "n_blocks", 2)
    workers = min(_as_int(workers, "workers", 1), n_blocks)
    min_fits = _as_int(min_fits, "min_fits", 1)
    sizes = np.atleast_1d(np.asarray(sizes, dtype=float))
    if sizes.ndim != 1 or sizes.size == 0 or not np.isfinite(sizes).all() or (sizes <= 0).any():
        raise ValueError("sizes must be a non-empty one-dimensional array of positive, finite numbers")
    bond_length = float(bond_length)
    if not (np.isfinite(bond_length) and bond_length > 0):
        raise ValueError("bond_length must be positive and finite")
    if (sizes / bond_length).max() > 1e100 or (sizes / bond_length).min() < 1e-100:
        raise ValueError("pore sizes must lie between 1e-100 and 1e100 bond lengths")
    try:
        if len(aspect) != 2:
            raise ValueError
        aspect = (float(aspect[0]), float(aspect[1]))
    except (TypeError, ValueError):
        raise ValueError("aspect must be a pair of numbers, for example (1.0, 1.0)") from None
    if not (np.isfinite(aspect).all() and min(aspect) > 0):
        raise ValueError("both aspect ratios must be positive and finite")
    names = [geometries] if isinstance(geometries, str) else list(dict.fromkeys(geometries))
    unknown = [name for name in names if name not in geometry.GEOMETRIES]
    if unknown or not names:
        raise ValueError(f"unknown or missing geometry {unknown}; choose from {geometry.GEOMETRIES}")

    per_block = -(-n_conformations // n_blocks)
    # keep the largest temporary array (batch x orientations x beads x sizes) near 16 million numbers
    k_estimate = n_beads if n_beads <= 32 else 30 + 8 * int(np.log2(n_beads))
    batch = int(np.clip(16e6 / (n_orientations * k_estimate * len(sizes)), 1, 4096))
    batch = max(1, min(batch, int(4e6 / n_beads) or 1))
    hist_max = bond_length * min(n_beads - 1, 4.0 * np.sqrt(n_beads))
    root = np.random.SeedSequence(seed)
    jobs = [(n_beads, bond_length, sizes, names, aspect, per_block, n_orientations, child, batch, hist_max)
            for child in root.spawn(n_blocks)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            blocks = list(pool.map(_run_block, jobs))
    else:
        blocks = [_run_block(job) for job in jobs]

    def std_err(values):
        return np.std(np.asarray(values, dtype=float), axis=0, ddof=1) / np.sqrt(n_blocks)

    def pooled(key):
        return float(np.mean([block[key] for block in blocks]))

    K, K_err, n_fits, resolved = {}, {}, {}, {}
    for name in names:
        per_block_K = [block["K"][name] for block in blocks]
        K[name], K_err[name] = np.mean(per_block_K, axis=0), std_err(per_block_K)
        n_fits[name] = sum(block["fits"][name] for block in blocks)
        resolved[name] = n_fits[name] >= min_fits
    # central values from all conformations together; blocks only for the errors
    span, rg2 = pooled("span"), pooled("rg2")
    rs, rg = 0.5 * span, np.sqrt(rg2)
    c2 = (pooled("beta2") - pooled("gamma2")) / rs**2
    hist = sum(block["hist"] for block in blocks)
    edges = np.linspace(0.0, hist_max, _HIST_BINS + 1)
    total_spans = per_block * n_blocks * n_orientations * 3
    pdf = hist / (total_spans * np.diff(edges))
    return PartitionResult(
        n_beads=n_beads, bond_length=bond_length, sizes=sizes, K=K, K_err=K_err,
        resolved=resolved, n_fits=n_fits,
        Rs=rs, Rs_err=float(0.5 * std_err([b["span"] for b in blocks])),
        Rg=float(rg), Rg_err=float(std_err([np.sqrt(b["rg2"]) for b in blocks])),
        Rg_exact=float(radius_of_gyration_fjc(n_beads, bond_length)),
        Rs_over_Rg=float(rs / rg),
        Rs_over_Rg_err=float(std_err([0.5 * b["span"] / np.sqrt(b["rg2"]) for b in blocks])),
        C2=float(c2),
        C2_err=float(std_err([(b["beta2"] - b["gamma2"]) / (0.5 * b["span"]) ** 2 for b in blocks])),
        span_edges=edges, span_pdf=pdf, n_conformations=per_block * n_blocks,
        n_orientations=n_orientations, n_blocks=n_blocks, min_fits=int(min_fits),
        aspect=aspect, seed=int(root.entropy),
    )
