# cabs-partition

[![tests](https://github.com/ktwyw/cabs-partitioning/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/cabs-partitioning/actions/workflows/tests.yml)

Equilibrium partition coefficients of a freely jointed chain between a dilute bulk solution
and a pore, for five pore shapes and any number of pore sizes from a single calculation.
Also for rigid nanoparticles, with exact theory for ellipsoids.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/method_dark.gif">
  <img src="docs/img/method_light.gif" alt="Animation: a chain conformation seen along the axis of a cylindrical pore that shrinks. The region where the pore axis may lie shrinks with it and vanishes; beside it, the fraction for this conformation and the average over all conformations, K0, against the ratio of molecule size to pore radius." width="760">
</picture>
</p>

*The idea of the method. A conformation of the free chain fits into the pore for some positions
of the pore and not for others. The fraction that fits has a closed form for every pore size
at once; its average over conformations and orientations is the partition coefficient K₀.*

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/pores_dark.png">
  <img src="docs/img/pores_light.png" alt="The five pore shapes, each with a chain inside: slit (d is the distance between the walls), square channel (d is the side), cylinder (d is the diameter), cubic box (d is the side), sphere (d is the diameter)." width="900">
</picture>
</p>

The size `d` is the distance between the walls of the slit, the side of the square channel or
cubic box, and the **diameter** of the cylindrical pore or spherical cavity.

The partition coefficient K₀ is the pore-to-bulk concentration ratio at infinite dilution
when the walls act only by steric exclusion. The code implements the CABS method
(confinement analysis from bulk structures) of

- Y. Wang, G. H. Peters, F. Y. Hansen, O. Hassager, "Equilibrium partitioning of macromolecules
  in confining geometries: Improved universality with a new molecular size parameter",
  *J. Chem. Phys.* **128**, 124904 (2008), [doi:10.1063/1.2842073](https://doi.org/10.1063/1.2842073)
  (slit, channel, box)
- Y. Wang, I. Teraoka, F. Y. Hansen, G. H. Peters, O. Hassager, "A Theoretical Study of the
  Separation Principle in Size Exclusion Chromatography", *Macromolecules* **43**, 1651 (2010),
  [doi:10.1021/ma902377g](https://doi.org/10.1021/ma902377g) (cylinder, sphere)

and is checked against exact results and against values published in those two articles.

The repository is called `cabs-partitioning`, the installed distribution `cabs-partition`,
and the Python module `cabs_partition`.

## Installation

```bash
pip install git+https://github.com/ktwyw/cabs-partitioning.git
```

or, from a clone, `pip install -e ".[test,notebook]"` (`test` adds pytest, `notebook` adds
Matplotlib and JupyterLab for the notebook). The package itself needs only Python 3.10 or
newer, NumPy 2 and SciPy.

## Quick start

```python
import numpy as np
import cabs_partition as cp

N = 1000                                        # beads; the chain has N - 1 bonds of length 1
rg = cp.radius_of_gyration_fjc(N)               # exact radius of gyration
d = rg / np.linspace(0.05, 0.6, 12)             # pore sizes, here chosen through Rg/d

result = cp.partition_coefficients(N, d, n_conformations=20_000, seed=1)

print(result.summary())
print(result.K["cylinder"])                     # K0 for each pore size
print(result.K_err["cylinder"])                 # one standard error
print(result.resolved["cylinder"])              # False where too few conformations fitted
print(result.Rs, result.Rs_over_Rg, result.C2)  # steric exclusion radius, size ratio, roundness
result.save_csv("k0.csv")
```

To plot the result against the reduced pore size, with Casassa's long-chain limit:

```python
import matplotlib.pyplot as plt
from cabs_partition import theory

ok = result.resolved["cylinder"]
plt.errorbar(result.Rg_over_d[ok], result.K["cylinder"][ok], yerr=result.K_err["cylinder"][ok], fmt="o")
plt.plot(result.Rg_over_d, theory.casassa("cylinder", result.Rg_over_d))
plt.yscale("log"); plt.xlabel("Rg / d"); plt.ylabel("K0"); plt.show()
```

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/partition_dark.png">
  <img src="docs/img/partition_light.png" alt="Partition coefficient K0 against Rg/d for a chain of 1000 beads in the five pores, on linear and logarithmic scales, with the long-chain limit as lines. At equal Rg/d the order is slit, square channel, cylinder, cubic box, sphere." width="900">
</picture>
</p>

*Result for 1000 beads (symbols) and Casassa's long-chain limit (lines). The chain with a finite
number of bonds lies above the limit in narrow pores; see "Accuracy and limits".*

The same from the command line:

```bash
cabs-partition -N 1000 --rg-over-d 0.05 0.6 --points 12 -n 20000 --seed 1 -o k0.csv
cabs-partition -N 50 -g slit cylinder -d 5 10 20 40        # explicit pore sizes, two geometries
python -m cabs_partition --help
```

The printed table marks unresolved values with an asterisk; `--errors` adds the standard
errors. The CSV file has, for each geometry, the columns `K_`, `err_` and `fits_` (the number
of conformations that fitted). It starts with five comment lines; read it with
`pandas.read_csv("k0.csv", comment="#")` or
`numpy.genfromtxt("k0.csv", delimiter=",", names=True, skip_header=5)`.

## The model

A chain of `N` point beads joined by `N - 1` rigid bonds of length `b` with independent,
uniformly distributed orientations. `N = 2` is a rigid rod of length `b`. There is no excluded
volume between beads. The pore sizes and all returned lengths are in the same unit as
`bond_length`, which is 1 by default.

Rectangular channels `d × a₁d` and boxes `d × a₁d × a₂d` are available through
`aspect=(a1, a2)`.

## The method

Conformations of the free chain are sampled once. For each conformation and a random
orientation, the fraction of positions in the pore at which no bead crosses a wall has a
closed form, so that one sample gives K₀ for every pore size.

| Pore | Fraction for one conformation and orientation | Source |
| --- | --- | --- |
| slit | R(1 − X/d), with X the span of the chain along the wall normal and R(u) = max(u, 0) | 2008, eq. (23) |
| channel | R(1 − X₁/d) R(1 − X₂/d) for two orthogonal directions | 2008, eq. (24) |
| box | R(1 − X₁/d) R(1 − X₂/d) R(1 − X₃/d) for three orthogonal directions | 2008, eq. (25) |
| cylinder | (r₊² − r₋²)/R_p², where R_p = d/2 is the pore radius and (r₋, r₊) is the range of distances of the centre of mass from the axis, along a ray, for which every bead is inside | 2010, eqs. (14) to (17) |
| sphere | (r₊³ − r₋³)/R_p³, likewise | 2010, eqs. (18) to (20) |

K₀ is the average of these fractions over conformations and orientations. Two details of
this implementation:

- **Convex hull.** Whether a conformation fits into a convex pore depends only on the beads
  at the vertices of its convex hull. Chains of more than 32 beads are reduced to those
  vertices (about 60 of 1000 beads, 100 of 10 000) before the geometry is evaluated. The
  result is identical; the cost no longer grows with chain length times number of pore sizes.
- **Orientations.** Each random orthonormal triad is used for 3 slit, 3 channel, 1 box,
  12 cylinder and 6 sphere evaluations (every axis in turn as the cylinder axis, rays along
  plus and minus the other axes).

Statistical errors come from independent blocks of conformations (10 by default). Central
values use all conformations together.

**Reproducibility.** A given `seed` fixes the conformations and the orientations, whatever
the pore sizes, the geometries and the number of worker processes, so results for different
size lists can be compared directly. If no seed is given, one is drawn and stored in
`result.seed` and in the CSV file.

## What else is computed

| Quantity | Attribute | Meaning |
| --- | --- | --- |
| steric exclusion radius | `Rs`, `Rs_err` | half the mean span dimension, R_s = ⟨X⟩/2 (`mean_span` is ⟨X⟩) |
| radius of gyration | `Rg`, `Rg_err`, `Rg_exact` | sampled, and exact: b√((N² − 1)/(6N)) |
| size ratio | `Rs_over_Rg`, `Rs_over_Rg_err` | from the same sample, so that much of the noise cancels |
| roundness parameter | `C2`, `C2_err` | second coefficient of K₀ = 1 − 2λ + C₂λ² for a cylinder, λ = R_s/R_p; 0 for a rod, π/4 for a long ideal chain |
| span distribution | `span_edges`, `span_pdf` | probability density of X |
| reduced pore sizes | `Rg_over_d`, `Rs_over_d` | abscissas for plotting; the first uses the exact R_g, the second the sampled R_s |
| events | `n_fits`, `resolved` | conformations that fitted, per geometry and size, and whether that is at least `min_fits` |

The steric exclusion radius is the size that matters for partitioning. Plotted against
R_g/d, the curves for chains of different length spread apart; plotted against R_s/d, they
follow the same line, K₀ = 1 − 2R_s/d, until the pore becomes narrow (2008 article, Figs. 6
and 8):

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/universality_dark.png">
  <img src="docs/img/universality_light.png" alt="Slit: K0 against Rg/d for chains of 2, 3, 10, 100 and 1000 beads gives five separate curves; against Rs/d the same data follow the line 1 - 2 Rs/d up to about Rs/d = 0.25." width="900">
</picture>
</p>

`cabs_partition.theory` holds the reference results used for validation: the long-chain
limit for all five pores (`casassa`: Casassa's series for slit, cylinder and sphere, and the
square and cube of the slit result for channel and box), the partition coefficient of a rigid
rod in all five pores (`rod`), a hard sphere (`hard_sphere`), the wide-pore expansions
(`wide_pore`) and the span distribution of a long ideal chain (`span_pdf_ideal`).

## Rigid nanoparticles and ellipsoids

A rigid particle has no conformations, only orientations. Two routes are provided, which share
no code.

**CABS for any rigid body.** Give the particle as a set of points (surface points, or the
atoms of a structure; only the convex hull matters):

```python
import cabs_partition as cp

points = cp.ellipsoid_points((5.0, 5.0, 20.0), 3000)        # a 10 nm x 40 nm nanorod, in nm
result = cp.partition_coefficients_rigid(points, [15, 30, 50, 100], n_orientations=5000, seed=1)
print(result.K["cylinder"], result.Rs, result.C2)
```

**Theory for a hard ellipsoid** with semi-axes a, b, c (`cabs_partition.ellipsoid`), derived in
[`docs/ellipsoid_theory.md`](docs/ellipsoid_theory.md). The accompanying paper, with the scripts that
reproduce its figures, is in
[`ellipsoid-partitioning-paper`](https://github.com/ktwyw/ellipsoid-partitioning-paper).

```python
from cabs_partition import ellipsoid

axes = (5.0, 5.0, 20.0)
ellipsoid.steric_radius(axes)                  # Rs = R_G(a², b², c²), Carlson's elliptic integral
ellipsoid.roundness(axes)                      # C2 = S / (4 pi Rs²), S the surface area
ellipsoid.partition("cylinder", axes, [15, 30, 50, 100])
ellipsoid.smallest_pore(axes)                  # below these sizes the particle cannot enter
```

For wide pores the results are exact polynomials (λ = R_s/R_p, with R_p = d/2):

| Pore | K₀ | Exact for | K₀ = 0 below |
| --- | --- | --- | --- |
| slit | 1 − 2R_s/d | d ≥ 2a_max | d = 2a_min |
| square channel | 1 − 4R_s/d + 4M₂/d² | d ≥ 2a_max | d = √(2(a_mid² + a_min²)) |
| cubic box | 1 − 6R_s/d + 12M₂/d² − 8M₃/d³ | d ≥ 2a_max | d = 2√((a² + b² + c²)/3) |
| cylinder | 1 − 2λ + C₂λ² | R_p ≥ a_max²/a_min | R_p = a_mid |
| sphere | 1 − 3λ + 3C₂λ² − abc/R_p³ | R_p ≥ a_max²/a_min | R_p = a_max |

M₂ and M₃ are orientation averages of products of widths. For narrower pores the module
evaluates one- or two-dimensional integrals; for the cylinder these rest on the exact area of
a disc eroded by the elliptical shadow of the particle. The cylinder result identifies the
coefficient C₂ of the 2010 article, for any convex particle, as its surface area relative to
that of a sphere of radius R_s.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/ellipsoid_dark.png">
  <img src="docs/img/ellipsoid_light.png" alt="Left: partition coefficient of an ellipsoid with semi-axes 1 : 2 : 3.5 in the five pores against Rs/d; theory as lines and the rigid-body CABS calculation as symbols coincide. Right: spheroids in a cylindrical pore against Rs/Rp, ordered by the roundness C2 from sphere to thin rod; the flat disc reaches zero at Rs/Rp = pi/4." width="900">
</picture>
</p>

*Left: theory and CABS for a triaxial ellipsoid. Right: spheroids in a cylinder, which reproduces
Fig. 4 of the Supporting Information of the 2010 article: the curves are ordered by C₂ at
moderate R_s/R_p, and the flat disc can no longer enter at R_s/R_p = π/4.*

## Validation

`pytest` runs in about two minutes and checks:

| Check | Tolerance |
| --- | --- |
| rigid rod (N = 2) in all five pores against exact results | 5 standard errors plus 2 × 10⁻⁴, and never more than 2 × 10⁻³ |
| N = 5 and N = 40 in all five pores against brute-force insertion of chains at random positions | 5 combined standard errors plus 10⁻⁴ |
| slit: K₀ = 1 − 2R_s/d once every conformation fits | to rounding |
| R_s/R_g for N = 15, 40, 93 against Table 4 of the Supporting Information of the 2010 article | 1.5 × 10⁻³ plus 5 standard errors |
| R_s of 400 beads against the fit, eq. (50) of the 2008 article | 1 % |
| wide-pore behaviour in R_s/d for slit, channel, box and cylinder | 5 × 10⁻⁴ to 5 × 10⁻³ |
| approach to Casassa's solutions; ordering slit > channel > cylinder > box > sphere at R_s/d = 0.2 | finite chain within 12 % above the limit for R_s/d up to 0.2 |
| span distribution of a rod and of a long chain | 4 % and 0.06 in reduced units |
| convex-hull reduction gives identical results | to rounding |
| results independent of the number of worker processes | bit for bit |
| same seed, different size lists: same result at a common size | to rounding |
| ellipsoid theory against rigid-body CABS, Monte Carlo over orientations, brute-force insertion, the exact rod (needle limit) and the sphere | 10⁻⁶ to 6 × 10⁻³, depending on the route |
| ellipsoid: three routes for the spherical cavity; wide-pore polynomials against routes that do not use them | 10⁻⁹ to 10⁻¹² |

[`notebooks/reproduce_figures.ipynb`](notebooks/reproduce_figures.ipynb) recomputes the
freely-jointed-chain results of Figures 4, 5, 6 and 8 of the 2008 article and of Figures 1(a)
and 6 and Table 4 of the Supporting Information of the 2010 article.
[`notebooks/ellipsoids.ipynb`](notebooks/ellipsoids.ipynb) compares theory and CABS for
ellipsoids and works through a nanorod example.

The figures and the animation on this page are produced by
[`docs/make_figures.py`](docs/make_figures.py) from the package itself.

## Accuracy and limits

- **Narrow pores.** The conformations come from the free chain, so a pore much smaller than
  the chain is entered by very few of them. Each result carries `n_fits`, the number of
  sampled conformations that fitted, and `resolved`, which is `False` below 20. With 10⁵
  conformations of a 1000-bead chain, K₀ is resolved down to roughly 10⁻⁶ in every geometry,
  with a relative error of about 30 % at that level; below that, increase `n_conformations` or use a method
  that samples inside the pore. An unresolved value of exactly 0 usually means "too small to
  see", not zero; it is truly zero only when the pore is too small for the chain in any
  conformation, for example a sphere narrower than one bond.
- **Choosing the sample size.** The relative error of K₀ is roughly 1/√(number of fits), so
  about 10⁴ fitting conformations give 1 %. Run a small sample first, look at `n_fits` at
  the narrowest pore of interest, and scale `n_conformations` accordingly.
- **Finite chains against Casassa.** A chain with a finite number of bonds has a larger K₀
  than the long-chain limit at the same R_g/d (for N = 1000: under 1 % at R_g/d = 0.05, 2 to
  6 % at 0.2, and about a factor of 2 where K₀ is near 10⁻⁴; more for shorter chains). This is a property of the model, shown in
  Figure 6 of the 2008 article, not an error.
- **Errors.** `K_err` is the standard error from 10 blocks; with so few blocks it is itself
  uncertain by about 25 %. Values at different pore sizes come from the same conformations and
  are strongly correlated, which makes the curves smooth but means the errors are not
  independent.

## Run time

Single process, 40 pore sizes, all five geometries, 2 orientations per conformation, on one
core of a cloud machine:

| N | time per 10⁵ conformations |
| --- | --- |
| 10 | 11 s |
| 100 | 50 s |
| 1000 | 2 min |
| 10 000 | 7 min |

`workers=4` distributes the blocks over four processes; the result is the same for any
number of workers, and more workers than blocks do not help. In a script, a call with
`workers > 1` must sit inside `if __name__ == "__main__":`, as with any use of
multiprocessing on Windows, macOS and Python 3.14:

```python
import cabs_partition as cp

if __name__ == "__main__":
    result = cp.partition_coefficients(1000, [40.0, 80.0], n_conformations=100_000, workers=4)
```

For short chains, requesting only the geometries you need is much faster, since the cylinder
and the sphere dominate the cost (N = 10: slit alone is 20 times faster than all five). For
long chains, generating the chains and their convex hulls dominates and the gain is small.
Memory use is 100 to 500 MB per process.

## Citing

If you use this code, please cite the two articles listed at the top. GitHub's "Cite this
repository" button shows the 2008 article; `CITATION.cff` also lists the 2010 one.

## License

[MIT](LICENSE). Maintained by [Yanwei Wang](https://research.nu.edu.kz/en/persons/yanwei-wang/) ([ORCID 0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833), `wangyanwei@gmail.com`), School of Engineering, Nazarbayev University, Astana, Kazakhstan.
