# Changelog

## 0.2.1 (2026-12-09)

- **Ellipsoid secular solver (`cabs_partition.ellipsoid`)**: fixed `_farthest_distance` on and near the coordinate hyperplane orthogonal to the longest semi-axis (including the origin and oblate spheroids with tied maximal semi-axes), combining the exact degenerate closed form with a globally convergent concave secular solver; made `eroded_disc_area` symmetric in `(p, q)` with full input validation and scalar return on 0-D inputs; rejected empty `sizes` arrays and invalid quadrature node counts.
- **Rigid-body and chain estimators (`cabs_partition.rigid`, `cabs_partition.estimator`)**: evaluated Cauchy's support-function roundness identity along both `+u` and `-u` of each triad axis (halving orientation-sampling variance of `C2`), guarded single-point / zero-span rigid bodies (`Rs = 0`, `C2 = 0`) against division by zero, normalized `span_pdf` by total sampled spans, and hardened argument validation across `chains`, `estimator`, `rigid`, `theory`, and `cli`.
- **Theory note and notebooks (`docs/ellipsoid_theory.md`, `notebooks/*.ipynb`)**: replaced GitHub-MathJax-disallowed `\operatorname` macros, eliminated CommonMark underscore emphasis collisions and `$)` delimiter ambiguities in inline math, converted LaTeX plot labels in notebooks and `docs/make_figures.py` to raw Python strings, and re-executed all notebooks.
- **Metadata and CI**: updated author metadata (`CITATION.cff`, `pyproject.toml`, `README.md`), added CommonMark/MathJax, notebook, and numerical edge-case regression tests, and added `pyflakes` and isolated wheel checks to CI.

## 0.2.0

- Added CABS partitioning for general rigid particles (`partition_coefficients_rigid`, `ellipsoid_points`) and exact/quadrature theory for hard ellipsoids (`cabs_partition.ellipsoid`), derivation note `docs/ellipsoid_theory.md`, and `notebooks/ellipsoids.ipynb`.

## 0.1.0

- Initial release: equilibrium partition coefficients $K_0$ of freely jointed chains in slit, channel, box, cylindrical, and spherical pores by the CABS method (`cabs_partition`, `cabs_partition.theory`, CLI `cabs-partition`, and `notebooks/reproduce_figures.ipynb`).
