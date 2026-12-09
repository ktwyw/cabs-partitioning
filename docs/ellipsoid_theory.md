# Partitioning of a hard ellipsoid into pores: theory

This note derives the results implemented in `cabs_partition/ellipsoid.py`. The partition
coefficient $K_0$ is the fraction of positions and orientations of the particle in the pore
at which it does not cross a wall. The pore size $d$ is the slit width, the side of the square
channel or cubic box, or the diameter $2R_p$ of the cylinder or sphere.

## 1. The support function

An ellipsoid with semi-axes $a, b, c$ is convex, so its fit into a convex pore is decided by
its support function. For a unit vector $\mathbf{u}$ given in the body frame,

$$h(\mathbf{u}) = \sqrt{a^2u_x^2 + b^2u_y^2 + c^2u_z^2},$$

and the span of the particle along $\mathbf{u}$ is $X = 2h(\mathbf{u})$. Averages
$\langle\cdot\rangle$ are over uniformly distributed orientations.

## 2. Size parameters

The steric exclusion radius is half the mean span,

$$R_s = \langle h\rangle = R_G(a^2, b^2, c^2),$$

where $R_G$ is Carlson's symmetric elliptic integral of the second kind, which is by
definition this average. The surface area is $S = 4\pi R_G(a^2b^2, a^2c^2, b^2c^2)$ and the
volume $V = \tfrac{4}{3}\pi abc$. Define the roundness

$$C_2 = \frac{S}{4\pi R_s^2}.$$

For a spheroid with equatorial semi-axis $a$ and polar semi-axis $c$,

$$R_s = \frac{c}{2} + \frac{a^2}{2\sqrt{c^2-a^2}}\,\mathrm{arsinh}\frac{\sqrt{c^2-a^2}}{a}\quad(c>a),\qquad
R_s = \frac{c}{2} + \frac{a^2}{2\sqrt{a^2-c^2}}\,\arcsin\frac{\sqrt{a^2-c^2}}{a}\quad(c<a).$$

| Shape | $R_s$ | $C_2$ |
| --- | --- | --- |
| sphere of radius $a$ | $a$ | 1 |
| thin rod of length $L$, with $a = b \to 0$ and $c = L/2$ | $L/4$ | 0 |
| flat disc of radius $a$, with $c \to 0$ | $\pi a/4$ | $8/\pi^2 = 0.811$ |

These limits of $R_s$ agree with Table I of the 2008 article.

## 3. Slit, square channel and cubic box

For one orientation, the fraction of positions that fit is a product of ramps
$R(x) = \max(x, 0)$, one for each pair of walls (2008 article, eqs. 23 to 25). With
$\mathbf{u}_1, \mathbf{u}_2, \mathbf{u}_3$ an orthonormal triad of wall normals in the body frame,

$$K_0^{\text{slit}} = \Big\langle R\Big(1 - \frac{2h(\mathbf{u}_1)}{d}\Big)\Big\rangle,\qquad
K_0^{\text{channel}} = \Big\langle \prod_{i=1}^{2} R\Big(1 - \frac{2h(\mathbf{u}_i)}{d}\Big)\Big\rangle,\qquad
K_0^{\text{box}} = \Big\langle \prod_{i=1}^{3} R\Big(1 - \frac{2h(\mathbf{u}_i)}{d}\Big)\Big\rangle.$$

Since $h \le a_{\max}$, every ramp is positive once $d \ge 2a_{\max}$, and the averages become
polynomials in $1/d$:

$$K_0^{\text{slit}} = 1 - \frac{2R_s}{d},\qquad
K_0^{\text{channel}} = 1 - \frac{4R_s}{d} + \frac{4M_2}{d^2},\qquad
K_0^{\text{box}} = 1 - \frac{6R_s}{d} + \frac{12M_2}{d^2} - \frac{8M_3}{d^3},$$

with $M _ 2 = \langle h(\mathbf{u} _ 1)h(\mathbf{u} _ 2)\rangle$ and
$M _ 3 = \langle h(\mathbf{u} _ 1)h(\mathbf{u} _ 2)h(\mathbf{u} _ 3)\rangle$. These are exact for
$d \ge 2a _ {\max}$. For a sphere $M _ 2 = a^2$ and $M _ 3 = a^3$, which gives $(1 - 2a/d)^2$ and
$(1 - 2a/d)^3$. For every ellipsoid examined numerically $M _ 2 \le R _ s^2$, with equality for the
sphere, so the channel result lies below $(1 - 2R _ s/d)^2$ by $4(R _ s^2 - M _ 2)/d^2$. This is an
observation about ellipsoids, without proof here, and not a property of convex bodies in
general: for a cube $M _ 2 > R _ s^2$.

For narrower pores the averages are evaluated by quadrature over orientations.

**Smallest pore.** The particle enters a slit if $d > 2a _ {\min}$. For the channel,
$h(\mathbf{u} _ 1)^2 + h(\mathbf{u} _ 2)^2$ is the trace of the matrix
$\mathsf{A} = \mathrm{diag}(a^2,b^2,c^2)$ restricted to the plane of the two normals,
which is at least the sum of the two smallest eigenvalues; for the box the sum of the three
$h(\mathbf{u} _ i)^2$ is the full trace. The largest of the widths is therefore at least

$$d_{\min}^{\text{channel}} = \sqrt{2(a_{\text{mid}}^2 + a_{\min}^2)},\qquad
d_{\min}^{\text{box}} = 2\sqrt{\tfrac{1}{3}(a^2+b^2+c^2)},$$

and both bounds are attained. For the channel, put the two shorter axes along the diagonals
of the square, $\mathbf{u} _ {1,2} = (\mathbf{e} _ {\min} \pm \mathbf{e} _ {\text{mid}})/\sqrt{2}$. For
the box, choose $\mathbf{u} _ 3$ in the plane of the shortest and longest axes with
$\mathbf{u} _ 3^{\mathsf T}\mathsf{A}\mathbf{u} _ 3 = \tfrac{1}{3}\mathrm{tr}\,\mathsf{A}$, and
$\mathbf{u} _ {1,2}$ at 45° to the principal axes of $\mathsf{A}$ restricted to the plane normal to
$\mathbf{u} _ 3$; the three widths are then equal. For a spheroid this puts the symmetry axis
along a body diagonal of the cube.

## 4. Cylindrical pore

**The shadow.** Seen along the pore axis $\mathbf{n}$, the ellipsoid is an ellipse, since its
support function restricted to the plane normal to $\mathbf{n}$ is again the square root of a
quadratic form. Its semi-axes $p \ge q$ satisfy

$$p^2 + q^2 = a^2+b^2+c^2 - (a^2n_x^2+b^2n_y^2+c^2n_z^2),\qquad
p^2q^2 = b^2c^2n_x^2 + a^2c^2n_y^2 + a^2b^2n_z^2.$$

**Allowed positions of the pore axis.** The particle fits if the disc of radius $R_p$ about the
pore axis covers the shadow. The set $M$ of such axis positions, relative to the centre of the
particle, is the disc eroded by the shadow: $\mathbf{c}\in M$ if and only if
$\mathbf{c}\cdot\mathbf{u} \le R _ p - h(\mathbf{u})$ for every in-plane direction $\mathbf{u}$
(since $h(-\mathbf{u}) = h(\mathbf{u})$ holds).

**Wide pores.** A function $g(\theta)$ is the support function of a planar convex set if
$g + g'' \ge 0$. For $g = R_p - h$ this reads $R_p \ge h + h''$, and $h + h''$ is the radius of
curvature of the shadow, at most $p^2/q$. So for $R_p \ge p^2/q$ the set $M$ has support
function $R_p - h$, and its area follows from $A = \tfrac12\oint (g^2 - g'^2)\,d\theta$:

$$A(M) = \pi R_p^2 - R_p P + A_{\text{shadow}},$$

with $P = \oint h\,d\theta$ the perimeter of the shadow and $A_{\text{shadow}} = \pi pq$ its
area. Cauchy's formulas give the orientation averages, $\langle P\rangle = 2\pi R_s$ and
$\langle A_{\text{shadow}}\rangle = S/4$. Dividing by $\pi R_p^2$, with $\lambda = R_s/R_p$:

$$\boxed{K_0^{\text{cylinder}} = 1 - 2\lambda + C_2\lambda^2,\qquad C_2 = \frac{S}{4\pi R_s^2}}$$

This is exact, not only asymptotic, for $R_p \ge a_{\max}^2/a_{\min}$, the largest value of
$p^2/q$ over all orientations. It has the form of eq. (22) of the 2010 article and identifies
the coefficient $C_2$ for a convex body as its surface area relative to that of a sphere of
radius $R_s$.

**Narrower pores.** If $p \le R_p < p^2/q$, the curve $\mathbf{c}(t) = \mathbf{x}(t) - R_p\,\mathbf{n}(t)$,
traced by the centres of circles of radius $R _ p$ that enclose the shadow near its point
$\mathbf{x}(t) = (p\cos t, q\sin t)$ and touch it there (with $\mathbf{n}$ the outward normal),
doubles back near the flat sides of the ellipse. The boundary of $M$ is the part of the curve with
$|\sin t| \le \sin t _ 1$,

$$\sin^2 t_1 = \frac{q^2(R_p^2/p^2 - 1)}{p^2 - q^2},$$

and $M$ has two corners on the minor axis. Its area is a one-dimensional integral along this
boundary. If $R_p < p$ the shadow does not fit at all. Averaging the area over the direction
of the pore axis gives $K_0$ at every pore size.

**Smallest pore.** The semi-major axis $p$ of the shadow is at least $a_{\text{mid}}$ by
eigenvalue interlacing, with equality when the long axis lies along the pore. Hence
$K_0 > 0$ if and only if $R_p > a_{\text{mid}}$. For a flat disc this is $R_s/R_p < \pi/4$, as
noted in the Supporting Information of the 2010 article.

## 5. Spherical cavity

A sphere looks the same from every direction, so no orientation average is needed:
$K _ 0 = \mathrm{Vol}(M)\big/\tfrac{4}{3}\pi R _ p^3$, where $M$ is the ball of radius $R _ p$
eroded by the ellipsoid.

**Wide cavities.** If $R _ p$ is at least the largest principal radius of curvature of the
ellipsoid, $a _ {\max}^2/a _ {\min}$, then $M$ has support function $R _ p - h$ and its volume
expands in mixed volumes of the ball $B$ and the ellipsoid $E$:

$$\mathrm{Vol}(M) = R_p^3V(B,B,B) - 3R_p^2V(B,B,E) + 3R_pV(B,E,E) - V(E,E,E)
= \tfrac{4}{3}\pi R_p^3 - 4\pi R_p^2R_s + R_pS - V,$$

using $V(B,B,E) = \tfrac{4\pi}{3}R_s$ and $V(B,E,E) = S/3$. Therefore

$$\boxed{K_0^{\text{sphere}} = 1 - 3\lambda + 3C_2\lambda^2 - \frac{abc}{R_p^3},\qquad \lambda = \frac{R_s}{R_p}}$$

exactly for $R_p \ge a_{\max}^2/a_{\min}$. The same $C_2$ as for the cylinder appears. For a
sphere of radius $a$ this is $(1 - a/R_p)^3$.

**Spheroids at any size.** For a spheroid, $M$ is a body of revolution about the symmetry
axis, and its meridian section is the eroded disc of section 4 for the meridian ellipse. Its
volume is a one-dimensional integral along the same boundary curve.

**Smallest cavity.** $K_0 > 0$ if and only if $R_p > a_{\max}$.

**Triaxial ellipsoids at any size.** For $a _ {\max} < R _ p < a _ {\max}^2/a _ {\min}$ no closed form is
given here. $M$ is star-shaped about the centre of the particle, so
$\mathrm{Vol}(M) = \tfrac{1}{3}\oint r _ +(\mathbf{e})^3\,d\Omega$, where $r _ +(\mathbf{e})$ is the
distance along $\mathbf{e}$ at which the farthest point of the ellipsoid is exactly $R _ p$ away.
The farthest point from $\mathbf{c}$ is $x _ i = a _ i^2c _ i/(a _ i^2 - t)$ with $t > a _ {\max}^2$ the
root of $\sum _ i a _ i^2c _ i^2/(t - a _ i^2)^2 = 1$, except when $\mathbf{c}$ has zero component along
the longest semi-axis and $\sum _ {a _ i < a _ {\max}} a _ i^2c _ i^2/(a _ {\max}^2 - a _ i^2)^2 \le 1$, where
$t = a _ {\max}^2$ and the farthest distance is
$a _ {\max}\sqrt{1 + \sum _ {a _ i < a _ {\max}} c _ i^2/(a _ {\max}^2 - a _ i^2)}$. The code integrates this
over directions.

## 6. Summary

| Pore | Wide-pore result | Exact for | $K_0 = 0$ below |
| --- | --- | --- | --- |
| slit | $1 - 2R_s/d$ | $d \ge 2a_{\max}$ | $d = 2a_{\min}$ |
| square channel | $1 - 4R_s/d + 4M_2/d^2$ | $d \ge 2a_{\max}$ | $d = \sqrt{2(a_{\text{mid}}^2 + a_{\min}^2)}$ |
| cubic box | $1 - 6R_s/d + 12M_2/d^2 - 8M_3/d^3$ | $d \ge 2a_{\max}$ | $d = 2\sqrt{(a^2+b^2+c^2)/3}$ |
| cylinder | $1 - 2\lambda + C_2\lambda^2$ | $R_p \ge a_{\max}^2/a_{\min}$ | $R_p = a_{\text{mid}}$ |
| sphere | $1 - 3\lambda + 3C_2\lambda^2 - abc/R_p^3$ | $R_p \ge a_{\max}^2/a_{\min}$ | $R_p = a_{\max}$ |

Two remarks on the cylinder and sphere polynomials:

- Below their range of exactness they remain very accurate for a while, because the corners of
  $M$ appear with zero size: for a single shadow with $p = 2$, $q = 1$ the area differs from
  the polynomial by $10^{-9}$ at $R_p = 3.99$ and by $3\times10^{-6}$ at $R_p = 3.9$, the range
  of exactness starting at 4. For $K_0$ of the spheroid 1:1:3 in a cylinder, the polynomial is
  off by $4\times10^{-7}$ at 0.9 of the range, $3\times10^{-5}$ at 0.75 and $2\times10^{-3}$ at
  half the range. The deviation can have either sign.
- They do not hold for degenerate bodies. For a needle or a flat disc $a_{\max}^2/a_{\min}$ is
  infinite, the corners are present at every pore size, and the cubic term for a needle in a
  sphere is $+L^3/(16R_p^3)$ and not $-abc/R_p^3 = 0$.

## 7. Relation to flexible chains

Nothing in sections 4 and 5 used the ellipsoid except to evaluate $R_s$, $S$ and $V$ and the
radius of curvature. For any convex body, and for the convex hull of a chain conformation, the
first two coefficients are the mean width and the mean projected area:

$$C_2 = \frac{\langle A_{\text{proj}}\rangle}{\pi R_s^2}.$$

In the notation of the 2010 article, $\beta_{\text{com}}$ is the support function of the
projected conformation and $\gamma_{\text{com}}$ its derivative with respect to the angle, so
$\langle\beta_{\text{com}}^2\rangle - \langle\gamma_{\text{com}}^2\rangle = \langle A_{\text{proj}}\rangle/\pi$,
which is eq. (23) of that article. For a long ideal chain the mean area of the convex hull of
the projected walk, a planar Brownian path, is $\pi R_g^2$, and with $R_s = 2R_g/\sqrt{\pi}$
this gives $C_2 = \pi/4$ in the limit $N \to \infty$. The approach is slow: at $N = 1000$ the
hull area is still about 5 % below its limit and $C_2 \approx 0.776$. For the hull of a chain,
which is a polytope, the polynomials are asymptotic and not exact at any pore size.

## 8. Numerical verification

`tests/test_ellipsoid.py` checks, among others:

- the size formulas against the sphere, spheroid, disc and needle limits;
- the eroded-disc area against a direct count on a grid, in all three regimes;
- the wide-pore polynomials, inside their range of exactness, against routes that do not use
  them: Monte Carlo over orientations (slit, channel, box), the direction average of the
  eroded-disc area (cylinder, within $10^{-12}$ of the polynomial) and the farthest-point
  quadrature (sphere, within $10^{-9}$ of the polynomial);
- the narrow-pore quadratures for slit, channel and box against Monte Carlo over orientations;
- three routes for the sphere against each other (body of revolution, farthest-point
  quadrature, polynomial), and the triaxial case against brute-force insertion;
- that results do not depend on the unit of length;
- the needle limit against the exact rod results in all five pores;
- the order of the curves for spheroids in a cylinder published in the Supporting Information
  of the 2010 article (Fig. 4);
- all five pores against the CABS calculation for a rigid body, which shares no code with the
  theory, from wide pores down to pores narrower than the longest axis.

An independent referee calculation (separate code, brute-force insertion with exact
containment tests, 4 to 8 million samples per case) agreed with the package for three shapes,
five pores and four sizes each; the only significant deviations were the quadrature errors
near the smallest pore noted in the module docstring.
