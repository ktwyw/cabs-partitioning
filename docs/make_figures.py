"""Regenerate the figures and the animation shown in the README.

    pip install -e ".[notebook]"
    python docs/make_figures.py

Every image is written twice, for GitHub's light and dark themes, into docs/img/.
The whole script takes a few minutes; all numbers come from cabs_partition.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.spatial import ConvexHull

import cabs_partition as cp
from cabs_partition import ellipsoid, theory

OUT = Path(__file__).parent / "img"
ORDER = ["slit", "channel", "cylinder", "box", "sphere"]
LABELS = {"slit": "slit", "channel": "square channel", "cylinder": "cylinder", "box": "cubic box", "sphere": "sphere"}
THEMES = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", muted="#52514e", grid="#d9d8d3",
                  series=["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]),
    "dark": dict(surface="#1a1a19", ink="#f0efec", muted="#c3c2b7", grid="#3a3a37",
                 series=["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181"]),
}


def use(theme):
    t = THEMES[theme]
    plt.rcParams.update({
        "figure.facecolor": t["surface"], "axes.facecolor": t["surface"], "savefig.facecolor": t["surface"],
        "text.color": t["ink"], "axes.labelcolor": t["muted"], "axes.edgecolor": t["muted"],
        "xtick.color": t["muted"], "ytick.color": t["muted"], "axes.titlecolor": t["ink"],
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": t["grid"], "grid.linewidth": 0.6, "lines.linewidth": 2,
        "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "legend.frameon": False,
    })
    return t


def random_walk(n_beads, seed):
    return cp.generate_fjc(n_beads, 1, np.random.default_rng(seed))[0]


# ----------------------------------------------------------------------------- pores
def figure_pores(theme):
    """Five pore shapes, each with a chain inside and the meaning of the size d."""
    t = use(theme)
    fig = plt.figure(figsize=(12.5, 2.9))
    # of forty conformations, take the most compact one, so that it sits well inside every pore
    candidates = [random_walk(120, seed) for seed in range(40)]
    chain = min(candidates, key=lambda c: np.ptp(c, axis=0).max() / np.ptp(c, axis=0).min())
    chain = 0.78 * chain / np.linalg.norm(chain, axis=1).max()
    wall = dict(color=t["muted"], lw=0.9, alpha=0.9)
    face = dict(color=t["series"][0], alpha=0.10, linewidth=0)
    notes = {"slit": "d = distance between walls", "channel": "d = side", "box": "d = side",
             "cylinder": "d = diameter", "sphere": "d = diameter"}
    u = np.linspace(0, 2 * np.pi, 60)
    for i, name in enumerate(ORDER):
        ax = fig.add_subplot(1, 5, i + 1, projection="3d")
        ax.set_axis_off()
        length = 1.3 if name in ("slit", "channel", "cylinder") else 1.0
        ax.set_box_aspect((length, 1, 1), zoom=1.1 if name == "sphere" else 1.0)
        if name == "slit":
            xx, yy = np.meshgrid([-length, length], [-1, 1])
            for z in (-1, 1):
                ax.plot_surface(xx, yy, np.full_like(xx, z), **face)
                ax.plot([-length, length, length, -length, -length], [-1, -1, 1, 1, -1], z, **wall)
        elif name in ("channel", "box"):
            for y, z in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                ax.plot([-length, length], [y, y], [z, z], **wall)
            for x in (-length, length):
                ax.plot([x] * 5, [-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1], **wall)
            xx, zz = np.meshgrid([-length, length], [-1, 1])
            ax.plot_surface(xx, np.full_like(xx, 1.0), zz, **face)
            ax.plot_surface(xx, zz, np.full_like(xx, -1.0), **face)
        elif name == "cylinder":
            for x in (-length, length):
                ax.plot(np.full_like(u, x), np.cos(u), np.sin(u), **wall)
            for angle in (np.pi / 2, -np.pi / 2):
                ax.plot([-length, length], [np.cos(angle)] * 2, [np.sin(angle)] * 2, **wall)
            xx, uu = np.meshgrid([-length, length], u)
            ax.plot_surface(xx, np.cos(uu), np.sin(uu), **face)
        else:
            for angle in (0, np.pi / 2):
                ax.plot(np.cos(u) * np.cos(angle), np.cos(u) * np.sin(angle), np.sin(u), **wall)
            ax.plot(np.cos(u), np.sin(u), 0 * u, **wall)
            uu, vv = np.meshgrid(u, np.linspace(0, np.pi, 30))
            ax.plot_surface(np.cos(uu) * np.sin(vv), np.sin(uu) * np.sin(vv), np.cos(vv), **face)
        ax.plot(*chain.T, color=t["series"][1], lw=1.1)
        ax.set(xlim=(-length, length), ylim=(-1, 1), zlim=(-1, 1))
        ax.view_init(elev=18, azim=-62)
        ax.set_title(LABELS[name], loc="center", y=0.98, fontsize=12)
        ax.text2D(0.5, 0.0, notes[name], transform=ax.transAxes, ha="center", color=t["muted"], fontsize=10)
    fig.subplots_adjust(left=0.0, right=1.0, top=0.95, bottom=0.03, wspace=0.0)
    fig.savefig(OUT / f"pores_{theme}.png", dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------- curves
def direct_labels(ax, x, curves, colors, ink, x_text, log=False):
    """Label each curve next to its right end, in ink, with a coloured dot carrying the identity."""
    for (name, y), color in zip(curves.items(), colors):
        ax.plot(x_text, y, "o", ms=6, color=color, clip_on=False)
        ax.annotate(name, (x_text, y), xytext=(8, 0), textcoords="offset points", va="center",
                    color=ink, fontsize=10, annotation_clip=False)


def figure_partition(theme, result, x):
    """K0 against Rg/d for the five pores: symbols from the package, lines Casassa's limit."""
    t = use(theme)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    grid = np.linspace(0.005, 1.0, 400)
    for ax, log in zip(axes, (False, True)):
        for name, color in zip(ORDER, t["series"]):
            ok = result.resolved[name] & (result.K[name] > (1e-4 if log else 0))
            ax.plot(grid, theory.casassa(name, grid), color=color, lw=1.4)
            ax.plot(x[ok][::1 if log else 2], result.K[name][ok][::1 if log else 2], "o", ms=4.5, color=color,
                    mec=t["surface"], mew=0.6, label=LABELS[name])
        ax.set_xlabel("$R_g\\,/\\,d$")
    axes[0].set(xlim=(0, 0.7), ylim=(0, 1), ylabel="partition coefficient $K_0$", title="Linear scale")
    axes[1].set(xlim=(0, 1), ylim=(1e-4, 1.5), yscale="log", title="Logarithmic scale")
    axes[0].legend(loc="upper right", title="1000 beads (symbols)\nlong-chain limit (lines)", alignment="left")
    fig.tight_layout()
    fig.savefig(OUT / f"partition_{theme}.png", dpi=110)
    plt.close(fig)


def figure_universality(theme, chains):
    """Slit: K0 against Rg/d spreads with chain length, against Rs/d it collapses in wide pores."""
    t = use(theme)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for (n, result), color in zip(chains.items(), t["series"]):
        label = f"N = {n}" + (" (rod)" if n == 2 else "")
        axes[0].plot(result.Rg_over_d, result.K["slit"], color=color, label=label)
        axes[1].plot(result.Rs_over_d, result.K["slit"], color=color, label=label)
    grid = np.linspace(0, 0.5, 50)
    axes[1].plot(grid, 1 - 2 * grid, color=t["ink"], lw=1.2, ls=(0, (4, 3)), label="$1 - 2R_s/d$")
    axes[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="$R_g\\,/\\,d$", ylabel="partition coefficient $K_0$",
                title="Against the radius of gyration")
    axes[1].set(xlim=(0, 1), xlabel="$R_s\\,/\\,d$", title="Against the steric exclusion radius")
    axes[0].legend(loc="upper right", title="slit")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / f"universality_{theme}.png", dpi=110)
    plt.close(fig)


def figure_ellipsoid(theme):
    """Hard ellipsoids: theory against CABS in the five pores, and spheroids in a cylinder."""
    t = use(theme)
    fig, axes_ = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    ax = axes_[0]
    shape = (1.0, 2.0, 3.5)
    rs = ellipsoid.steric_radius(shape)
    y = np.linspace(0.02, 0.62, 16)
    y_fine = np.linspace(0.005, 0.7, 150)
    cabs = cp.partition_coefficients_rigid(cp.ellipsoid_points(shape, 3000), rs / y, n_orientations=6000, seed=1)
    for name, color in zip(ORDER, t["series"]):
        ax.plot(y_fine, ellipsoid.partition(name, shape, rs / y_fine), color=color, lw=1.5)
        ax.plot(y, cabs.K[name], "o", ms=4.5, color=color, mec=t["surface"], mew=0.6, label=LABELS[name])
    ax.set(xlim=(0, 0.7), ylim=(0, 1), xlabel="$R_s\\,/\\,d$", ylabel="partition coefficient $K_0$",
           title="Ellipsoid with semi-axes 1 : 2 : 3.5")
    ax.legend(loc="upper right", title="theory (lines)\nCABS (symbols)", alignment="left")
    ax = axes_[1]
    lam = np.linspace(0.005, 1.0, 200)
    family = ((1.0, "sphere"), (2.0, "prolate, c/a = 2"), (1e-6, "flat disc"), (5.0, "prolate, c/a = 5"))
    for (ratio, label), color in zip(family, t["series"]):
        spheroid = (1.0, 1.0, ratio)
        ax.plot(lam, ellipsoid.cylinder(spheroid, 2 * ellipsoid.steric_radius(spheroid) / lam), color=color,
                label=f"{label}  ($C_2$ = {ellipsoid.roundness(spheroid):.2f})")
    ax.plot(lam, theory.rod("cylinder", 2 * lam), color=t["ink"], lw=1.4, ls=(0, (4, 3)), label="thin rod  ($C_2$ = 0)")
    ax.set(xlim=(0, 1), xlabel="$R_s\\,/\\,R_p$", title="Spheroids in a cylindrical pore (theory)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / f"ellipsoid_{theme}.png", dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------- animation
def animation_method(theme, ensemble, n_beads=300, seed=21, frames=44):
    """One conformation in a cylindrical pore that shrinks: where can the pore axis be?

    Left: the chain seen along the pore axis.  The pore axis may sit anywhere in the shaded
    region, the set of points within one pore radius of every bead.  Its area divided by the
    pore cross-section is this conformation's contribution to K0.  Right: that contribution
    and the average over all conformations and orientations, K0, against the pore diameter.
    """
    t = use(theme)
    chain = random_walk(n_beads, seed)[:, :2]
    chain -= chain.mean(axis=0)
    rs = ensemble.Rs
    lam_values = np.concatenate([np.linspace(0.42, 1.25, frames), np.linspace(1.25, 0.42, frames)[1:-1]])   # Rs / Rp
    corners = chain[ConvexHull(chain).vertices]         # only the hull of the projected chain matters
    half = 3.6 * rs                                     # half-width of the picture

    def farthest_bead(gx, gy):
        """Distance from each grid point to the farthest bead."""
        far = np.zeros_like(gx)
        for px, py in corners:
            far = np.maximum(far, np.hypot(gx - px, gy - py))
        return far

    g = np.linspace(-half, half, 420)
    gx, gy = np.meshgrid(g, g)
    farthest = farthest_bead(gx, gy)
    # the curve for this conformation, on a grid that scales with the pore
    lam_curve = np.linspace(0.01, 1.3, 130)
    unit = np.linspace(-1.05, 1.05, 500)
    ux, uy = np.meshgrid(unit, unit)
    single = np.array([(farthest_bead(ux * rs / lam, uy * rs / lam) < rs / lam).mean() * 2.1**2 / np.pi
                       for lam in lam_curve])
    lam_ens = 2 * ensemble.Rs_over_d
    order = np.argsort(lam_ens)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.4), gridspec_kw=dict(width_ratios=[1, 1.05]))
    ax.set(xlim=(-1.15 * half, 1.15 * half), ylim=(-1.5 * half, 1.02 * half), aspect="equal")
    ax.set_axis_off()
    ax.set_title("One conformation, seen along the pore axis", loc="left")
    ax.plot(*chain.T, color=t["series"][1], lw=0.9, zorder=3)
    centre = [0.0, 0.0]
    theta = np.linspace(0, 2 * np.pi, 200)
    pore, = ax.plot([], [], color=t["ink"], lw=1.6, zorder=4)
    note = ax.text(0.02, 0.07, "", transform=ax.transAxes, color=t["ink"], fontsize=10.5, va="bottom")
    ax.text(0.02, 0.0, "shaded: where the pore axis may be", transform=ax.transAxes, color=t["muted"], fontsize=9.5, va="bottom")
    region = [None]

    ax2.plot(lam_curve, single, color=t["series"][1], lw=1.6, label="this conformation, this view")
    ax2.plot(lam_ens[order], ensemble.K["cylinder"][order], color=t["series"][0], lw=2.4,
             label="$K_0$: average over all\nconformations and orientations")
    ax2.set(xlim=(0, 1.3), ylim=(0, 1), xlabel="$R_s\\,/\\,R_p$   (molecule size / pore radius)",
            ylabel="fraction of the pore cross-section", title="Every pore size from the same sample")
    ax2.legend(loc="upper right")
    marker_single, = ax2.plot([], [], "o", ms=8, color=t["series"][1], mec=t["surface"], mew=1.5, zorder=5)
    marker_k0, = ax2.plot([], [], "o", ms=8, color=t["series"][0], mec=t["surface"], mew=1.5, zorder=5)
    cursor = ax2.axvline(0, color=t["muted"], lw=0.8)
    fig.tight_layout()

    def draw(i):
        lam = lam_values[i]
        radius = rs / lam
        if region[0] is not None:
            region[0].remove()
        allowed = farthest < radius
        region[0] = ax.contourf(gx, gy, allowed.astype(float), levels=[0.5, 1.5], colors=[t["series"][0]], alpha=0.35, zorder=2)
        if allowed.any():                                # place the example pore at the middle of the allowed region
            centre[0], centre[1] = gx[allowed].mean(), gy[allowed].mean()
            pore.set_linestyle("-")
            fraction = np.interp(lam, lam_curve, single)
            note.set_text(f"pore radius $R_p$ = {radius / rs:.2f} $R_s$\nallowed fraction = {fraction:.2f}")
        else:
            pore.set_linestyle((0, (4, 3)))
            fraction = 0.0
            note.set_text(f"pore radius $R_p$ = {radius / rs:.2f} $R_s$\nthe chain does not fit")
        pore.set_data(centre[0] + radius * np.cos(theta), centre[1] + radius * np.sin(theta))
        marker_single.set_data([lam], [np.interp(lam, lam_curve, single)])
        marker_k0.set_data([lam], [np.interp(lam, lam_ens[order], ensemble.K["cylinder"][order])])
        cursor.set_xdata([lam, lam])
        return ()

    FuncAnimation(fig, draw, frames=len(lam_values)).save(OUT / f"method_{theme}.gif", writer=PillowWriter(fps=12), dpi=80)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    n = 1000
    x = np.linspace(0.02, 1.0, 50)
    long_chain = cp.partition_coefficients(n, cp.radius_of_gyration_fjc(n) / x, n_conformations=40_000, seed=1)
    chains = {}
    for beads, samples in ((2, 200_000), (3, 200_000), (10, 100_000), (100, 40_000)):
        ratio = np.linspace(0.005, 2.0 if beads <= 10 else 1.0, 120)
        chains[beads] = cp.partition_coefficients(beads, cp.radius_of_gyration_fjc(beads) / ratio, ["slit"],
                                                  n_conformations=samples, seed=beads)
    chains[1000] = long_chain
    n_anim = 300
    rs_guess = theory.rs_fjc_fit(n_anim)
    ensemble = cp.partition_coefficients(n_anim, 2 * rs_guess / np.linspace(0.005, 1.35, 90), ["cylinder"],
                                         n_conformations=40_000, seed=3)
    for theme in THEMES:
        figure_pores(theme)
        figure_partition(theme, long_chain, x)
        figure_universality(theme, chains)
        figure_ellipsoid(theme)
        animation_method(theme, ensemble, n_beads=n_anim)
    for path in sorted(OUT.iterdir()):
        print(f"{path.name:28s} {path.stat().st_size / 1e3:8.0f} kB")


if __name__ == "__main__":
    main()
