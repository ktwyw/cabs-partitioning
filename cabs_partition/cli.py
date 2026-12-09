"""Command-line interface:  python -m cabs_partition --help"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from .chains import radius_of_gyration_fjc
from .estimator import partition_coefficients
from .geometry import GEOMETRIES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cabs-partition",
        description="Equilibrium partition coefficients K0 of a freely jointed chain in a slit, "
                    "square channel, cubic box, cylindrical pore and spherical cavity (CABS method).",
        epilog="The pore size d is the slit width, the side of the channel or box, or the DIAMETER "
               "of the cylinder or sphere, in the unit of the bond length (1 unless --bond is given). "
               "Standard errors are printed with --errors and always written to the CSV file.",
    )
    parser.add_argument("-N", "--beads", type=int, required=True,
                        help="number of beads N (the chain has N - 1 bonds; N = 2 is a rigid rod)")
    parser.add_argument("-g", "--geometry", nargs="+", action="extend", choices=("all",) + GEOMETRIES,
                        help="pore geometries (default: all five)")
    size = parser.add_mutually_exclusive_group(required=True)
    size.add_argument("-d", "--sizes", type=float, nargs="+", metavar="D", help="explicit list of pore sizes d")
    size.add_argument("--rg-over-d", type=float, nargs=2, metavar=("MIN", "MAX"),
                      help="range of Rg/d, with the exact Rg of the chain; use with --points")
    parser.add_argument("--points", type=int, default=40,
                        help="number of pore sizes in the --rg-over-d range (default 40)")
    parser.add_argument("-n", "--conformations", type=float, default=1e5,
                        help="number of bulk conformations (default 1e5)")
    parser.add_argument("--orientations", type=int, default=2, help="orientations per conformation (default 2)")
    parser.add_argument("--bond", type=float, default=1.0, help="bond length b (default 1)")
    parser.add_argument("--aspect", type=float, nargs=2, default=(1.0, 1.0), metavar=("A1", "A2"),
                        help="channel d x A1 d and box d x A1 d x A2 d (default 1 1)")
    parser.add_argument("--seed", type=int, default=None, help="random seed for reproducible output")
    parser.add_argument("--blocks", type=int, default=10, help="blocks for the error estimate (default 10)")
    parser.add_argument("--workers", type=int, default=1, help="number of processes (default 1)")
    parser.add_argument("-e", "--errors", action="store_true", help="also print the standard errors")
    parser.add_argument("-o", "--out", default=None, help="write the table, with errors, to this CSV file")
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    chosen = args.geometry or ["all"]
    names = GEOMETRIES if "all" in chosen else tuple(dict.fromkeys(chosen))
    if args.out and not os.path.isdir(os.path.dirname(os.path.abspath(args.out))):
        parser.error(f"the folder for --out does not exist: {args.out}")
    if not np.isfinite(args.conformations) or args.conformations < 1 or args.conformations != int(args.conformations):
        parser.error("--conformations must be a positive whole number")
    try:
        if args.sizes is not None:
            sizes = np.array(args.sizes)
        else:
            lo, hi = args.rg_over_d
            if not 0 < lo < hi:
                parser.error("--rg-over-d needs 0 < MIN < MAX")
            if args.points < 2:
                parser.error("--points must be at least 2")
            if args.beads < 2 or args.bond <= 0:
                parser.error("--beads must be at least 2 and --bond positive")
            sizes = radius_of_gyration_fjc(args.beads, args.bond) / np.linspace(lo, hi, args.points)
        result = partition_coefficients(
            args.beads, sizes, names, n_conformations=int(args.conformations),
            n_orientations=args.orientations, bond_length=args.bond, aspect=tuple(args.aspect),
            seed=args.seed, n_blocks=args.blocks, workers=args.workers,
        )
    except ValueError as error:
        parser.error(str(error))
    print(result.summary())
    header, rows = result.table()
    keep = [i for i, name in enumerate(header)
            if not name.startswith("fits_") and (args.errors or not name.startswith("err_"))]
    print()
    print("  ".join(f"{header[i]:>12s}" for i in keep).rstrip())
    for j, row in enumerate(rows):
        cells = []
        for i in keep:
            flag = " "
            if header[i].startswith("K_") and not result.resolved[header[i][2:]][j]:
                flag = "*"
            cells.append(f"{row[i]:>11.5g}{flag}")
        print("  ".join(cells).rstrip())
    if any((~mask).any() for mask in result.resolved.values()):
        print(f"\n* fewer than {result.min_fits} sampled conformations fitted: not resolved "
              "(increase --conformations, unless the pore is too small for the chain at all)")
    if args.out:
        try:
            result.save_csv(args.out)
        except OSError as error:
            parser.error(f"could not write {args.out}: {error}")
        print(f"\ntable with standard errors written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
