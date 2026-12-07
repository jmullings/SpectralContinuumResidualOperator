"""Exact 3-Ricci scalar of the gauge-wave metric, derived symbolically.

The convergence study in ``gauge_wave_convergence_experiment.py`` needs an R_3 reference
that is not a truncation, otherwise the measured order plateaus as soon as the finite
difference error drops below the neglected terms.  This script constructs the curvature
from first principles with sympy -- Christoffel symbols, then the Riemann/Ricci tensor,
then the trace against the inverse metric -- for

    gamma_ij = diag(1 + H, 1 - H, 1),   H = A sin(k z),

and checks the closed form the experiment imports.  Run it to re-derive, or to confirm the
reference has not drifted:

    python docs/experiments/ricci_derivation.py
"""

import sympy as sp


def main() -> sp.Expr:
    z, a, k = sp.symbols("z A k", real=True)
    h = a * sp.sin(k * z)
    gam = sp.diag(1 + h, 1 - h, 1)
    ginv = gam.inv()
    dim = 3

    # The metric depends on z alone, held in slot 2, so d/dx^c is non-zero only for c == 2.
    def d(expr, c):
        return sp.diff(expr, z) if c == 2 else sp.Integer(0)

    christoffel = [[[sp.Integer(0)] * dim for _ in range(dim)] for _ in range(dim)]
    for i in range(dim):
        for j in range(dim):
            for m in range(dim):
                s = sp.Integer(0)
                for n in range(dim):
                    s += ginv[i, n] * (d(gam[n, j], m) + d(gam[n, m], j) - d(gam[j, m], n))
                christoffel[i][j][m] = sp.simplify(s / 2)

    ricci = sp.zeros(dim, dim)
    for i in range(dim):
        for j in range(dim):
            t = sp.Integer(0)
            for n in range(dim):
                t += d(christoffel[n][i][j], n)
                t -= d(christoffel[n][i][n], j)
                for m in range(dim):
                    t += christoffel[n][n][m] * christoffel[m][i][j]
                    t -= christoffel[n][j][m] * christoffel[m][i][n]
            ricci[i, j] = sp.simplify(t)

    scalar = sp.simplify(sum(ginv[i, j] * ricci[i, j] for i in range(dim) for j in range(dim)))
    print("R_3 =", scalar)

    # The form the experiment imports; checked equal, not merely similar.
    s = sp.sin(k * z)
    closed = a**2 * k**2 * (3 * a**2 * s**4 + a**2 * s**2 - 7 * s**2 + 3) / (
        2 * (a * s - 1) ** 2 * (a * s + 1) ** 2
    )
    difference = sp.simplify(scalar - closed)
    if difference != 0:
        raise SystemExit(f"closed form disagrees with the derivation: {difference}")
    print("closed form matches the derivation exactly")
    print("series:", sp.series(scalar, a, 0, 3))
    return scalar


if __name__ == "__main__":
    main()
