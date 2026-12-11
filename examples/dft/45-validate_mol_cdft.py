# SPDX-License-Identifier: Apache-2.0
"""Run the stretched H2 spin scans or triplet O2 bond-gradient validation."""

import csv
import sys
from pathlib import Path

import numpy as np
from pyscf import dft, gto, scf

from pyscf.dft.ucdft import CDFT_UKS


OUT = Path(__file__).resolve().parent
CONSTRAINT_TOL = 1e-8


def configure(mf, xc, grid, grad_tol):
    mf.xc = xc
    mf.grids.atom_grid = grid
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = grad_tol
    mf.chkfile = None
    mf.max_cycle = 100
    if isinstance(mf, CDFT_UKS):
        mf.constraint_tol = CONSTRAINT_TOL
    return mf


def require_converged(mf, target):
    dm = mf.make_rdm1()
    residual = float(mf.constraint_values(dm)[0] - target)
    if not mf.converged or not abs(residual) <= CONSTRAINT_TOL:
        raise RuntimeError(f"SCF/constraint failure at {target}: "
                           f"{mf.converged=}, {residual=}, {mf.cycles=}, "
                           f"lambda={mf.v_lagrange}, energy={mf.e_tot}")
    return residual


def h2():
    mol = gto.M(atom="H 0 0 0; H 0 0 3.2", unit="Bohr", basis="6-31g",
                spin=0, verbose=0)

    def solve(target, solver, seed=None):
        mf = configure(CDFT_UKS(mol, spin_constraints=[[0], [target]]),
                       "pbe", (75, 302), 1e-8)
        if seed is not None:
            mf.v_lagrange = seed.v_lagrange.copy()
        if solver == "newton":
            mf = mf.newton()
        dm0 = seed.make_rdm1() if seed is not None else None
        mf.kernel(dm0=dm0)
        require_converged(mf, target)
        return mf

    targets = np.arange(-0.75, 0.751, 0.25)
    results = {}
    with (OUT / "h2_scan.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["solver", "direction", "target", "energy_Eh", "lambda_Eh",
                         "residual_e", "S2", "cycles"])
        for solver in ("nested", "newton"):
            for direction, points in (("forward", targets), ("reverse", targets[::-1])):
                seed = None
                for target in points:
                    mf = solve(target, solver, seed)
                    row = [solver, direction, target, mf.e_tot, mf.v_lagrange[0],
                           require_converged(mf, target), mf.spin_square()[0], mf.cycles]
                    print(*row)
                    writer.writerow(row)
                    fh.flush()
                    results[solver, direction, target] = seed = mf

    for a, b in ((("nested", "forward"), ("nested", "reverse")),
                 (("newton", "forward"), ("newton", "reverse")),
                 (("nested", "forward"), ("newton", "forward")),
                 (("nested", "reverse"), ("newton", "reverse"))):
        pairs = [(results[*a, m], results[*b, m]) for m in targets]
        print("AGREEMENT", a, b,
              max(abs(x.e_tot-y.e_tot) for x,y in pairs),
              max(abs(x.v_lagrange[0]-y.v_lagrange[0]) for x,y in pairs))
    for solver in ("nested", "newton"):
        pairs = [(results[solver, "forward", m], results[solver, "reverse", -m])
                 for m in targets]
        print("SPIN_REVERSAL", solver,
              max(abs(x.e_tot-y.e_tot) for x,y in pairs),
              max(abs(x.v_lagrange[0]+y.v_lagrange[0]) for x,y in pairs),
              max(abs(x.spin_square()[0]-y.spin_square()[0]) for x,y in pairs))

    with (OUT / "h2_multiplier.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["target", "step_e", "E_plus_Eh", "E_minus_Eh", "dE_dm_Eh",
                         "minus_lambda_nested_Eh", "minus_lambda_newton_Eh",
                         "residual_plus_e", "residual_minus_e"])
        for target in (-0.5, -0.25, 0.25, 0.5):
            ref = results["nested", "forward", target]
            for step in (1e-3, 5e-4):
                plus = solve(target + step, "nested", ref)
                minus = solve(target - step, "nested", ref)
                fd = (plus.e_tot - minus.e_tot)/(2*step)
                row = [target, step, plus.e_tot, minus.e_tot, fd,
                       -ref.v_lagrange[0],
                       -results["newton", "forward", target].v_lagrange[0],
                       require_converged(plus, target+step),
                       require_converged(minus, target-step)]
                writer.writerow(row)
                fh.flush()
                print("MULTIPLIER_FD", *row)


def o2():
    xc, grid = "b3lyp", (99, 590)
    mol = gto.M(atom="O 0 0 0; O 0 0 1.21", unit="Angstrom",
                basis="def2-tzvp", spin=2, verbose=0)
    auxbasis = "def2-tzvp-jkfit"
    ground = configure(dft.UKS(mol).density_fit(auxbasis=auxbasis), xc, grid, 1e-8)
    ground.kernel()
    if not ground.converged:
        raise RuntimeError("Unconstrained triplet SCF failed.")
    probe = CDFT_UKS(mol, spin_constraints=[[0], [1.0]])
    natural = float(probe.constraint_values(ground.make_rdm1())[0])
    target = natural + 0.03
    print("TRIPLET_UKS", ground.e_tot, ground.spin_square()[0], "natural", natural,
          "target", target)

    def point(geom, seed, density=None):
        mf = configure(CDFT_UKS(geom, spin_constraints=[[0], [target]]).density_fit(
            auxbasis=auxbasis), xc, grid, 1e-8)
        if isinstance(seed, CDFT_UKS):
            mf.v_lagrange = seed.v_lagrange.copy()
        mf.kernel(dm0=seed.make_rdm1() if density is None else density)
        require_converged(mf, target)
        return mf

    center = point(mol, ground)
    grad = center.nuc_grad_method()
    grad.grid_response = True
    xyz = grad.kernel()
    # Move both nuclei symmetrically, so dE/dR = (gB_z - gA_z)/2.
    analytic = 0.5*(xyz[1, 2]-xyz[0, 2])
    print("TRIPLET_CDFT", center.e_tot, center.spin_square()[0], center.v_lagrange[0],
          require_converged(center, target), "analytical_dE_dR", analytic)
    print("CARTESIAN_GRADIENT", xyz.tolist())
    coords = mol.atom_coords()
    with (OUT / "o2_bond_gradient.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["step_Bohr", "side", "energy_Eh", "residual_e", "lambda_Eh",
                         "S2", "SCF_cycles"])
        writer.writerow([0, 0, center.e_tot, require_converged(center, target),
                         center.v_lagrange[0], center.spin_square()[0], center.cycles])
        for step in (1e-3, 5e-4):
            energies = []
            for sign in (-1, 1):
                displaced = coords.copy()
                displaced[:, 2] += np.array([-0.5, 0.5]) * sign * step
                geom = mol.set_geom_(displaced, unit="Bohr", inplace=False)
                guess = scf.addons.project_dm_nr2nr(mol, center.make_rdm1(), geom)
                mf = point(geom, center, density=guess)
                energies.append(mf.e_tot)
                row = [step, sign, mf.e_tot, require_converged(mf, target),
                       mf.v_lagrange[0], mf.spin_square()[0], mf.cycles]
                writer.writerow(row)
                fh.flush()
                print("TRIPLET_POINT", *row)
            fd = (energies[1]-energies[0])/(2*step)
            print("TRIPLET_FD", step, fd, "abs_error", abs(fd-analytic))


if __name__ == "__main__":
    {"h2": h2, "o2": o2}[sys.argv[1]]()
