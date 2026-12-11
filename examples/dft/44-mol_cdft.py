# SPDX-License-Identifier: Apache-2.0
"""CPU reproduction of the GPU4PySCF molecular CDFT water example.

From the repository root:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/dft/44-mol_cdft.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/dft/44-mol_cdft.py --optimize

Verified with Python 3.13.11, PySCF 2.15.1, NumPy 2.5.1, and SciPy 1.18.0.
The optional optimizer uses geomeTRIC 1.1.1. The official example supplies
the initial geometry, constraints, grid, and reference single-point results:
https://github.com/pyscf/gpu4pyscf/blob/d8f6701925192ce86b44b1d5caf91c1044d7a0e7/examples/dft/44-mol_cdft.py
"""

import argparse

import numpy as np
from pyscf import gto

from pyscf.dft.ucdft import CDFT_UKS


WATER = "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587"
TARGETS = [8.1, 0.95]
CONSTRAINT_TOL = 1e-8
PENALTY_WEIGHT = 10


def make_method(mol, method="lagrange"):
    mf = CDFT_UKS(mol, charge_constraints=[[0, 1], TARGETS], method=method,
                  penalty_weight=PENALTY_WEIGHT)
    mf.xc = "b3lyp"
    mf.grids.atom_grid = (99, 590)
    mf.chkfile = None
    if method == "lagrange":
        mf.conv_tol = 1e-10
        mf.conv_tol_grad = 1e-7
        mf.constraint_tol = CONSTRAINT_TOL
    return mf


def check_lagrange(mf):
    residual = np.max(np.abs(mf.constraint_values() - TARGETS))
    if not mf.converged or not residual <= CONSTRAINT_TOL:
        raise RuntimeError(f"CDFT did not converge. Maximum residual: {residual:.3e} e")
    return residual


def optimize_geometry(mol):
    from pyscf.geomopt import geometric_solver

    gradient = make_method(mol).nuc_grad_method()
    gradient.grid_response = True

    def check_step(env):
        mf = env["g_scanner"].base
        print(f"Geometry evaluation {env['self'].cycle}: "
              f"DFT energy {mf.e_tot:.12f} Eh, "
              f"maximum constraint residual {check_lagrange(mf):.3e} e")

    converged, final_mol = geometric_solver.kernel(
        gradient, callback=check_step, assert_convergence=True, maxsteps=30,
        convergence_energy=1e-8, convergence_grms=1e-4, convergence_gmax=2e-4,
        convergence_drms=1e-3, convergence_dmax=2e-3)
    if not converged:
        raise RuntimeError("H2O geometry optimization did not converge.")

    final = make_method(final_mol)
    final.kernel()
    residual = check_lagrange(final)
    gradient = final.nuc_grad_method()
    gradient.grid_response = True
    atomic_norms = np.linalg.norm(gradient.kernel(), axis=1)
    print(f"Optimized DFT energy: {final.e_tot:.12f} Eh")
    print(f"Final gradient RMS/max: {np.sqrt(np.mean(atomic_norms**2)):.3e}/"
          f"{np.max(atomic_norms):.3e} Eh/Bohr")
    print(f"Final constraint residual: {residual:.3e} e")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--optimize", action="store_true",
                        help="also run the Lagrange CDFT geometry optimization with geomeTRIC")
    args = parser.parse_args()
    mol = gto.M(atom=WATER, basis="6-31g", unit="Angstrom", spin=0,
                charge=0, verbose=0)

    mf = make_method(mol)
    mf.kernel()
    residual = check_lagrange(mf)
    print(f"Lagrange DFT energy: {mf.e_tot:.12f} Eh")
    print(f"Maximum constraint residual: {residual:.3e} e")
    print(f"MINAO populations (O, H1, H2): {mf.get_all_atom_populations()}")
    print("Analytic gradient at the reference geometry (Eh/Bohr):")
    print(mf.nuc_grad_method().kernel())

    penalty = make_method(mol, method="penalty").newton_penalty()
    objective = penalty.kernel()
    if not penalty.converged:
        raise RuntimeError("Quadratic-penalty SOSCF did not converge.")
    residual = penalty.constraint_values() - TARGETS
    penalty_energy = PENALTY_WEIGHT * (residual @ residual)
    print(f"Penalty objective (DFT + quadratic penalty): {objective:.12f} Eh")
    print(f"DFT energy of the penalty solution: {objective - penalty_energy:.12f} Eh")
    print(f"Penalty constraint residuals (O, H1): {residual} e")

    if args.optimize:
        optimize_geometry(mol)


if __name__ == "__main__":
    main()
