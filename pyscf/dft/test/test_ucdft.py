# SPDX-License-Identifier: Apache-2.0
"""Small molecular regressions based on GPU4PySCF's official CDFT tests."""

import unittest

import numpy as np
from pyscf import dft, gto

from pyscf.dft.ucdft import CDFT_UKS


H2O = "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587"


class MolecularCDFTTests(unittest.TestCase):
    def test_constrained_ghost_atoms_are_rejected_before_projection(self):
        ghost = gto.M(atom="H 0 0 0; Ghost-H 0 0 0.5; H 0 0 1",
                      basis="sto-3g", verbose=0)
        for constraint in ([[2], [1.0]], [["2 H 1s"], [1.0]]):
            with self.subTest(constraint=constraint):
                with self.assertRaisesRegex(NotImplementedError, "ghost atoms"):
                    CDFT_UKS(ghost, charge_constraints=constraint)
        self.assertEqual(CDFT_UKS(ghost).build_projectors(), [])

        mol = gto.M(atom="H 0 0 0; H 0 0 1", basis="sto-3g", verbose=0)
        mf = CDFT_UKS(mol, spin_constraints=[[1], [0.2]])
        for method in (mf, mf.density_fit(), mf.newton()):
            with self.subTest(method=type(method).__name__):
                with self.assertRaisesRegex(NotImplementedError, "ghost atoms"):
                    method.reset(ghost)
                self.assertIs(method.mol, mol)

    def test_constrained_nuclear_hessian_is_rejected(self):
        mol = gto.M(atom="H 0 0 0; H 0 0 1", basis="sto-3g", verbose=0)
        for name in ("lagrange", "penalty"):
            mf = CDFT_UKS(mol, charge_constraints=[[0], [1.2]], method=name)
            for method in (mf, mf.density_fit(), mf.newton(),
                           mf.density_fit().newton(), mf.newton().density_fit()):
                with self.subTest(name=name, method=type(method).__name__):
                    with self.assertRaisesRegex(NotImplementedError, "nuclear Hessians"):
                        method.Hessian()

        mf = CDFT_UKS(mol)
        self.assertIs(mf.Hessian().base, mf)
        fitted = mf.density_fit()
        self.assertIs(fitted.Hessian().base, fitted)

    def test_unconstrained_matches_ordinary_uks(self):
        mol = gto.M(atom=H2O, basis="def2-svp", spin=0, verbose=0)
        reference = dft.UKS(mol)
        constrained = CDFT_UKS(mol)
        for mf in (reference, constrained):
            mf.xc = "b3lyp"
            mf.grids.atom_grid = (50, 194)
            mf.conv_tol = 1e-10
        self.assertAlmostEqual(reference.kernel(), constrained.kernel(), places=10)

    def test_canonical_orbitals_and_minao_populations(self):
        mol = gto.M(atom=H2O, basis="6-31g", spin=0, verbose=0)
        mf = CDFT_UKS(mol, charge_constraints=[[0, 1], [8.1, 0.95]])
        mf.xc = "b3lyp"
        mf.grids.atom_grid = (50, 194)
        mf.conv_tol = 1e-10
        mf.constraint_tol = 1e-8
        mf.kernel()
        self.assertTrue(mf.converged)
        dm = mf.make_rdm1()
        energy, coeff = mf.get_canonical_mo(dm)
        fock = mf.get_hcore() + mf.get_veff(mol, dm)
        overlap = mf.get_ovlp()
        for spin in range(2):
            np.testing.assert_allclose(fock[spin] @ coeff[spin],
                                       overlap @ coeff[spin] * energy[spin],
                                       atol=1e-9, rtol=0)
        pops = mf.get_all_atom_populations(dm)
        self.assertEqual(len(pops), mol.natm)
        np.testing.assert_allclose(pops[:2], [8.1, 0.95], atol=1e-8, rtol=0)
        before = mf.mo_energy.copy()
        mf.analyze(verbose=0)
        np.testing.assert_array_equal(mf.mo_energy, before)
        np.testing.assert_allclose(mf.atom_populations, pops, atol=0, rtol=0)

    def test_official_water_geometry_optimization(self):
        try:
            from pyscf.geomopt import geometric_solver
        except ImportError:
            self.skipTest("optional geomeTRIC optimizer is not installed")
        mol = gto.M(atom=H2O, basis="6-31g", spin=0, verbose=0)
        targets = [8.1, 0.95]

        def make_method(geometry):
            mf = CDFT_UKS(geometry, charge_constraints=[[0, 1], targets])
            mf.xc = "b3lyp"
            mf.grids.atom_grid = (99, 590)
            mf.conv_tol = 1e-10
            mf.conv_tol_grad = 1e-7
            mf.constraint_tol = 1e-8
            mf.max_cycle = 100
            return mf

        mf = make_method(mol)
        gradient = mf.nuc_grad_method()
        gradient.grid_response = True
        steps = 0

        def check_step(envs):
            nonlocal steps
            base = envs["g_scanner"].base
            self.assertTrue(base.converged, "electronic SCF failed during optimization")
            residual = base.constraint_values(base.make_rdm1()) - targets
            self.assertLessEqual(np.max(np.abs(residual)), base.constraint_tol)
            steps += 1

        converged, optimized = geometric_solver.kernel(
            gradient, assert_convergence=True, callback=check_step, maxsteps=30,
            convergence_energy=1e-8, convergence_grms=1e-4,
            convergence_gmax=2e-4, convergence_drms=1e-3,
            convergence_dmax=2e-3)
        self.assertTrue(converged)
        self.assertGreater(steps, 1)
        final_mf = make_method(optimized)
        final_mf.kernel()
        self.assertTrue(final_mf.converged)
        self.assertAlmostEqual(final_mf.e_tot, -76.3081701301, delta=2e-8)
        np.testing.assert_allclose(final_mf.constraint_values(), targets,
                                   atol=final_mf.constraint_tol, rtol=0)
        final_gradient = final_mf.nuc_grad_method()
        final_gradient.grid_response = True
        grad = final_gradient.kernel()
        self.assertLess(np.max(np.abs(grad)), 2e-4)
        self.assertLess(np.sqrt(np.mean(grad**2)), 1e-4)

    def test_water_mixed_charge_spin_constraints(self):
        mol = gto.M(atom=H2O, basis="def2-tzvp", spin=0, verbose=0)
        mf = CDFT_UKS(
            mol,
            charge_constraints=[[0], [8.1]],
            spin_constraints=[[0], [0.2]],
        ).density_fit(auxbasis="def2-tzvp-jkfit")
        mf.xc = "b3lyp"
        mf.grids.atom_grid = (75, 302)
        mf.conv_tol = 1e-9
        mf.constraint_tol = 2e-6
        energy = mf.kernel()
        values = mf.constraint_values()
        self.assertTrue(mf.converged)
        np.testing.assert_allclose(values, [8.1, 0.2], atol=2e-6, rtol=0)
        self.assertTrue(np.isfinite(energy))
        np.testing.assert_allclose(mf.get_constraint_potential()[0],
                                   mf.v_lagrange[0] * mf.build_projectors()[0] +
                                   mf.v_lagrange[1] * mf.build_projectors()[1])
        np.testing.assert_allclose(mf.get_constraint_potential()[1],
                                   mf.v_lagrange[0] * mf.build_projectors()[0] -
                                   mf.v_lagrange[1] * mf.build_projectors()[1])

    def test_official_water_minao_baseline(self):
        mol = gto.M(atom=H2O, basis="def2-tzvp", spin=0, verbose=0)
        mf = CDFT_UKS(
            mol, charge_constraints=[[[0], [1]], [8.1, 0.95]])
        mf = mf.density_fit(auxbasis="def2-tzvp-jkfit")
        mf.xc = "b3lyp"
        mf.grids.atom_grid = (99, 590)
        mf.conv_tol = 1e-8
        mf.max_cycle = 100
        solver = mf.newton()
        mf.kernel()
        self.assertTrue(mf.converged)
        self.assertAlmostEqual(mf.e_tot, -76.364007406852, delta=3e-8)
        np.testing.assert_allclose(mf.constraint_values(), [8.1, 0.95], atol=1e-6)
        np.testing.assert_allclose(mf.mo_energy[0][4:6],
                                   [-0.123407786265, 0.058274316958], atol=1e-6)
        np.testing.assert_allclose(mf.v_lagrange,
                                   [0.31278893, -0.05760844], atol=1e-4)

        self.assertAlmostEqual(solver.kernel(), mf.e_tot, delta=3e-8)
        self.assertTrue(solver.converged)
        self.assertGreater(solver.cycles, 0)
        np.testing.assert_allclose(solver.constraint_values(), [8.1, 0.95],
                                   atol=solver.constraint_tol, rtol=0)
        np.testing.assert_allclose(solver.mo_energy[0][4:6],
                                   [-0.123407786265, 0.058274316958], atol=1e-6, rtol=0)
        np.testing.assert_allclose(solver.v_lagrange, mf.v_lagrange, atol=1e-4, rtol=0)

    def test_stretched_oxygen_spin_constraint(self):
        mol = gto.M(atom="O 0 0 0; O 0 0 8", basis="def2-tzvp", spin=0, verbose=0)
        atom = gto.M(atom="O 0 0 0", basis="def2-tzvp", spin=2, verbose=0)
        atom_mf = dft.UKS(atom).density_fit(auxbasis="def2-tzvp-jkfit")
        atom_mf.xc = "b3lyp"
        atom_mf.grids.atom_grid = (99, 590)
        atom_energy = atom_mf.kernel()

        mf = CDFT_UKS(mol, spin_constraints=[[0], [2.001657]]).density_fit(
            auxbasis="def2-tzvp-jkfit")
        mf.xc = "b3lyp"
        mf.grids.atom_grid = (99, 590)
        mf.conv_tol = 1e-9
        mf.constraint_tol = 2e-6
        solver = mf.newton()
        # Simulate a final-density check just outside tolerance once, then let
        # the real constraint value drive the continuation pass.
        constraint_values = mf.constraint_values
        final_checks = 0

        def miss_first_final_check(dm=None):
            nonlocal final_checks
            values = constraint_values(dm)
            if dm is None and final_checks == 0:
                final_checks += 1
                return values + 1e-4
            return values

        mf.constraint_values = miss_first_final_check
        energy = mf.kernel()
        self.assertTrue(mf.converged)
        self.assertAlmostEqual(mf.constraint_values()[0], 2.001657, delta=2e-6)
        self.assertLess(abs(energy - 2 * atom_energy), 1e-4)
        self.assertEqual(final_checks, 1)
        self.assertGreater(mf.constraint_cycles, 1)
        self.assertLessEqual(mf.constraint_cycles, mf.constraint_max_cycle)

        self.assertAlmostEqual(solver.kernel(), energy, delta=1e-6)
        self.assertTrue(solver.converged)
        self.assertGreater(solver.cycles, 0)
        self.assertAlmostEqual(solver.constraint_values()[0], 2.001657,
                               delta=solver.constraint_tol)
        np.testing.assert_allclose(solver.v_lagrange, mf.v_lagrange, atol=1e-4, rtol=0)

    def test_water_orbital_label_and_atom_group(self):
        mol = gto.M(atom=H2O, basis="def2-svp", spin=0, verbose=0)
        mf = CDFT_UKS(mol, charge_constraints=[["0 O 2pz"], [1.2]])
        mf.xc = "b3lyp"
        mf.grids.atom_grid = (50, 194)
        mf.conv_tol = 1e-9
        mf.constraint_tol = 2e-6
        mf.kernel()
        self.assertTrue(mf.converged)
        self.assertAlmostEqual(mf.constraint_values()[0], 1.2, delta=2e-6)

        group_mf = CDFT_UKS(mol, charge_constraints=[[[1, 2]], [1.5]])
        group_mf.xc = "b3lyp"
        group_mf.grids.atom_grid = (50, 194)
        group_mf.conv_tol = 1e-9
        group_mf.constraint_tol = 2e-6
        group_mf.kernel()
        self.assertTrue(group_mf.converged)
        self.assertAlmostEqual(group_mf.constraint_values()[0], 1.5, delta=2e-6)

    def test_water_charge_penalty(self):
        mol = gto.M(atom=H2O, basis="def2-tzvp", spin=0, verbose=0)
        mf = CDFT_UKS(
            mol,
            charge_constraints=[[[0], [1]], [8.1, 0.95]],
            method="penalty",
            penalty_weight=10,
        ).density_fit(auxbasis="def2-tzvp-jkfit")
        mf.xc = "b3lyp"
        mf.grids.atom_grid = (99, 590)
        mf.conv_tol = 1e-8
        mf.max_cycle = 100
        mf = mf.newton_penalty()
        energy = mf.kernel()
        self.assertTrue(mf.converged)
        np.testing.assert_allclose(mf.constraint_values(), [8.1, 0.95], atol=0.03, rtol=0)
        self.assertTrue(np.isfinite(energy))

    def test_official_water_penalty_example(self):
        mol = gto.M(atom=H2O, basis="6-31g", spin=0, verbose=0)
        mf = CDFT_UKS(mol, charge_constraints=[[0, 1], [8.1, 0.95]],
                      method="penalty", penalty_weight=10)
        mf.xc = "b3lyp"
        mf.grids.atom_grid = (99, 590)
        solver = mf.newton_penalty()
        objective = solver.kernel()
        self.assertTrue(solver.converged)
        residual = solver.constraint_values() - [8.1, 0.95]
        np.testing.assert_array_less(np.abs(residual), [0.03, 0.005])
        # GPU4PySCF's example reports the electronic structure energy.
        dft_energy = objective - solver.penalty_weight * (residual @ residual)
        self.assertAlmostEqual(dft_energy, -76.2955818883445, delta=1e-6)

    def test_official_water_minao_gradient(self):
        mol = gto.M(atom=H2O, basis="6-31g", spin=0, verbose=0)
        targets = [8.1, 0.95]

        def solve(geometry, density=None):
            mf = CDFT_UKS(geometry, charge_constraints=[[0, 1], targets])
            mf.xc = "b3lyp"
            mf.grids.atom_grid = (99, 590)
            mf.conv_tol = 1e-12
            mf.conv_tol_grad = 1e-8
            mf.constraint_tol = 1e-9
            mf.kernel(dm0=density)
            self.assertTrue(mf.converged)
            np.testing.assert_allclose(mf.constraint_values(), targets,
                                       atol=mf.constraint_tol, rtol=0)
            return mf

        mf = solve(mol)
        grad = mf.nuc_grad_method()
        # GPU4PySCF examples/dft/44-mol_cdft.py, in Hartree/Bohr.
        reference = np.array([
            [0.0, -0.0150321699, 0.1229336008],
            [0.0, 0.0811590504, -0.0672953529],
            [0.0, -0.0661268790, -0.0556389656],
        ])
        grad.grid_response = False
        np.testing.assert_allclose(grad.kernel(), reference, atol=1e-7, rtol=0)

        # The finite difference differentiates the moving DFT integration grid.
        grad.grid_response = True
        analytic = grad.kernel()
        step = 1e-3  # Bohr
        coords = mol.atom_coords()
        density = mf.make_rdm1()
        numerical = np.zeros_like(analytic)
        for index in np.ndindex(coords.shape):
            with self.subTest(atom=index[0], axis=index[1]):
                offset = np.zeros_like(coords)
                offset[index] = step
                plus = mol.set_geom_(coords + offset, unit="Bohr", inplace=False)
                minus = mol.set_geom_(coords - offset, unit="Bohr", inplace=False)
                numerical[index] = (solve(plus, density).e_tot - solve(minus, density).e_tot) / (
                    2 * step)
        np.testing.assert_allclose(analytic, numerical, atol=3e-7, rtol=0)

    def test_density_fitted_newton_gradient_with_spin_constraint(self):
        mol = gto.M(atom=H2O, basis="6-31g", spin=0, verbose=0)

        def solve(geometry, density=None):
            mf = CDFT_UKS(geometry, charge_constraints=[[0], [8.1]],
                          spin_constraints=[[0], [0.2]]).density_fit().newton()
            mf.xc = "b3lyp"
            mf.grids.atom_grid = (75, 302)
            mf.conv_tol = 1e-11
            mf.conv_tol_grad = 1e-8
            mf.constraint_tol = 1e-9
            mf.kernel(dm0=density)
            self.assertTrue(mf.converged)
            np.testing.assert_allclose(mf.constraint_values(), [8.1, 0.2],
                                       atol=mf.constraint_tol, rtol=0)
            return mf

        mf = solve(mol)
        grad = mf.Gradients()
        grad.grid_response = True
        analytic = grad.kernel(atmlst=[1])
        self.assertEqual(analytic.shape, (1, 3))
        step = 1e-3
        coords = mol.atom_coords()
        offset = np.zeros_like(coords)
        offset[1, 1] = step
        density = mf.make_rdm1()
        plus = solve(mol.set_geom_(coords + offset, unit="Bohr", inplace=False), density)
        minus = solve(mol.set_geom_(coords - offset, unit="Bohr", inplace=False), density)
        numerical = (plus.e_tot - minus.e_tot) / (2 * step)
        self.assertAlmostEqual(analytic[0, 1], numerical, delta=3e-7)


class PenaltyDensityTests(unittest.TestCase):
    def setUp(self):
        mol = gto.M(atom="H 0 0 0; H 0.2 0.1 1.4", unit="Bohr",
                    basis="sto-3g", verbose=0)
        self.mf = CDFT_UKS(mol, charge_constraints=[[0], [1.2]],
                          spin_constraints=[[0], [0.25]], method="penalty",
                          penalty_weight=2)
        self.mf.xc = "LDA,VWN"
        self.mf.grids.atom_grid = (10, 38)
        self.overlap = self.mf.get_ovlp()
        eigenvalues, vectors = np.linalg.eigh(self.overlap)
        self.orbitals = (vectors / np.sqrt(eigenvalues)).T
        self.dm = np.array([np.outer(orbital, orbital) for orbital in self.orbitals])

    def test_charge_and_spin_penalty_orbital_derivatives(self):
        potential = self.mf.get_penalty_potential(self.dm)

        def penalty_energy(density):
            residual = self.mf.constraint_values(density) - [1.2, 0.25]
            return 2 * (residual @ residual)

        step = 1e-4
        for spin in (0, 1):
            with self.subTest(spin=spin):
                occupied, virtual = self.orbitals[[spin, 1 - spin]]
                tangent = np.outer(occupied, virtual) + np.outer(virtual, occupied)
                expected = np.einsum("ij,ji->", potential[spin], tangent)
                energies = []
                for angle in (step, -step):
                    orbital = np.cos(angle) * occupied + np.sin(angle) * virtual
                    density = self.dm.copy()
                    density[spin] = np.outer(orbital, orbital)
                    energies.append(penalty_energy(density))
                numerical = (energies[0] - energies[1]) / (2 * step)
                self.assertAlmostEqual(numerical, expected, delta=3e-7)

        charge_projector = self.mf.build_projectors()[0]
        charge_error = self.mf.constraint_values(self.dm)[0] - 1.2
        np.testing.assert_allclose(potential.sum(axis=0), 8 * charge_error * charge_projector,
                                   atol=1e-13, rtol=0)

    def test_penalty_fock_damping_and_level_shift(self):
        dm = self.dm.copy()
        raw = self.mf.get_fock(dm=dm)
        previous = self.mf.get_fock(dm=dm[::-1].copy())
        damping, shift = 0.2, 0.3
        actual = self.mf.get_fock(dm=dm, cycle=0, diis=None, diis_start_cycle=3,
                                   damp_factor=damping, level_shift_factor=shift,
                                   fock_last=previous)
        overlap = self.overlap
        expected = ((1 - damping) * raw + damping * previous
                    + shift * (overlap - overlap @ self.dm @ overlap))
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(dm, self.dm)


if __name__ == "__main__":
    unittest.main()
