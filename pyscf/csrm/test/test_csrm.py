# SPDX-License-Identifier: Apache-2.0
"""Regression tests for molecular static population response."""
import unittest
from unittest.mock import patch
import numpy as np
from pyscf import gto, scf, dft
from pyscf.csrm import (PopulationSpace, calculate, finite_field, analyze, frozen_response,
                        transition_completeness, analyze_frozen)
from pyscf.csrm.response import orbital_stability, density_conservation
from pyscf.dft.ucdft import CDFT_UKS


def reference(atom, basis, spin=0, xc=None, unit="Angstrom"):
    mol = gto.M(atom=atom, basis=basis, spin=spin, unit=unit, verbose=0)
    mf = scf.UHF(mol) if xc is None else dft.UKS(mol, xc=xc)
    if xc is not None:
        mf.grids.level = 1
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-9
    mf.max_cycle = 150
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("Reference SCF failed")
    return mf


class MolecularResponseTests(unittest.TestCase):
    def test_solver_failure_is_not_a_response(self):
        mf = reference("C 0 0 0; N 0 0 1.17", "6-31g", spin=1)
        space = PopulationSpace.from_groups(mf.mol, [0, 1])
        with self.assertRaisesRegex(RuntimeError, "source column 0"):
            calculate(mf, space, source_indices=[0], maxiter=1)
        for bad in (lambda b: np.zeros_like(b), lambda b: np.full_like(b, np.nan)):
            with patch("pyscf.csrm.response.minres", side_effect=lambda h, b, **kw: (bad(b), 0)):
                with self.assertRaisesRegex(RuntimeError, "source column 0"):
                    calculate(mf, space, source_indices=[0])
        with self.assertRaises(ValueError):
            analyze(np.eye(2), np.full((2, 2), np.nan))

    def test_frozen_response_in_original_coordinates(self):
        mf = reference("O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", "6-31g")
        space = PopulationSpace.from_groups(mf.mol, [0, 1, 2])
        chi = calculate(mf, space).chi
        result = frozen_response(chi, [0, 1], [2, 3, 4, 5])
        expected = chi[:2, :2] - chi[:2, 2:] @ np.linalg.pinv(
            chi[2:, 2:], rcond=1e-10) @ chi[2:, :2]
        np.testing.assert_allclose(result, expected, atol=1e-8)

    def check_response(self, mf, atol=1e-4):
        space = PopulationSpace.from_groups(mf.mol, list(range(mf.mol.natm)))
        n = len(space.operators)
        result = calculate(mf, space, transitions=True, ao_density=True)
        self.assertTrue(np.all(result.solver_info == 0))
        self.assertLess(np.max(result.residuals), 1e-7)
        np.testing.assert_allclose(result.chi, result.chi.T, atol=1e-8)
        np.testing.assert_allclose(result.chi0, result.bare_terms.sum(axis=0), atol=1e-10)
        np.testing.assert_allclose(density_conservation(mf.mol, result.dm1), 0, atol=1e-10)
        self.assertLess(transition_completeness(mf, space), 1e-8)
        self.assertEqual(len(result.transitions), len(result.transition_gaps))
        for i in range(min(n, 2)):
            field = np.eye(n)[i]
            fd, dm = finite_field(mf, space, field, step=1e-4,
                                  conv_tol=1e-14, conv_tol_grad=1e-10)
            np.testing.assert_allclose(result.chi[:, i], fd, atol=atol, rtol=3e-5)
            np.testing.assert_allclose(result.dm1[i], dm, atol=atol, rtol=3e-5)
        selected = calculate(mf, space, source_indices=[0, n-1])
        np.testing.assert_allclose(selected.chi, result.chi[:, [0, n-1]], atol=1e-8)
        mixed = calculate(mf, space, sources=[np.eye(n)[0] - np.eye(n)[-1]])
        np.testing.assert_allclose(mixed.chi[:, 0], result.chi[:, 0]-result.chi[:, -1],
                                   atol=1e-8)
        return space, result

    def test_water_hybrid_and_aggregation(self):
        mf = reference("O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", "6-31g",
                       xc="b3lyp")
        atoms, response = self.check_response(mf)
        orbital = PopulationSpace.from_orbitals(mf.mol)
        # The same MINAO reference order is used by both constructors.
        from pyscf.lo.iao import reference_mol
        ref = reference_mol(mf.mol, "MINAO")
        mapping = np.zeros((len(atoms.operators), len(orbital.operators)))
        for atom, (_, _, start, stop) in enumerate(ref.aoslice_by_atom()):
            for channel in range(2):
                mapping[2*atom+channel, 2*start+channel:2*stop:2] = 1
        np.testing.assert_allclose(atoms.operators,
                                   np.einsum("ij,jskl->iskl", mapping, orbital.operators),
                                   atol=1e-12)
        ro = calculate(mf, orbital)
        np.testing.assert_allclose(response.chi, mapping @ ro.chi @ mapping.T, atol=1e-8)
        group = PopulationSpace.from_groups(mf.mol, [[0, 1], "0 O 2pz"], channels=("n",))
        np.testing.assert_allclose(group.operators[0], atoms.operators[0]+atoms.operators[2])
        info = analyze(response.chi0, response.chi)
        self.assertGreater(info["rank"], 0)
        self.assertLess(info["screened_null_leakage"], 1e-8)

    def test_cn_and_oxygen(self):
        for atom, spin, basis, xc in [
            ("C 0 0 0; N 0 0 1.17", 1, "6-31g", None),
            ("O 0 0 0; O 0 0 1.21", 2, "sto-3g", "pbe"),
        ]:
            with self.subTest(atom=atom):
                self.check_response(reference(atom, basis, spin, xc), atol=1e-4)

    def test_h4_and_uniform_fields(self):
        mf = reference("H 0 0 0; H 0 0 0.8; H 0 1.4 0; H 0 1.4 0.8", "sto-3g")
        self.check_response(mf)
        s = mf.get_ovlp()
        uniform = PopulationSpace(mf.mol, [[s, s], [s, -s]])
        response = calculate(mf, uniform, ao_density=True)
        np.testing.assert_allclose(response.chi, 0, atol=1e-10)
        np.testing.assert_allclose(response.chi0, 0, atol=1e-10)
        with self.assertRaisesRegex(ValueError, "no active"):
            analyze(response.chi0, response.chi)
        stability = orbital_stability(mf, uniform)
        self.assertLess(stability["symmetry_error"], 1e-9)

    def test_stretched_h2_cdft_multiplier(self):
        mf = reference("H 0 0 0; H 0 0 3.2", "6-31g", xc="pbe", unit="Bohr")
        space = PopulationSpace.from_groups(mf.mol, [0], channels=("m",))
        result = calculate(mf, space)
        self.assertLess(result.chi[0, 0], 0)  # unstable spin-symmetric branch
        self.assertLess(orbital_stability(mf, space)["eigenvalues"][0], 0)
        natural = space.values(mf.make_rdm1())[0]
        multipliers = []
        step = 1e-3
        for target in (natural+step, natural-step):
            c = CDFT_UKS(mf.mol, spin_constraints=[[0], [target]])
            c.xc = mf.xc
            c.grids.level = 1
            c.conv_tol = 1e-12
            c.constraint_tol = 1e-8
            c.kernel(dm0=mf.make_rdm1())
            self.assertTrue(c.converged)
            np.testing.assert_allclose(c.constraint_values(), [target], atol=1e-8)
            multipliers.append(c.v_lagrange[0])
        slope = (multipliers[0]-multipliers[1])/(2*step)
        np.testing.assert_allclose(slope, -1/result.chi[0, 0], rtol=2e-3)
        fd, _ = finite_field(mf, space, [1], step=1e-4)
        np.testing.assert_allclose(fd, result.chi[:, 0], rtol=2e-3)

    def test_analysis_and_schur(self):
        a = np.array([[2., .3, 0], [.3, 1., 0], [0, 0, 0]])
        b = np.array([[1., .1, 0], [.1, .7, 0], [0, 0, 0]])
        result = analyze(a, b)
        self.assertEqual(result["rank"], 2)
        p = result["projector"]
        np.testing.assert_allclose(result["I"], np.linalg.pinv(a)-np.linalg.pinv(b), atol=1e-10)
        np.testing.assert_allclose(result["K"] @ b, p, atol=1e-10)
        frozen_info = analyze_frozen(a, b, [0], [1, 2])
        self.assertEqual(frozen_info["rank"], 1)
        for free, frozen in [([0], [1, 2]), ([1], [0]), ([0, 1], [])]:
            f = frozen_response(b, free, frozen)
            expected = b[np.ix_(free, free)]
            if frozen:
                expected = expected-b[np.ix_(free, frozen)] @ np.linalg.pinv(
                    b[np.ix_(frozen, frozen)]) @ b[np.ix_(frozen, free)]
            np.testing.assert_allclose(f, expected)
        with self.assertRaises(ValueError):
            frozen_response(b, [0], [0])


if __name__ == "__main__":
    unittest.main()
