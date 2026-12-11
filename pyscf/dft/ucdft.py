# SPDX-License-Identifier: Apache-2.0
# Molecular CDFT algorithms adapted from GPU4PySCF.
# Copyright 2021-2024 The PySCF Developers. All Rights Reserved.
# Copyright 2025 The PySCF Developers. All Rights Reserved.
"""Molecular constrained UKS based on CPU PySCF."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh
from scipy.optimize import root
from scipy.sparse.linalg import LinearOperator, minres

from pyscf import gto, lib
from pyscf.dft.rkspu import _make_minao_lo
from pyscf.dft.uks import UKS
from pyscf.lib import logger
from pyscf.lo.iao import reference_mol
from pyscf.scf import chkfile, uhf_symm
from pyscf.soscf import newton_ah


def _normalize_constraints(constraints):
    if constraints is None:
        return [], []
    if len(constraints) != 2:
        raise ValueError("Constraints must be [groups, targets].")
    groups, targets = constraints
    if len(groups) != len(targets):
        raise ValueError("The number of groups must match the number of targets.")
    normalized = []
    for group in groups:
        if isinstance(group, (int, np.integer, str)):
            group = [group]
        else:
            group = list(group)
        if not group:
            raise ValueError("Constraint groups cannot be empty.")
        normalized.append(group)
    return normalized, np.asarray(targets, dtype=float).tolist()


def _minao_indices(mol, reference, identifier):
    if isinstance(identifier, (int, np.integer)):
        atom = int(identifier)
        if atom < 0 or atom >= mol.natm:
            raise ValueError(f"Atom index out of range: {atom}")
        return list(range(*reference.aoslice_by_atom()[atom, 2:]))
    if isinstance(identifier, str):
        indices = reference.search_ao_label(identifier)
        if not indices:
            raise ValueError(f"MINAO label did not match any orbitals: {identifier}")
        return indices
    raise ValueError(f"Unsupported MINAO constraint identifier: {identifier!r}")


def _minao_groups(mf, reference):
    groups = []
    for group in mf.charge_groups + mf.spin_groups:
        indices = sorted({i for item in group
                          for i in _minao_indices(mf.mol, reference, item)})
        if not indices:
            raise ValueError("A constraint group selected no MINAO orbitals.")
        groups.append(indices)
    return groups


class CDFT_UKS(UKS):
    """Unrestricted molecular DFT with MINAO charge and spin constraints.

    Constraint input follows GPU4PySCF's ``[groups, targets]`` convention.
    The Lagrange multiplier method uses nested microiterations. The penalty
    method contributes a quadratic penalty and its analytic Fock derivative.
    """

    _keys = {"charge_groups", "charge_targets", "spin_groups", "spin_targets",
             "constraint_projectors", "v_lagrange", "projection_method",
             "method", "penalty_weight", "micro_tol", "micro_max_cycle",
             "constraint_tol", "constraint_max_cycle", "constraint_cycles",
             "micro_residual", "n_constraints", "atom_populations"}

    def __init__(self, mol, charge_constraints=None, spin_constraints=None,
                 method="lagrange", penalty_weight=500.0,
                 projection_method="minao"):
        super().__init__(mol)
        if projection_method.lower() != "minao":
            raise ValueError("The molecular CPU prototype currently supports MINAO projection only.")
        method = method.lower()
        if method not in {"lagrange", "penalty"}:
            raise ValueError("method must be 'lagrange' or 'penalty'.")
        self.charge_groups, self.charge_targets = _normalize_constraints(charge_constraints)
        self.spin_groups, self.spin_targets = _normalize_constraints(spin_constraints)
        self.projection_method = "minao"
        self.method = method
        self.penalty_weight = float(penalty_weight)
        if self.penalty_weight <= 0:
            raise ValueError("penalty_weight must be positive.")
        self.micro_tol = 1e-9
        self.micro_max_cycle = 100
        self.constraint_tol = 1e-7
        self.constraint_max_cycle = 5
        self.constraint_cycles = 0
        self.n_constraints = len(self.charge_targets) + len(self.spin_targets)
        self._check_constraint_molecule(mol)
        self.v_lagrange = np.zeros(self.n_constraints)
        self.constraint_projectors = None
        self.micro_residual = np.zeros(self.n_constraints)

    def _check_constraint_molecule(self, mol):
        if self.n_constraints and any(gto.mole.is_ghost_atom(mol.atom_symbol(i))
                                      for i in range(mol.natm)):
            raise NotImplementedError(
                "MINAO CDFT constraints with ghost atoms are unsupported: "
                "the MINAO reference omits ghost atoms.")

    def build_projectors(self):
        self._check_constraint_molecule(self.mol)
        if self.constraint_projectors is not None:
            return self.constraint_projectors
        if not self.n_constraints:
            self.constraint_projectors = []
            return self.constraint_projectors

        reference = reference_mol(self.mol, "MINAO")
        overlap = self.get_ovlp()
        local_orbitals = _make_minao_lo(self.mol, reference)
        projected = overlap @ local_orbitals
        projectors = []
        for indices in _minao_groups(self, reference):
            orbitals = projected[:, indices]
            # _make_minao_lo returns orbitals orthonormal in the AO overlap
            # metric, so SC (SC)^H is the covariant population projector.
            projectors.append(orbitals @ orbitals.conj().T)
        self.constraint_projectors = projectors
        return projectors

    def constraint_values(self, dm=None):
        if dm is None:
            dm = self.make_rdm1()
        projectors = self.build_projectors()
        values = []
        for index, _ in enumerate(self.charge_targets):
            values.append(float(np.einsum("ij,ji->", dm[0] + dm[1], projectors[index]).real))
        offset = len(self.charge_targets)
        for index, _ in enumerate(self.spin_targets):
            projector = projectors[offset + index]
            values.append(float(np.einsum("ij,ji->", dm[0] - dm[1], projector).real))
        return np.asarray(values)

    def _targets(self):
        return np.asarray(self.charge_targets + self.spin_targets)

    def get_canonical_mo(self, dm=None):
        """Diagonalize the ordinary KS Fock matrix for a supplied density.

        The constraint potential is deliberately omitted: these are canonical
        orbitals of the physical hcore + veff operator at the converged CDFT
        density, without changing or reconverging that density.
        """
        if dm is None:
            dm = self.make_rdm1()
        fock = np.asarray(self.get_hcore() + self.get_veff(self.mol, dm))
        if fock.ndim == 2:
            fock = np.asarray([fock, fock])
        overlap = self.get_ovlp()
        return self.eig(fock, overlap)

    def get_all_atom_populations(self, dm=None):
        """Return total electronic MINAO populations in reference atom order."""
        if dm is None:
            dm = self.make_rdm1()
        reference = reference_mol(self.mol, "MINAO")
        overlap = self.get_ovlp()
        projected = overlap @ _make_minao_lo(self.mol, reference)
        density = np.asarray(dm)
        if density.ndim == 3:
            density = density.sum(axis=0)
        orbital_populations = np.einsum(
            "pi,pq,qi->i", projected.conj(), density, projected, optimize=True).real
        return [float(orbital_populations[start:stop].sum())
                for start, stop in reference.aoslice_by_atom()[:, 2:]]

    def analyze(self, verbose=None, with_meta_lowdin=True, **kwargs):
        """Analyze with canonical orbitals and MINAO atom populations."""
        if not self.n_constraints:
            return super().analyze(verbose=verbose, with_meta_lowdin=with_meta_lowdin,
                                   **kwargs)
        if verbose is None:
            verbose = self.verbose
        energy, _ = self.get_canonical_mo()
        result = super().analyze(verbose=verbose, with_meta_lowdin=with_meta_lowdin,
                                 **kwargs)
        self.atom_populations = self.get_all_atom_populations()
        log = logger.new_logger(self, verbose)
        log.note(' ** Canonical KS orbital energies (alpha | beta) **')
        for i, (ea, eb) in enumerate(zip(energy[0], energy[1])):
            log.note('MO #%-3d energy= %-18.15g | %-18.15g', i, ea, eb)
        log.note(' ** MINAO atomic populations (electrons) **')
        reference = reference_mol(self.mol, "MINAO")
        for atom, pop in enumerate(self.atom_populations):
            log.note('population of %d%s = %10.5f', atom,
                     reference.atom_symbol(atom), pop)
        return result

    def get_constraint_potential(self, multipliers=None):
        if multipliers is None:
            multipliers = self.v_lagrange
        projectors = self.build_projectors()
        potentials = np.zeros((2, self.mol.nao_nr(), self.mol.nao_nr()))
        charge_count = len(self.charge_targets)
        for index, projector in enumerate(projectors):
            sign = 1.0 if index < charge_count else np.array([1.0, -1.0])[:, None, None]
            potentials += multipliers[index] * sign * projector
        return potentials

    def get_penalty_potential(self, dm=None, penalty_weight=None):
        if dm is None:
            dm = self.make_rdm1()
        if penalty_weight is None:
            penalty_weight = self.penalty_weight
        error = self.constraint_values(dm) - self._targets()
        projectors = self.build_projectors()
        potential = np.zeros((2, self.mol.nao_nr(), self.mol.nao_nr()))
        charge_count = len(self.charge_targets)
        for index, projector in enumerate(projectors):
            sign = 1.0 if index < charge_count else np.array([1.0, -1.0])[:, None, None]
            potential += 2.0 * penalty_weight * error[index] * sign * projector
        return potential

    def _micro_objective(self, multipliers, fock, overlap):
        constrained_fock = fock + self.get_constraint_potential(multipliers)
        energies, coefficients = self.eig(constrained_fock, overlap)
        occupations = self.get_occ(energies, coefficients)
        density = self.make_rdm1(coefficients, occupations)
        return self.constraint_values(density) - self._targets()

    def get_fock(self, h1e=None, s1e=None, vhf=None, dm=None, cycle=-1, diis=None,
                 diis_start_cycle=None, level_shift_factor=None, damp_factor=None,
                 fock_last=None):
        if not self.n_constraints:
            return super().get_fock(h1e, s1e, vhf, dm, cycle, diis,
                                    diis_start_cycle, level_shift_factor,
                                    damp_factor, fock_last)
        if h1e is None:
            h1e = self.get_hcore()
        if s1e is None:
            s1e = self.get_ovlp()
        if vhf is None:
            vhf = self.get_veff(self.mol, dm)
        standard_fock = np.asarray(h1e) + np.asarray(vhf)
        if standard_fock.ndim == 2:
            standard_fock = np.asarray([standard_fock, standard_fock])

        if self.method == "lagrange" and cycle >= 0:
            result = root(self._micro_objective, self.v_lagrange,
                          args=(standard_fock, s1e), method="hybr",
                          tol=self.micro_tol,
                          options={"maxfev": self.micro_max_cycle})
            self.v_lagrange = result.x
            self.micro_residual = self._micro_objective(self.v_lagrange,
                                                        standard_fock, s1e)
            if not result.success and np.max(np.abs(self.micro_residual)) > self.constraint_tol:
                logger.warn(self, "CDFT microiterations did not converge: %s", result.message)
        if self.method == "lagrange":
            constrained_fock = standard_fock + self.get_constraint_potential()
        else:
            if dm is None:
                dm = self.make_rdm1()
            constrained_fock = standard_fock + self.get_penalty_potential(dm)

        return super().get_fock(h1e=constrained_fock, s1e=s1e,
                                vhf=np.zeros_like(constrained_fock), dm=dm,
                                cycle=cycle, diis=diis,
                                diis_start_cycle=diis_start_cycle,
                                level_shift_factor=level_shift_factor,
                                damp_factor=damp_factor, fock_last=fock_last)

    def check_convergence(self, envs):
        scf_converged = (abs(envs["e_tot"] - envs["last_hf_e"]) < envs["conv_tol"] and
                         envs["norm_gorb"] < envs["conv_tol_grad"])
        if not self.n_constraints:
            return scf_converged
        density = envs["dm"]
        if self.method == "lagrange":
            residual = self.constraint_values(density) - self._targets()
            self.micro_residual = residual
            return scf_converged and np.max(np.abs(residual)) < self.constraint_tol
        return scf_converged

    def kernel(self, dm0=None, **kwargs):
        """Continue SCF from the latest density until constraints also converge."""
        if not self.n_constraints or self.method != "lagrange":
            return super().kernel(dm0=dm0, **kwargs)

        density = dm0
        energy = None
        self.constraint_cycles = 0
        conv_check = self.conv_check
        self.conv_check = False
        try:
            for _ in range(self.constraint_max_cycle):
                energy = super().kernel(dm0=density, **kwargs)
                self.constraint_cycles += 1
                residual = self.constraint_values() - self._targets()
                self.micro_residual = residual
                if self.converged and np.max(np.abs(residual)) <= self.constraint_tol:
                    return energy
                density = self.make_rdm1()
        finally:
            self.conv_check = conv_check

        self.converged = False
        return energy

    def energy_tot(self, dm=None, h1e=None, vhf=None):
        energy = super().energy_tot(dm, h1e, vhf)
        if self.method == "penalty" and self.n_constraints:
            error = self.constraint_values(dm) - self._targets()
            energy += self.penalty_weight * np.dot(error, error)
        return energy

    def reset(self, mol=None):
        self._check_constraint_molecule(self.mol if mol is None else mol)
        super().reset(mol)
        self.constraint_projectors = None
        return self

    def nuc_grad_method(self):
        from pyscf.df.df_jk import _DFHF

        if getattr(self, "with_df", None) is not None:
            grad = _DFHF.nuc_grad_method(self)
        else:
            grad = UKS.nuc_grad_method(self)
        if not self.n_constraints:
            return grad
        if self.method != "lagrange":
            raise NotImplementedError("CDFT nuclear gradients require the Lagrange method.")
        return lib.set_class(grad, (_MINAOGradient, grad.__class__))

    Gradients = nuc_grad_method

    def Hessian(self):
        """Return the ordinary UKS nuclear Hessian only without constraints."""
        if self.n_constraints:
            raise NotImplementedError("CDFT nuclear Hessians with constraints are unsupported.")
        if getattr(self, "with_df", None) is not None:
            from pyscf.df.df_jk import _DFHF
            return _DFHF.Hessian(self)
        from pyscf.hessian import uks
        return uks.Hessian(self)

    def density_fit(self, auxbasis=None, with_df=None, only_dfj=False):
        fitted = super().density_fit(auxbasis, with_df, only_dfj)
        return _with_cdft_df_derivatives(fitted)

    def newton(self):
        """Build the second-order solver for the selected constraint method."""
        if not self.n_constraints:
            return newton_ah.newton(self)
        cls = (_LagrangeSecondOrderUHF if self.method == "lagrange"
               else _PenaltySecondOrderUHF)
        if isinstance(self, cls):
            return self
        return lib.set_class(cls(self), (cls, self.__class__))

    def newton_penalty(self):
        if self.method != "penalty":
            raise ValueError("newton_penalty requires method='penalty'.")
        return self.newton()


class _CDFTDFDerivativeDispatch:
    nuc_grad_method = CDFT_UKS.nuc_grad_method
    Gradients = nuc_grad_method
    Hessian = CDFT_UKS.Hessian

    def reset(self, mol=None):
        self._check_constraint_molecule(self.mol if mol is None else mol)
        return super().reset(mol)


def _with_cdft_df_derivatives(fitted):
    if isinstance(fitted, _CDFTDFDerivativeDispatch):
        return fitted
    # PySCF's DF wrapper otherwise takes precedence over CDFT's factories.
    return lib.set_class(fitted, (_CDFTDFDerivativeDispatch, fitted.__class__))


def _minao_constraint_gradient(mf, dm, atmlst):
    """Differentiate the covariant MINAO projectors at fixed AO density."""
    mol = mf.mol
    reference = reference_mol(mol, "MINAO")
    if reference.natm != mol.natm:
        raise NotImplementedError("MINAO CDFT gradients with ghost atoms are unsupported.")
    groups = _minao_groups(mf, reference)
    cross = gto.intor_cross("int1e_ovlp", mol, reference)
    projected = cho_solve(cho_factor(mf.get_ovlp()), cross)
    eigenvalues, vectors = eigh(cross.T @ projected)
    if np.any(eigenvalues <= 1e-15):
        raise NotImplementedError("MINAO CDFT gradients require a full-rank reference metric.")
    roots = np.sqrt(eigenvalues)
    inv_sqrt = (vectors / roots) @ vectors.T

    # Q = S C_orth = T G^(-1/2), where T is the working/reference
    # overlap and G = T^T S^(-1) T. Differentiate Q directly.
    q = cross @ inv_sqrt
    inverse_sqrt_divided_diff = -1 / (
        roots[:, None] * roots * (roots[:, None] + roots))
    s_ip = mol.intor("int1e_ipovlp", comp=3)
    t_ip = gto.intor_cross("int1e_ipovlp", mol, reference, comp=3)
    tt_ip = gto.intor_cross("int1e_ipovlp", reference, mol, comp=3)
    ao_slices = mol.aoslice_by_atom()[:, 2:]
    ref_slices = reference.aoslice_by_atom()[:, 2:]

    charge_count = len(mf.charge_groups)
    densities = (dm[0] + dm[1], dm[0] - dm[1])
    weighted_q = [
        2 * multiplier * (densities[i >= charge_count] @ q[:, indices])
        for i, (indices, multiplier) in enumerate(zip(groups, mf.v_lagrange))
    ]
    gradient = np.zeros((len(atmlst), 3))
    for row, atom in enumerate(atmlst):
        start, end = ao_slices[atom]
        ref_start, ref_end = ref_slices[atom]
        ds = np.zeros_like(s_ip)
        ds[:, start:end, :] -= s_ip[:, start:end, :]
        ds[:, :, start:end] -= s_ip[:, start:end, :].swapaxes(1, 2)
        dt = np.zeros_like(t_ip)
        dt[:, start:end, :] -= t_ip[:, start:end, :]
        dt[:, :, ref_start:ref_end] -= tt_ip[:, ref_start:ref_end, :].swapaxes(1, 2)

        dg = projected.T @ dt
        dg = dg + dg.swapaxes(1, 2) - projected.T @ ds @ projected
        d_inv_sqrt = vectors @ (
            inverse_sqrt_divided_diff * (vectors.T @ dg @ vectors)) @ vectors.T
        dq = dt @ inv_sqrt + cross @ d_inv_sqrt
        for indices, coeff in zip(groups, weighted_q):
            gradient[row] += np.einsum("pi,xpi->x", coeff.conj(), dq[:, :, indices]).real
    return gradient


class _MINAOGradient:
    def make_rdm1e(self, mo_energy=None, mo_coeff=None, mo_occ=None):
        # Pulay term: use the occupied block of the constrained Fock.
        # This also handles orbitals returned with canonicalization disabled.
        mf = self.base
        if mo_coeff is None:
            mo_coeff = mf.mo_coeff
        if mo_occ is None:
            mo_occ = mf.mo_occ
        dm = mf.make_rdm1(mo_coeff, mo_occ)
        fock = mf.get_fock(dm=dm)
        weighted = []
        for coeff, occ, f in zip(mo_coeff, mo_occ, fock):
            occupied = coeff[:, occ > 0]
            weighted.append(occupied @ (occupied.conj().T @ f @ occupied)
                            @ occupied.conj().T)
        return np.asarray(weighted)

    def grad_elec(self, mo_energy=None, mo_coeff=None, mo_occ=None, atmlst=None):
        mf = self.base
        if not mf.converged:
            raise ValueError("Converge the CDFT orbitals before computing gradients.")
        if mo_coeff is None:
            mo_coeff = mf.mo_coeff
        mo_occ = np.asarray(mf.mo_occ if mo_occ is None else mo_occ)
        if np.any((mo_occ != 0) & (mo_occ != 1)):
            raise ValueError("MINAO CDFT nuclear gradients require integer UKS occupations.")
        dm = mf.make_rdm1(mo_coeff, mo_occ)
        residual = mf.constraint_values(dm) - mf._targets()
        if np.max(np.abs(residual)) > mf.constraint_tol:
            raise ValueError("Converge the CDFT constraints before computing gradients.")
        if atmlst is None:
            atmlst = range(self.mol.natm)
        return (super().grad_elec(mo_energy, mo_coeff, mo_occ, atmlst)
                + _minao_constraint_gradient(mf, dm, atmlst))


class _CDFTSecondOrderUHF(newton_ah._SecondOrderUHF):
    def reset(self, mol=None):
        self._check_constraint_molecule(self.mol if mol is None else mol)
        super().reset(mol)
        self.constraint_projectors = None
        return self

    def approx_hessian(self, auxbasis=None, with_df=None, only_dfj=False):
        # The orbital Hessian remains usable and the nuclear guard still applies.
        fitted = super().approx_hessian(auxbasis, with_df, only_dfj)
        return _with_cdft_df_derivatives(fitted)


class _PenaltySecondOrderUHF(_CDFTSecondOrderUHF):
    """PySCF SOSCF with the exact quadratic CDFT penalty Hessian term."""

    def gen_g_hop(self, mo_coeff, mo_occ, fock_ao=None, h1e=None):
        gradient, hessian_action, diagonal = super().gen_g_hop(
            mo_coeff, mo_occ, fock_ao, h1e)
        mf = self._scf
        if not mf.n_constraints:
            return gradient, hessian_action, diagonal

        occupied = mo_occ > 0
        virtual = ~occupied
        occ_alpha, occ_beta = mo_coeff[0][:, occupied[0]], mo_coeff[1][:, occupied[1]]
        vir_alpha, vir_beta = mo_coeff[0][:, virtual[0]], mo_coeff[1][:, virtual[1]]
        n_alpha = vir_alpha.shape[1] * occ_alpha.shape[1]
        blocks = []
        for projector in mf.build_projectors():
            blocks.append(((vir_alpha.conj().T @ projector @ occ_alpha).ravel(),
                           (vir_beta.conj().T @ projector @ occ_beta).ravel()))

        weight = mf.penalty_weight

        def penalty_hessian_action(vector):
            result = hessian_action(vector)
            alpha = vector[:n_alpha]
            beta = vector[n_alpha:]
            for index, (block_alpha, block_beta) in enumerate(blocks):
                alpha_sign = 1.0
                beta_sign = -1.0 if index >= len(mf.charge_targets) else 1.0
                projection = (np.dot(block_alpha, alpha) * alpha_sign +
                              np.dot(block_beta, beta) * beta_sign)
                scale = 4.0 * weight * projection
                result[:n_alpha] += scale * alpha_sign * block_alpha
                result[n_alpha:] += scale * beta_sign * block_beta
            return result

        for index, (block_alpha, block_beta) in enumerate(blocks):
            diagonal[:n_alpha] += 4.0 * weight * block_alpha ** 2
            diagonal[n_alpha:] += 4.0 * weight * block_beta ** 2

        return gradient, penalty_hessian_action, diagonal


class _LagrangeSecondOrderUHF(_CDFTSecondOrderUHF):
    """Coupled orbital and multiplier Newton solver following GPU4PySCF."""

    def _symmetry_allowed_rotations(self, mo_coeff, mo_occ):
        labels = uhf_symm.get_orbsym(self.mol, mo_coeff)
        return np.concatenate([
            (label[occ == 0, None] == label[occ > 0]).ravel()
            for label, occ in zip(labels, mo_occ)
        ])

    def _constraint_jacobian(self, mo_coeff, mo_occ):
        occupied = mo_occ > 0
        virtual = ~occupied
        occ = [c[:, mask] for c, mask in zip(mo_coeff, occupied)]
        vir = [c[:, mask] for c, mask in zip(mo_coeff, virtual)]
        rows = []
        for index, projector in enumerate(self.build_projectors()):
            alpha, beta = [(v.T @ projector @ o).ravel() for v, o in zip(vir, occ)]
            if index >= len(self.charge_targets):
                beta = -beta
            rows.append(np.concatenate((alpha, beta)))
        jacobian = np.stack(rows)
        if self.mol.symmetry:
            jacobian[:, ~self._symmetry_allowed_rotations(mo_coeff, mo_occ)] = 0
        return jacobian

    def _newton_state(self, mo_coeff, mo_occ, hcore, multipliers):
        dm = self.make_rdm1(mo_coeff, mo_occ)
        veff = self.get_veff(self.mol, dm)
        fock = hcore + veff + self.get_constraint_potential(multipliers)
        residual = self.constraint_values(dm) - self._targets()
        gradient = self.get_grad(mo_coeff, mo_occ, fock)
        if self.mol.symmetry:
            gradient[~self._symmetry_allowed_rotations(mo_coeff, mo_occ)] = 0
        energy = self.energy_tot(dm, hcore, veff)
        # The UHF orbital gradient and Hessian use half the energy derivative.
        rhs = -np.concatenate((gradient, 0.5 * residual))
        return fock, residual, energy, rhs

    def _kkt_step(self, mo_coeff, mo_occ, fock, rhs):
        gradient, hessian_action, diagonal = self.gen_g_hop(mo_coeff, mo_occ, fock)
        jacobian = self._constraint_jacobian(mo_coeff, mo_occ)
        n_orb = gradient.size

        def matvec(step):
            orbital, multiplier = step[:n_orb], step[n_orb:]
            return np.concatenate((hessian_action(orbital) + jacobian.T @ multiplier,
                                   jacobian @ orbital))

        # Positive diagonal approximation to the inverse KKT preconditioner.
        orbital_diag = np.maximum(np.abs(diagonal), 1e-6)
        multiplier_diag = np.maximum(jacobian**2 @ (1 / orbital_diag), 1e-6)
        preconditioner_diag = np.concatenate((orbital_diag, multiplier_diag))
        shape = (rhs.size, rhs.size)
        operator = LinearOperator(shape, matvec=matvec, dtype=float)
        preconditioner = LinearOperator(
            shape, matvec=lambda v: v / preconditioner_diag, dtype=float)
        tolerance = np.clip(np.linalg.norm(rhs) * 0.01, 1e-13, 1e-8)
        step, status = minres(operator, rhs, M=preconditioner,
                              rtol=tolerance, maxiter=max(200, 2 * rhs.size))
        if status:
            logger.debug(self, "CDFT KKT MINRES status %d", status)
        return step

    def kernel(self, mo_coeff=None, mo_occ=None, dm0=None):
        self.build(self.mol)
        self.converged = False
        self.cycles = 0
        self.v_lagrange = self.v_lagrange.copy()
        hcore = self.get_hcore()
        overlap = self.get_ovlp()
        if mo_occ is None and mo_coeff is not None and dm0 is None:
            dm0, mo_coeff = mo_coeff, None
        if dm0 is None and mo_coeff is None and mo_occ is None:
            mo_coeff, mo_occ = self.mo_coeff, self.mo_occ
        if mo_coeff is None or mo_occ is None:
            if isinstance(dm0, str):
                dm0 = self.from_chk(dm0)
            if dm0 is None:
                dm0 = self.get_init_guess(self.mol, self.init_guess)
            # A constrained initial diagonalization selects the spin branch
            # even when a symmetric starting density has zero spin response.
            fock = self.get_fock(hcore, overlap, dm=dm0, cycle=0)
            mo_energy, mo_coeff = self.eig(fock, overlap)
            mo_occ = self.get_occ(mo_energy, mo_coeff)
        mo_occ = np.asarray(mo_occ)
        if np.iscomplexobj(mo_coeff):
            raise ValueError("CDFT Newton requires real molecular orbitals.")
        if np.any((mo_occ != 0) & (mo_occ != 1)):
            raise ValueError("CDFT Newton requires integer UKS occupations.")

        gradient_tol = self.conv_tol_grad
        if gradient_tol is None:
            gradient_tol = np.sqrt(self.conv_tol * 0.1)
        state = self._newton_state(mo_coeff, mo_occ, hcore, self.v_lagrange)
        lagrangian_change = 0.0
        for cycle in range(self.max_cycle + 1):
            fock, residual, energy, rhs = state
            norm_gradient = np.linalg.norm(rhs[:-self.n_constraints])
            max_residual = np.max(np.abs(residual))
            logger.info(self, "CDFT Newton %d E=%.15g |g|=%.3g |constraint|=%.3g",
                        cycle, energy, norm_gradient, max_residual)
            if (norm_gradient <= gradient_tol and max_residual <= self.constraint_tol
                    and lagrangian_change <= self.conv_tol):
                self.converged = True
                break
            if cycle == self.max_cycle:
                break

            step = self._kkt_step(mo_coeff, mo_occ, fock, rhs)
            orbital_step, multiplier_step = np.split(step, [-self.n_constraints])
            norm = np.linalg.norm(rhs)
            # Limit orbital rotations and backtrack on the KKT residual norm.
            scale = 1 / max(1.0, np.linalg.norm(orbital_step))
            for _ in range(16):
                rotation = self.update_rotate_matrix(scale * orbital_step, mo_occ,
                                                     mo_coeff=mo_coeff)
                trial_coeff = self.rotate_mo(mo_coeff, rotation)
                trial_multipliers = self.v_lagrange + scale * multiplier_step
                trial = self._newton_state(trial_coeff, mo_occ, hcore, trial_multipliers)
                if np.linalg.norm(trial[-1]) < norm:
                    break
                scale *= 0.5
            else:
                logger.warn(self, "CDFT Newton could not reduce the KKT residual.")
                break

            _, trial_residual, trial_energy, _ = trial
            old_lagrangian = energy + self.v_lagrange @ residual
            lagrangian_change = abs(trial_energy + trial_multipliers @ trial_residual
                                    - old_lagrangian)
            state, mo_coeff, self.v_lagrange = trial, trial_coeff, trial_multipliers
            self.cycles = cycle + 1

        fock, self.micro_residual, self.e_tot, _ = state
        self.mo_energy, canonical_coeff = self.canonicalize(mo_coeff, mo_occ, fock)
        self.mo_coeff = canonical_coeff if self.canonicalization else mo_coeff
        self.mo_occ = mo_occ
        if self.chkfile:
            chkfile.dump_scf(self.mol, self.chkfile, self.e_tot,
                             self.mo_energy, self.mo_coeff, self.mo_occ)
        self._finalize()
        return self.e_tot

    scf = kernel
