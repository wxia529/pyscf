# SPDX-License-Identifier: Apache-2.0
"""MINAO population operators in the AO representation."""
import numpy as np
from pyscf.dft.rkspu import _make_minao_lo
from pyscf.lo.iao import reference_mol
from pyscf import gto
from pyscf.dft.ucdft import _minao_indices


class PopulationSpace:
    """Real collinear operators Q[k,spin,ao,ao] for electron number or spin.

    The population is sum_spin Tr(D_spin Q[k,spin]). Integer identifiers
    select atoms, strings select reference MINAO AO labels, and lists group
    their union. Use from_orbitals for explicit reference orbital indices.
    """
    def __init__(self, mol, operators, labels=None):
        q = np.asarray(operators)
        if np.iscomplexobj(q) and np.max(np.abs(q.imag)) > 1e-12:
            raise ValueError("Only real operators are supported")
        q = np.asarray(q.real, dtype=float)
        n = mol.nao_nr()
        if q.ndim != 4 or q.shape[1:] != (2, n, n) or not len(q):
            raise ValueError("Expected operators with shape (noperator,2,nao,nao)")
        if not np.all(np.isfinite(q)) or not np.allclose(q, q.swapaxes(-1, -2)):
            raise ValueError("Operators must be finite and symmetric")
        self.mol = mol
        self.operators = q.copy()
        self.labels = list(labels) if labels is not None else [str(i) for i in range(len(q))]
        if len(self.labels) != len(q):
            raise ValueError("Label count does not match operator count")

    @classmethod
    def _reference(cls, mol):
        if any(gto.is_ghost_atom(mol.atom_symbol(i)) for i in range(mol.natm)):
            raise NotImplementedError("MINAO populations with ghost atoms are unsupported")
        ref = reference_mol(mol, "MINAO")
        projected = mol.intor_symmetric("int1e_ovlp") @ _make_minao_lo(mol, ref)
        return ref, projected

    @classmethod
    def from_orbitals(cls, mol, groups=None, channels=("n", "m")):
        """Select groups of reference orbital indices, or all individual orbitals."""
        ref, projected = cls._reference(mol)
        if groups is None:
            groups = [[i] for i in range(projected.shape[1])]
        return cls._build(mol, projected, groups, channels)

    @classmethod
    def from_groups(cls, mol, groups, channels=("n", "m")):
        """Select atom indices and/or MINAO AO labels, grouped by union."""
        ref, projected = cls._reference(mol)
        resolved = []
        for group in groups:
            if isinstance(group, (str, int, np.integer)):
                group = [group]
            resolved.append(sorted({i for item in group
                                    for i in _minao_indices(mol, ref, item)}))
        return cls._build(mol, projected, resolved, channels)

    @classmethod
    def _build(cls, mol, projected, groups, channels):
        operators, labels = [], []
        channels = tuple(channels)
        if not channels or any(c not in ("n", "m") for c in channels):
            raise ValueError("Channels must be n or m")
        for group in groups:
            if isinstance(group, (int, np.integer)):
                group = [group]
            indices = sorted(set(group))
            if not indices or any(not isinstance(i, (int, np.integer)) or
                                  i < 0 or i >= projected.shape[1] for i in indices):
                raise ValueError("Invalid reference orbital indices")
            p = projected[:, indices] @ projected[:, indices].T
            for channel in channels:
                operators.append([p, p if channel == "n" else -p])
                labels.append(f"{channel}:{','.join(map(str, indices))}")
        return cls(mol, operators, labels)

    def values(self, dm):
        return np.einsum("ksij,sji->k", self.operators, np.asarray(dm), optimize=True)
