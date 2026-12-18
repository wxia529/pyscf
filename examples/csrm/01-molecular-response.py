# SPDX-License-Identifier: Apache-2.0
"""Run with python examples/csrm/01-molecular-response.py [water|h2|cn|o2|h4]."""
import sys
import numpy as np
from pyscf import gto, dft
from pyscf.csrm import (PopulationSpace, calculate, finite_field, analyze,
                        frozen_response, orbital_stability, density_conservation,
                        transition_completeness)

systems = {
    "water": ("O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", 0),
    "h2": ("H 0 0 0; H 0 0 1.6933", 0),
    "cn": ("C 0 0 0; N 0 0 1.17", 1),
    "o2": ("O 0 0 0; O 0 0 1.21", 2),
    "h4": ("H 0 0 0; H 0 0 0.8; H 0 1.4 0; H 0 1.4 0.8", 0),
}
name = sys.argv[1] if len(sys.argv) > 1 else "water"
atom, spin = systems[name]
mol = gto.M(atom=atom, basis="6-31g", spin=spin, verbose=0)
mf = dft.UKS(mol, xc="pbe" if name == "h2" else "b3lyp")
mf.grids.level = 2
mf.conv_tol = 1e-12
mf.kernel()
space = PopulationSpace.from_groups(mol, list(range(mol.natm)))
response = calculate(mf, space, transitions=True, ao_density=True)
print("Labels", space.labels)
print("Populations", space.values(mf.make_rdm1()))
print("Bare response", response.chi0)
print("Screened response", response.chi)
print("Solver residuals", response.residuals)
print("Number and spin changes", density_conservation(mol, response.dm1))
print("Transition closure error", transition_completeness(mf, space))
print("Orbital stability", orbital_stability(mf, space))
analysis = analyze(response.chi0, response.chi)
print("Active rank", analysis["rank"])
print("Reciprocity error", analysis["reciprocity"])
print("Screened null leakage", analysis["screened_null_leakage"])
print("Feedback eigenvalues", analysis["feedback_eigenvalues"])
print("Interaction on original basis", analysis["I"])
if mol.natm > 1:
    print("First atom response with other populations frozen",
          [space.labels[0], space.labels[1]],
          frozen_response(response.chi, [0, 1], list(range(2, len(space.operators)))))
field = np.eye(len(space.operators))[0]
fd, _ = finite_field(mf, space, field)
print("Finite field error", np.max(abs(fd - response.chi[:, 0])))
