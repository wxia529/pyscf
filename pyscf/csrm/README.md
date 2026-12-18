# Molecular CSRM

This prototype computes static population response for a converged real,
collinear UHF or UKS determinant at fixed alpha and beta electron counts.
Ordinary hybrid functionals use PySCF's unrestricted response kernel.
The implementation uses MINAO projectors from the molecular CDFT code.

## Conventions

For each operator k the population is
\(q_k=\sum_\sigma \mathrm{Tr}(D_\sigma Q_{k\sigma})\).
Charge here means electron number, and spin means alpha minus beta.
The applied one-electron perturbation is \(-\sum_k f_k Q_{k\sigma}\).
The response is \(\chi_{kl}=\partial q_k/\partial f_l\).
CDFT adds \(+\lambda_k Q_{k\sigma}\), so the local multiplier slope on
an invertible constrained branch is \(\partial\lambda/\partial q=-\chi^{-1}\).

The orbital rotation equation for each spin is
\((\epsilon_a-\epsilon_i)x_{ai}+\delta V_{ai}[\delta D]=Q_{ai}f\),
with \(\delta D=C_v x C_o^T+C_o x^T C_v^T\).
The bare response omits the induced potential. The screened response uses
mf.gen_response(hermi=1) and a matrix-free MINRES solve. The factor of
two in the population contraction comes from the two density terms.

## Use

~~~python
from pyscf import dft, gto
from pyscf.csrm import PopulationSpace, calculate, analyze, finite_field

mol = gto.M(atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587",
            basis="6-31g", verbose=0)
mf = dft.UKS(mol, xc="b3lyp")
mf.conv_tol = 1e-12
mf.kernel()
space = PopulationSpace.from_groups(mol, [0, 1, 2], channels=("n", "m"))
r = calculate(mf, space, transitions=True, ao_density=True)
info = analyze(r.chi0, r.chi)
fd, dm1_fd = finite_field(mf, space, [1, 0, 0, 0, 0, 0])
~~~

from_groups accepts atom indices, MINAO AO labels such as
"0 O 2pz", and lists of identifiers. A group is their union.
from_orbitals accepts groups of explicit MINAO orbital indices and defaults
to individual orbitals. The operator order is group first, then channel.
Custom real symmetric spin operators can be supplied as
PopulationSpace(mol, Q) with shape (noperator, 2, nao, nao).
For selected unit fields pass source_indices, or pass rows of coefficients
through sources for general field directions.
The response columns then follow those rows. Square full responses are
required for interaction analysis.

bare_terms[t,k,l] sums over transitions t to give chi0[k,l].
transitions[t] contains spin, occupied MO index and virtual MO index.
transition_gaps[t] gives the orbital energy difference.
dm1[l,spin,ao,ao] is the screened density derivative for source l.
Check solver_info and residuals before using the result.
self_consistent=False returns bare response and density derivatives.

## Analysis

analyze reports reciprocity errors, bare eigenvalues, and leakage into
the null space. It selects the positive eigenmodes of the symmetric bare
response using absolute and relative thresholds. Both responses are
restricted to this common space before inversion. A singular screened
response on that space raises an error. The lifted matrices act on the
selected space and carry zero on its orthogonal complement.

In the active space, \(K=\chi^{-1}\) and
\(I=\chi_0^{-1}-\chi^{-1}\).
The feedback eigenvalues solve
\(I v=\lambda\chi_0^{-1}v\), using a symmetric square-root reduction.
The corresponding projected stability values are \(1-\lambda\).
The returned feedback modes are lifted to the original operator coordinates.
Projected stability is limited to the chosen populations.

frozen_response(chi, free, frozen) computes the Schur complement
\(\chi_{AA}-\chi_{AB}\chi_{BB}^{+}\chi_{BA}\).
A singular frozen block is allowed only when the cross responses lie in
its range. Indices outside the two lists are unconstrained.
analyze_frozen applies the same construction to both responses and
then performs common-space analysis.

orbital_stability estimates the lowest eigenvalues of the full real
collinear occupied-virtual Hessian in the rotation convention above.
Negative values indicate an instability. density_conservation checks
total number and spin changes. transition_completeness compares the
transition-strength sum with the AO closure identity. The sum of MINAO
population operators need not equal the full AO overlap in a larger basis.
Uniform total-number or total-spin fields can be represented explicitly
with Q=[S,S] or Q=[S,-S] and have zero response at fixed spin counts.

## Validation and limitations

Run the examples and tests with one thread for reproducibility.

~~~bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python examples/csrm/01-molecular-response.py water
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest discover -s pyscf/csrm/test -v
~~~

The example also accepts h2, cn, o2 and h4.
Tests compare finite-field SCFs for water, CN, oxygen and H4, check orbital
aggregation and uniform fields, and compare stretched H2 with CDFT
multipliers. Finite-field SCFs start from the reference density and may
switch branches near instabilities. Check convergence and vary the field
step when interpreting differences.

Fractional occupations, complex orbitals, spin-flip response, noncollinear
states, ghost-atom MINAO projection, dynamic response and nuclear
derivatives are outside this prototype. Near-zero or negative orbital gaps
are rejected. A stationary unstable determinant can yield negative screened
response and an indefinite rotation equation. The solver does not establish
that the reference is a minimum.
