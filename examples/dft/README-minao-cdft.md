# Molecular MINAO CDFT on CPU

This development branch starts from the official PySCF
[`v2.15.1` commit `643c127e`](https://github.com/pyscf/pyscf/commit/643c127ea6f86811de060a7845184bf51235e5be).
The molecular implementation and reference cases were adapted from
[GPU4PySCF `d8f6701`](https://github.com/pyscf/gpu4pyscf/commit/d8f6701925192ce86b44b1d5caf91c1044d7a0e7).
The upstream reference covers
[SCF](https://github.com/pyscf/gpu4pyscf/blob/d8f6701925192ce86b44b1d5caf91c1044d7a0e7/gpu4pyscf/dft/ucdft.py),
[Lagrange Newton](https://github.com/pyscf/gpu4pyscf/blob/d8f6701925192ce86b44b1d5caf91c1044d7a0e7/gpu4pyscf/dft/cdft_soscf_full.py),
[penalty Newton](https://github.com/pyscf/gpu4pyscf/blob/d8f6701925192ce86b44b1d5caf91c1044d7a0e7/gpu4pyscf/dft/cdft_soscf.py),
[MINAO gradients](https://github.com/pyscf/gpu4pyscf/blob/d8f6701925192ce86b44b1d5caf91c1044d7a0e7/gpu4pyscf/grad/ucdft.py),
and the [H₂O example](https://github.com/pyscf/gpu4pyscf/blob/d8f6701925192ce86b44b1d5caf91c1044d7a0e7/examples/dft/44-mol_cdft.py).

```python
from pyscf.dft.ucdft import CDFT_UKS
```

Build or install PySCF from this branch, then run these from the repository root.
The prior validation used Python 3.13.11, NumPy 2.5.1, SciPy 1.18.0, and
geomeTRIC 1.1.1 for geometry optimization.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s pyscf/dft/test -p test_ucdft.py -v
python examples/dft/44-mol_cdft.py --optimize
python examples/dft/45-validate_mol_cdft.py h2
python examples/dft/45-validate_mol_cdft.py o2
```

The H₂O example reports both the quadratic-penalty objective and the DFT energy
of the converged density. The H₂ benchmark checks forward and reverse spin scans
and the multiplier sign. The O₂ benchmark checks the analytical bond gradient
against two central differences. The H₂ and O₂ scripts write CSV files beside
the script.

Constrained systems require a molecule without ghost atoms. Analytical nuclear
gradients support the Lagrange method with integer UKS occupations and a
full-rank MINAO reference. The nuclear Hessian entry raises for constrained
objects.
