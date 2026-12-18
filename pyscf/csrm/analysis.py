# SPDX-License-Identifier: Apache-2.0
"""Response diagnostics and interaction analysis on a common active space."""
import numpy as np
from scipy.linalg import eigh


def _symmetric(a):
    return (a + a.T) * .5


def _norm(a):
    return float(np.linalg.norm(a))


def analyze(chi0, chi, *, rtol=1e-9, atol=1e-12):
    """Analyze square responses in the same operator basis.

    Eigenvectors of the symmetric bare response with significant positive
    eigenvalues define the common active space. Inverses and I are returned
    in that space and as lifted operators. Asymmetry is reported before
    symmetrization. A singular screened response on the active space raises.
    """
    a, b = np.asarray(chi0, float), np.asarray(chi, float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape != b.shape:
        raise ValueError("Matching square response matrices required")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Responses must be finite")
    a0, b0 = _symmetric(a), _symmetric(b)
    w, u = eigh(a0)
    cutoff = max(atol, rtol * max(abs(w), default=0))
    if np.any(w < -cutoff):
        raise ValueError("Bare response is not positive semidefinite")
    keep = w > cutoff
    u = u[:, keep]
    if not np.any(keep):
        raise ValueError("Bare response has no active modes")
    a1, b1 = u.T @ a0 @ u, u.T @ b0 @ u
    wb = eigh(b1, eigvals_only=True)
    bcut = max(atol, rtol * max(abs(wb), default=0))
    if np.any(abs(wb) <= bcut):
        raise ValueError("Screened response is singular on the bare active space")
    interaction = np.linalg.inv(a1) - np.linalg.inv(b1)
    root = np.diag(np.sqrt(w[keep]))
    feedback = _symmetric(root @ interaction @ root)
    spectrum, modes = eigh(feedback)
    generalized_modes = u @ root @ modes
    projector = u @ u.T
    return dict(basis=u, projector=projector, rank=int(keep.sum()),
                bare_eigenvalues=w, chi0_active=a1, chi_active=b1,
                I_active=interaction, I=u @ interaction @ u.T,
                K_active=np.linalg.inv(b1), K=u @ np.linalg.inv(b1) @ u.T,
                feedback_eigenvalues=spectrum, feedback_modes=generalized_modes,
                stability_eigenvalues=1-spectrum,
                reciprocity_bare=_norm(a-a.T), reciprocity=_norm(b-b.T),
                bare_null_leakage=_norm(a-a @ projector),
                screened_null_leakage=_norm(b-b @ projector))


def frozen_response(chi, free, frozen, *, rtol=1e-10):
    """Response of free populations with frozen populations held fixed.

    Computes the Schur complement of the frozen block. Singular frozen
    blocks use a pseudoinverse only when the cross block lies in its range.
    """
    a = np.asarray(chi, float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("A square response is required")
    free, frozen = list(free), list(frozen)
    idx = free + frozen
    if not free or len(set(idx)) != len(idx) or any(i < 0 or i >= len(a) for i in idx):
        raise ValueError("Free and frozen indices must be disjoint and valid")
    aa = a[np.ix_(free, free)]
    if not frozen:
        return aa.copy()
    ab, ba, bb = (a[np.ix_(i, j)] for i, j in
                  ((free, frozen), (frozen, free), (frozen, frozen)))
    left, singular, right = np.linalg.svd(bb, full_matrices=False)
    cutoff = rtol * np.linalg.norm(a, ord=2)
    inverse = np.zeros_like(singular)
    np.divide(1., singular, out=inverse, where=singular > cutoff)
    inv = (right.T * inverse) @ left.T
    if _norm(bb @ inv @ ba - ba) > rtol * max(1., _norm(ba)) or \
       _norm(ab @ inv @ bb - ab) > rtol * max(1., _norm(ab)):
        raise ValueError("Singular frozen block has incompatible cross response")
    return aa - ab @ inv @ ba


def analyze_frozen(chi0, chi, free, frozen, **kwargs):
    """Analyze effective responses after holding selected populations fixed."""
    return analyze(frozen_response(chi0, free, frozen),
                   frozen_response(chi, free, frozen), **kwargs)
