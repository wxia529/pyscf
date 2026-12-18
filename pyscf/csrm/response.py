# SPDX-License-Identifier: Apache-2.0
"""Static unrestricted orbital response to -sum_k f_k Q_k."""
from dataclasses import dataclass
from inspect import signature
from types import MethodType
import numpy as np
from scipy.sparse.linalg import LinearOperator, minres, eigsh
from pyscf.scf import _response_functions  # register gen_response

_MINRES_TOL = "rtol" if "rtol" in signature(minres).parameters else "tol"


@dataclass
class Response:
    """Columns correspond to source coefficient vectors in the population space."""
    chi0: np.ndarray
    chi: np.ndarray
    sources: np.ndarray
    residuals: np.ndarray
    solver_info: np.ndarray
    transitions: list
    transition_gaps: np.ndarray
    bare_terms: object = None
    dm1: object = None


class _Rotations:
    def __init__(self, mf, space, gap_tol):
        if not mf.converged:
            raise ValueError("A converged reference SCF is required")
        if getattr(mf, "n_constraints", 0):
            raise ValueError("Use an unconstrained UHF/UKS reference")
        from pyscf.scf.uhf import UHF
        if not isinstance(mf, UHF):
            raise TypeError("An unrestricted UHF/UKS reference is required")
        if mf.mol is not space.mol:
            raise ValueError("Population space must use the reference molecule")
        self.mf = mf
        self.co, self.cv, self.gaps, self.shapes = [], [], [], []
        blocks = []
        self.transitions = []
        for spin in range(2):
            c = np.asarray(mf.mo_coeff[spin])
            occ = np.asarray(mf.mo_occ[spin])
            e = np.asarray(mf.mo_energy[spin])
            if np.iscomplexobj(c) or np.iscomplexobj(e):
                raise ValueError("Complex orbitals are unsupported")
            if not np.all(np.isclose(occ, 0) | np.isclose(occ, 1)):
                raise ValueError("Integer occupations are required")
            oi, vi = np.where(occ > .5)[0], np.where(occ < .5)[0]
            co, cv = c[:, oi], c[:, vi]
            gap = e[vi, None] - e[None, oi]
            if np.any(gap <= gap_tol):
                raise ValueError("Nonpositive or near-zero occupied–virtual gap")
            self.co.append(co)
            self.cv.append(cv)
            self.gaps.append(gap.ravel())
            self.shapes.append(gap.shape)
            self.transitions.extend((spin, int(i), int(a)) for a in vi for i in oi)
            q = space.operators[:, spin]
            b = np.einsum("pa,kpq,qi->aik", cv, q, co, optimize=True)
            blocks.append(b.reshape(-1, len(q)))
        self.sizes = [g.size for g in self.gaps]
        self.gap = np.concatenate(self.gaps)
        self.b = np.concatenate(blocks, axis=0)

    def density(self, x):
        result = []
        offset = 0
        for co, cv, shape, size in zip(self.co, self.cv, self.shapes, self.sizes):
            d = cv @ x[offset:offset+size].reshape(shape) @ co.T
            result.append(d + d.T)
            offset += size
        return np.asarray(result)

    def project(self, v):
        return np.concatenate([(cv.T @ v[s] @ co).ravel()
                               for s, (co, cv) in enumerate(zip(self.co, self.cv))])


def calculate(mf, space, sources=None, *, source_indices=None, self_consistent=True, tol=1e-10,
              maxiter=500, gap_tol=1e-8, transitions=False, ao_density=False,
              residual_atol=1e-10, residual_rtol=1e-8):
    """Compute d< Q >/df for perturbation -sum f_k Q_k.

    sources is a (nsources, noperators) array of field directions.
    source_indices selects unit fields by index. Both default to all
    unit sources and cannot be supplied together. bare_terms has shape
    (ntransitions,noperators,nsources), in alpha then beta virtual-major order.
    transitions lists (spin, occupied MO index, virtual MO index).
    dm1 has shape (nsources,2,nao,nao). The solver residual is absolute.
    Failed solves or true residuals above max(residual_atol,
    residual_rtol * ||rhs||) raise RuntimeError.
    """
    if not np.isfinite(residual_atol) or not np.isfinite(residual_rtol) or \
       residual_atol < 0 or residual_rtol < 0:
        raise ValueError("Residual tolerances must be finite and nonnegative")
    rot = _Rotations(mf, space, gap_tol)
    n = len(space.operators)
    if source_indices is not None:
        if sources is not None:
            raise ValueError("Supply sources or source_indices, not both")
        indices = list(source_indices)
        if not indices or any(not isinstance(i, (int, np.integer)) or
                              i < 0 or i >= n for i in indices):
            raise ValueError("Invalid source indices")
        sources = np.eye(n)[indices]
    sources = np.eye(n) if sources is None else np.atleast_2d(np.asarray(sources, float))
    if not len(sources) or sources.shape[1] != n or not np.all(np.isfinite(sources)):
        raise ValueError("Sources must have one coefficient per operator")
    rhs = rot.b @ sources.T
    bare = rhs / rot.gap[:, None]
    chi0 = 2 * rot.b.T @ bare
    if self_consistent and rot.gap.size:
        vind = mf.gen_response(hermi=1)
        def action(x):
            return rot.gap * x + rot.project(vind(rot.density(x)))
        h = LinearOperator((len(rot.gap),) * 2, matvec=action, dtype=float)
        xs, infos, residuals = [], [], []
        for column, b in enumerate(rhs.T):
            x, info = minres(h, b, maxiter=maxiter, **{_MINRES_TOL: tol})
            limit = max(residual_atol, residual_rtol * np.linalg.norm(b))
            error = b - action(x)
            residual = np.linalg.norm(error)
            # MINRES uses a backward-error stopping criterion. Refine successful
            # solves when their actual equation residual exceeds our limit.
            for _ in range(2):
                if info != 0 or not np.isfinite(residual) or residual <= limit:
                    break
                correction, info = minres(h, error, maxiter=maxiter,
                                          **{_MINRES_TOL: min(tol * .01, 1e-12)})
                x = x + correction
                error = b - action(x)
                residual = np.linalg.norm(error)
            if info != 0 or not np.all(np.isfinite(x)) or not np.isfinite(residual) or residual > limit:
                raise RuntimeError(f"MINRES failed for source column {column}: "
                                   f"info={info}, residual={residual:.6g}, limit={limit:.6g}")
            xs.append(x)
            infos.append(info)
            residuals.append(residual)
        x = np.asarray(xs).T
    else:
        x = bare
        infos = np.zeros(rhs.shape[1], dtype=int)
        residuals = np.zeros(rhs.shape[1])
    terms = 2 * rot.b[:, :, None] * bare[:, None, :] if transitions else None
    dm = np.asarray([rot.density(v) for v in x.T]) if ao_density else None
    chi = 2 * rot.b.T @ x
    if not np.all(np.isfinite(chi0)) or not np.all(np.isfinite(chi)):
        raise RuntimeError("Non-finite population response")
    return Response(chi0, chi, sources.copy(),
                    np.asarray(residuals), np.asarray(infos), rot.transitions,
                    rot.gap.copy(), terms, dm)


def finite_field(mf, space, direction, step=1e-4, *, conv_tol=1e-12,
                 conv_tol_grad=1e-8):
    """Independent +/- field SCFs, returning central population and AO derivatives.

    The original SCF is left unchanged. Both displaced SCFs must converge.
    """
    if getattr(mf, "n_constraints", 0):
        raise ValueError("Use an unconstrained reference")
    if not mf.converged or step <= 0:
        raise ValueError("Converged reference and positive step required")
    direction = np.asarray(direction, dtype=float)
    if direction.shape != (len(space.operators),):
        raise ValueError("Direction must have one coefficient per operator")
    perturbation = np.einsum("k,ksij->sij", direction, space.operators)
    h0 = mf.get_hcore()
    dm0 = mf.make_rdm1()
    densities = []
    for sign in (1, -1):
        trial = mf.copy()
        trial.verbose = 0
        trial.chkfile = None
        trial.conv_tol = conv_tol
        trial.conv_tol_grad = conv_tol_grad
        delta = -sign * step * perturbation
        trial.get_hcore = lambda mol=None, delta=delta: h0 + delta
        # UKS energy_elec expects a spin-independent hcore. Evaluate its
        # ordinary energy and add the explicit spin-dependent field energy.
        energy_elec = trial.energy_elec
        def field_energy(this, dm=None, h1e=None, vhf=None,
                         delta=delta, energy_elec=energy_elec):
            if dm is None:
                dm = this.make_rdm1()
            energy, interaction = energy_elec(dm, h0, vhf)
            return energy + np.einsum("sij,sji->", delta, dm).real, interaction
        trial.energy_elec = MethodType(field_energy, trial)
        trial.kernel(dm0=dm0)
        if not trial.converged:
            raise RuntimeError("Finite-field SCF did not converge")
        densities.append(trial.make_rdm1())
    dm1 = (densities[0] - densities[1]) / (2 * step)
    return space.values(dm1), dm1


def orbital_stability(mf, space, *, nroots=3, gap_tol=1e-8):
    """Lowest real collinear orbital Hessian eigenvalues (half-gradient units).

    Tests the full occupied-virtual space, including modes invisible to the
    chosen populations. Negative eigenvalues indicate an instability.
    """
    rot = _Rotations(mf, space, gap_tol)
    n = len(rot.gap)
    if not n or nroots < 1:
        raise ValueError("Nonempty rotations and positive nroots required")
    vind = mf.gen_response(hermi=1)
    def action(x):
        return rot.gap * x + rot.project(vind(rot.density(x)))
    h = LinearOperator((n, n), matvec=action, dtype=float)
    if n <= max(12, nroots + 1):
        matrix = np.column_stack([action(v) for v in np.eye(n)])
        asymmetry = np.linalg.norm(matrix - matrix.T)
        values = np.linalg.eigvalsh((matrix + matrix.T) / 2)[:nroots]
    else:
        values = np.sort(eigsh(h, k=min(nroots, n-1), which="SA",
                               return_eigenvectors=False))
        rng = np.random.RandomState(0)
        u, v = rng.normal(size=(2, n))
        asymmetry = abs(u @ action(v) - v @ action(u)) / (np.linalg.norm(u)*np.linalg.norm(v))
    return dict(eigenvalues=values, symmetry_error=float(asymmetry))


def density_conservation(mol, dm1):
    """Return changes in total electron number and spin population per source."""
    dm = np.asarray(dm1)
    if dm.ndim == 3:
        dm = dm[None]
    counts = np.einsum("ij,ksji->ks", mol.intor_symmetric("int1e_ovlp"), dm)
    return np.column_stack((counts.sum(axis=1), counts[:, 0] - counts[:, 1]))


def transition_completeness(mf, space):
    """Compare summed transition strengths with the AO closure identity.

    Returns the norm of the difference between B.T B and the occupied
    contraction with S^-1 - Cocc Cocc.T. A reduced MO space can give a
    nonzero error even when its own response is internally consistent.
    """
    rot = _Rotations(mf, space, 1e-8)
    s = mf.get_ovlp()
    sinv = np.linalg.inv(s)
    closure = np.zeros((len(space.operators),) * 2)
    for spin, co in enumerate(rot.co):
        qco = space.operators[:, spin] @ co
        virtual_metric = sinv - co @ co.T
        closure += np.einsum("kpi,pq,lqi->kl", qco, virtual_metric, qco, optimize=True)
    return float(np.linalg.norm(rot.b.T @ rot.b - closure))
