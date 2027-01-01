"""Latent Gaussian models in precision form.

    z | theta      ~ N(0, Q(theta)^{-1})                 (D latent variables)
    eta            = A z + offset(theta)                 (N linear predictors)
    y_i | eta_i    ~ exp(loglik(y_i, eta_i, theta))      (independent)

Q(theta) has a fixed sparsity pattern, given once; the model supplies only
its values. The joint Hessian

    H(z, theta) = Q(theta) + A^T W(eta) A,   W = -d^2 loglik / d eta^2,

therefore also has a fixed pattern (pattern(Q) | pattern(A^T A)), so a
single symbolic analysis serves every Newton step, log-determinant and
draw. The package knows nothing about formulas: a frontend (mixedjax, a
GMRF or spatial model) builds Q's pattern, A and the likelihood.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

import sparse_cholesky as sc


def _keys(r, c, D):
    return np.asarray(r, np.int64) * D + np.asarray(c, np.int64)


def _lower_coo(M) -> sp.coo_matrix:
    M = sp.tril(sp.csr_matrix(M)).tocoo()
    order = np.lexsort((M.col, M.row))
    return sp.coo_matrix((M.data[order], (M.row[order], M.col[order])), shape=M.shape)


@dataclass
class LatentGaussianModel:
    """A latent Gaussian model with a sparse prior precision.

    Parameters
    ----------
    A : (N, D) scipy.sparse matrix (or dense array)
        Design map from latent z to the linear predictor.
    prior_pattern : (D, D) scipy.sparse matrix
        Sparsity pattern of Q(theta). Only the lower triangle is used and
        values are ignored; its entries define the order of the values that
        `prior_precision` returns (row-major over the lower triangle, see
        `prior_rows` / `prior_cols` after construction).
    prior_precision : theta -> (nnz_lower_Q,) array
        Values of the lower triangle of Q(theta), in pattern order.
    loglik : (y, eta, theta) -> (N,) array
        Elementwise log-likelihood. Its first two derivatives in eta are
        taken by JAX.
    offset : theta -> (N,) array, optional
        Added to A z (fixed effects, for example). Default 0.
    prior_logdet : theta -> scalar, optional
        log det Q(theta). If omitted it is computed from a sparse Cholesky
        of Q (a second symbolic analysis, done once). Supplying it saves one
        factorization per evaluation when it is known in closed form.
    ordering : passed to `sparse_cholesky.analyze` for H.
    w_floor : float
        W is clipped below at this value, keeping H positive definite for
        likelihoods that are not log-concave. Any H yields a valid
        proposal; only its quality changes.
    """

    A: object
    prior_pattern: object
    prior_precision: Callable
    loglik: Callable
    offset: Callable | None = None
    prior_logdet: Callable | None = None
    ordering: object = "best"
    w_floor: float = 0.0
    _built: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        A = sp.csr_matrix(self.A)
        self.N, self.D = A.shape
        D = self.D
        A.sort_indices()
        rows = np.repeat(np.arange(self.N), np.diff(A.indptr))
        self.A_rows = jnp.asarray(rows)
        self.A_cols = jnp.asarray(A.indices)
        self.A_vals = jnp.asarray(A.data, float)

        P = sp.csr_matrix(self.prior_pattern, dtype=float, copy=True)
        P.data[:] = 1.0                       # structure only (explicit zeros count)
        if P.shape != (D, D):
            raise ValueError(f"prior_pattern must be {D} x {D}")
        Qp = _lower_coo(P)
        if np.count_nonzero(Qp.row == Qp.col) != D:
            raise ValueError("prior_pattern must include the full diagonal")
        self.prior_rows, self.prior_cols = Qp.row, Qp.col

        # Pattern of H (lower): Q | A^T A.
        Aabs = sp.csr_matrix((np.ones(A.nnz), A.indices, A.indptr), shape=A.shape)
        Hp = _lower_coo(P + Aabs.T @ Aabs)
        self.H_rows, self.H_cols = Hp.row, Hp.col
        hkeys = _keys(Hp.row, Hp.col, D)

        def where(r, c):
            k = _keys(r, c, D)
            i = np.searchsorted(hkeys, k)
            assert np.all(hkeys[i] == k)
            return i

        self._q_to_H = jnp.asarray(where(Qp.row, Qp.col))
        # A^T W A: for each observation n, every pair (i >= j) of its nonzeros.
        obs, pos, prod = [], [], []
        indptr, idx, val = A.indptr, A.indices, A.data
        for n in range(self.N):
            c, v = idx[indptr[n]:indptr[n + 1]], val[indptr[n]:indptr[n + 1]]
            ii, jj = np.meshgrid(np.arange(c.size), np.arange(c.size), indexing="ij")
            keep = c[ii] >= c[jj]
            r_, c_ = c[ii][keep], c[jj][keep]
            obs.append(np.full(r_.size, n))
            pos.append(where(r_, c_))
            prod.append((v[ii] * v[jj])[keep])
        self._w_obs = jnp.asarray(np.concatenate(obs))
        self._w_pos = jnp.asarray(np.concatenate(pos))
        self._w_prod = jnp.asarray(np.concatenate(prod), float)
        self._q_off = jnp.asarray(Qp.row != Qp.col)

        full = Hp + sp.tril(Hp, -1).T
        self.sym = sc.analyze(full.tocsr(), ordering=self.ordering)
        self._H_to_sym = jnp.asarray(where(self.sym.a_rows, self.sym.a_cols))
        self.sym_Q = None
        if self.prior_logdet is None:
            Qfull = Qp + sp.tril(Qp, -1).T
            self.sym_Q = sc.analyze(Qfull.tocsr(), ordering=self.ordering)
            qkeys = _keys(Qp.row, Qp.col, D)
            k = _keys(self.sym_Q.a_rows, self.sym_Q.a_cols, D)
            self._Q_to_symQ = jnp.asarray(np.searchsorted(qkeys, k))
        self._built = True

    # -- pieces ------------------------------------------------------------
    def eta(self, z, theta):
        e = jax.ops.segment_sum(self.A_vals * z[self.A_cols], self.A_rows,
                                num_segments=self.N)
        return e if self.offset is None else e + self.offset(theta)

    def At(self, r):
        return jax.ops.segment_sum(self.A_vals * r[self.A_rows], self.A_cols,
                                   num_segments=self.D)

    def Q_matvec(self, q, z):
        """Q z from lower-triangle values q."""
        r, c = jnp.asarray(self.prior_rows), jnp.asarray(self.prior_cols)
        out = jax.ops.segment_sum(q * z[c], r, num_segments=self.D)
        return out + jax.ops.segment_sum(jnp.where(self._q_off, q, 0.0) * z[r], c,
                                         num_segments=self.D)

    def Q_logdet(self, q, theta):
        if self.prior_logdet is not None:
            return self.prior_logdet(theta)
        L = sc.factorize(self.sym_Q, q[self._Q_to_symQ])
        return sc.logdet(self.sym_Q, L)

    def log_prior_z(self, z, q, logdetQ):
        """log N(z; 0, Q^{-1}); z may be (D,) or (n, D)."""
        quad = jnp.sum(z * jax.vmap(lambda zz: self.Q_matvec(q, zz))(jnp.atleast_2d(z)),
                       axis=-1).reshape(z.shape[:-1])
        return -0.5 * (self.D * jnp.log(2 * jnp.pi) - logdetQ + quad)

    def loglik_derivs(self, y, eta, theta):
        """(sum loglik, d loglik / d eta, -d^2 loglik / d eta^2), elementwise."""
        f = lambda e: jnp.sum(self.loglik(y, e, theta))
        val, g = jax.value_and_grad(f)(eta)
        _, h = jax.jvp(jax.grad(f), (eta,), (jnp.ones_like(eta),))
        return val, g, jnp.maximum(-h, self.w_floor)

    def H_values(self, q, W):
        """Lower-triangle values of Q + A^T W A in H-pattern order."""
        h = jnp.zeros(self.H_rows.size, dtype=jnp.result_type(q, W))
        h = h.at[self._q_to_H].add(q)
        return h.at[self._w_pos].add(self._w_prod * W[self._w_obs])

    def factor_H(self, h):
        return sc.factorize(self.sym, h[self._H_to_sym])

    def H_dense(self, h):
        M = jnp.zeros((self.D, self.D), h.dtype).at[self.H_rows, self.H_cols].set(h)
        return M + jnp.tril(M, -1).T
