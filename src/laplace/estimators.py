"""Estimators of log p(y | theta) with z integrated out.

For draws z_i = T(E_i) from a proposal q,

    p_hat(y | theta, E) = (1/n) sum_i  p(z_i | theta) p(y | z_i, theta) / q(z_i),

which is unbiased for p(y | theta) whenever the E_i are N(0, I) (any q).

Methods
-------
laplace : the deterministic Laplace approximation (biased; n = 0).
pm      : pseudo-marginal. E ~ N(0, I) is a latent variable of the
          sampler, so the extended target (theta, E) has the exact
          posterior of theta as its marginal.
qmc     : E = Phi^{-1}(fixed scrambled Sobol points). Deterministic;
          only asymptotically unbiased (bias shrinks with n and with
          proposal quality).
rqmc    : E = Phi^{-1}((P + U) mod 1) with a random shift U ~ U(0,1)^d
          (Cranley-Patterson); each point is marginally uniform, so the
          estimate is unbiased and the extended target (theta, U) is exact.
          U is usually updated by independence MH steps (see
          `rqmc_u_step`) between gradient-based theta updates. theta is
          fixed during that update, so the proposal (mode, factorization,
          prior log-determinant) is built once and shared by the current
          shift and every proposed shift (`Marginal.rqmc_logml_shifts`).

Latent recovery: given (theta, E) from the extended target, picking z_i
with probability proportional to its weight is an exact posterior draw of z.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp, ndtri
from scipy.stats import qmc as _qmc

from . import proposal as _prop
import sparse_cholesky as _sc


@dataclass
class Marginal:
    """Configured marginal-likelihood estimator for one model and dataset.

    model : LatentGaussianModel
    y     : observations
    n     : number of importance draws per evaluation
    gradient : "adla" (default): proposal location = converged mode, with the
            paper's hand-derived ADLA gradient (Alg. 2-3) in sparse form;
            "adjoint": same mode, gradient assembled by JAX around an
            implicit-function VJP of the mode (identical values and cost);
            "unroll": K Newton steps, differentiated through every step
    K     : Newton steps for gradient="unroll" (ignored otherwise)
    tol, max_iter : convergence of the mode for "adla" / "adjoint"
    nu    : None for a Gaussian proposal, else Student-t degrees of freedom
    tails : "mvt" (shared radius) or "independent" (per whitened coordinate)
    damping, z0, line_search : passed to `proposal.newton`
    """

    model: object
    y: object
    n: int = 8
    K: int = 4
    nu: float | None = None
    damping: float = 1.0
    z0: object = None
    line_search: bool = True
    tails: str = "mvt"
    gradient: str = "adla"
    tol: float = 1e-9
    max_iter: int = 50

    @property
    def base_dim(self):
        return _prop.base_dim(self.model.D, self.nu, self.tails)

    # -- building blocks ---------------------------------------------------
    def _prior(self, theta):
        q = self.model.prior_precision(theta)
        return q, self.model.Q_logdet(q, theta)

    def proposal(self, theta, q=None):
        if q is None:
            q, _ = self._prior(theta)
        return _prop.build(self.model, theta, self.y, q, self.K, self.nu,
                           self.z0, self.damping, self.line_search, self.tails,
                           self.gradient, self.tol, self.max_iter)

    def prepare(self, theta):
        """Everything in the weights that depends on theta only:
        (prior precision values, prior log-determinant, proposal)."""
        q, logdetQ = self._prior(theta)
        return q, logdetQ, self.proposal(theta, q)

    def log_weights_prepared(self, prep, theta, E):
        """log weights (n,) and draws z (n, D) given `prepare(theta)`."""
        m = self.model
        q, logdetQ, prop = prep
        z, lq = prop.sample_and_log_prob(E)
        ll = jax.vmap(lambda zz: jnp.sum(m.loglik(self.y, m.eta(zz, theta), theta)))(z)
        lp = m.log_prior_z(z, q, logdetQ)
        return lp + ll - lq, z

    def log_weights(self, theta, E):
        """log weights (n,) and draws z (n, D) for base normals E (n, base_dim)."""
        return self.log_weights_prepared(self.prepare(theta), theta, E)

    # -- estimators -------------------------------------------------------
    def logml(self, theta, E):
        """log p_hat(y | theta, E). Use with E ~ N(0, I) (pm), qmc or rqmc points."""
        lw, _ = self.log_weights(theta, E)
        return logsumexp(lw) - jnp.log(lw.shape[0])

    def laplace(self, theta):
        """Laplace approximation at the proposal location (the mode by default)."""
        m = self.model
        q, logdetQ = self._prior(theta)
        prop = _prop.build(m, theta, self.y, q, self.K, None, self.z0, self.damping,
                           self.line_search, "mvt", self.gradient, self.tol, self.max_iter)
        ll = jnp.sum(m.loglik(self.y, m.eta(prop.m, theta), theta))
        return (m.log_prior_z(prop.m, q, logdetQ) + ll
                + 0.5 * m.D * jnp.log(2 * jnp.pi) - 0.5 * prop.logdetH)

    def sample_latent(self, key, theta, E):
        """Exact draw of z | theta, y given (theta, E) from the extended target."""
        lw, z = self.log_weights(theta, E)
        return z[jax.random.categorical(key, lw)]

    def diagnostics(self, theta, E):
        """Log-weight variance and effective sample size for one evaluation."""
        lw, _ = self.log_weights(theta, E)
        w = jnp.exp(lw - jnp.max(lw))
        return {"logw_var": jnp.var(lw), "ess": jnp.sum(w) ** 2 / jnp.sum(w**2)}

    # -- base points ------------------------------------------------------
    def pm_normals(self, key):
        return jax.random.normal(key, (self.n, self.base_dim))

    def qmc_uniforms(self, seed=0, scramble=True):
        """(n, base_dim) Sobol points (n should be a power of 2)."""
        s = _qmc.Sobol(d=self.base_dim, scramble=scramble, seed=seed)
        return jnp.asarray(s.random(self.n))

    def qmc_normals(self, seed=0):
        return uniforms_to_normals(self.qmc_uniforms(seed))

    def rqmc_normals(self, P, U):
        """Phi^{-1}((P + U) mod 1) for fixed points P and shift U (base_dim,)."""
        return uniforms_to_normals(jnp.mod(P + U, 1.0))

    def rqmc_logml_shifts(self, theta, P, Us, prep=None):
        """log p_hat(y | theta, U_j) for shifts Us (r, base_dim) -> (r,).

        The proposal is built once (one mode solve, one factorization) and
        reused for all r shifts; only the r * n draws, likelihood terms and
        log-sum-exps are computed per shift, in one batch."""
        if prep is None:
            prep = self.prepare(theta)
        r, n = Us.shape[0], P.shape[0]
        E = self.rqmc_normals(P[None], Us[:, None]).reshape(r * n, -1)
        lw, _ = self.log_weights_prepared(prep, theta, E)
        lw = lw.reshape(r, n)
        return logsumexp(lw, axis=1) - jnp.log(n)

    # -- RQMC: the paper's coordinate-wise update (Algorithm 4) -------------
    def rqmc_coordinate_sweep(self, key, theta, P, U, step=0.1, incremental=True):
        """One sweep of random-walk MH over the coordinates of U (paper Alg. 4).

        For d = 0..base_dim-1: propose U'[d] = (U[d] + Uniform(-step, step)) % 1,
        accept with prob min(1, p_hat(U') / p_hat(U)). theta is fixed, so the
        proposal (mode, factor of H, log-determinants) is built once per sweep.

        incremental=False: each coordinate re-evaluates all n draws (n
            triangular solves + n likelihood sums), i.e. the scheme as written,
            O(n * cost(solve)) per coordinate.
        incremental=True (Gaussian proposal): changing U[d] moves every draw
            z_i along ONE direction c_d = H^{-1/2} e_d, shared by all n draws:
            z_i' = z_i + delta_i c_d. So per coordinate: one solve for c_d,
            then n rank-1 updates of eta_i = A z_i and of z_i' Q z_i'. The
            whitened log q is separable in the coordinates.
        Returns (U, logml, n_accepted)."""
        if incremental and self.nu is not None:
            raise ValueError("incremental sweep needs a Gaussian proposal (nu=None)")
        prep = self.prepare(theta)
        q, logdetQ, prop = prep
        d_all = U.shape[0]
        k_steps, k_acc = jax.random.split(key)
        steps = jax.random.uniform(k_steps, (d_all,), minval=-step, maxval=step)
        logus = jnp.log(jax.random.uniform(k_acc, (d_all,)))
        lse = lambda lw: logsumexp(lw) - jnp.log(lw.shape[0])

        if not incremental:
            def body(carry, d):
                U, l, na = carry
                U1 = U.at[d].set(jnp.mod(U[d] + steps[d], 1.0))
                l1 = self.rqmc_logml_shifts(theta, P, U1[None], prep)[0]
                acc = logus[d] < l1 - l
                return (jnp.where(acc, U1, U), jnp.where(acc, l1, l), na + acc), None
            l0 = self.rqmc_logml_shifts(theta, P, U[None], prep)[0]
            (U, l, na), _ = jax.lax.scan(body, (U, l0, 0), jnp.arange(d_all))
            return U, l, na

        m = self.model
        y = self.y
        sym, L = prop.L.sym, prop.L
        Amv = lambda v: jax.ops.segment_sum(m.A_vals * v[m.A_cols], m.A_rows,
                                            num_segments=m.N)
        ll_sum = jax.vmap(lambda e: jnp.sum(m.loglik(y, e, theta)))
        E = self.rqmc_normals(P, U)                           # (n, D), permuted space
        z = prop.m + prop._whiten_inv(E)
        Qz = jax.vmap(lambda zz: m.Q_matvec(q, zz))(z)
        zQz = jnp.sum(z * Qz, axis=1)
        eta = jax.vmap(lambda zz: m.eta(zz, theta))(z)
        ll = ll_sum(eta)
        r2 = jnp.sum(E**2, axis=1)
        const = 0.5 * logdetQ - 0.5 * prop.logdetH
        lw_of = lambda zQz, ll, r2: -0.5 * zQz + ll + 0.5 * r2 + const

        def body(carry, d):
            U, E, Qz, zQz, eta, ll, r2, l, na = carry
            e_d = jnp.zeros(d_all).at[d].set(1.0)
            c = _sc.solve_Lt(sym, L, e_d[:, None])[:, 0][sym.iperm]   # H^{-1/2} e_d
            Qc, Ac = m.Q_matvec(q, c), Amv(c)
            Ud = jnp.mod(U[d] + steps[d], 1.0)
            Ed = uniforms_to_normals(jnp.mod(P[:, d] + Ud, 1.0))
            dl = Ed - E[:, d]
            zQz1 = zQz + 2 * dl * (Qz @ c) + dl**2 * (c @ Qc)
            eta1 = eta + dl[:, None] * Ac
            ll1 = ll_sum(eta1)
            r21 = r2 + Ed**2 - E[:, d] ** 2
            l1 = lse(lw_of(zQz1, ll1, r21))
            acc = logus[d] < l1 - l
            w = lambda new, old: jnp.where(acc, new, old)
            return (w(U.at[d].set(Ud), U), w(E.at[:, d].set(Ed), E),
                    w(Qz + dl[:, None] * Qc, Qz), w(zQz1, zQz), w(eta1, eta),
                    w(ll1, ll), w(r21, r2), w(l1, l), na + acc), None

        l0 = lse(lw_of(zQz, ll, r2))
        out, _ = jax.lax.scan(body, (U, E, Qz, zQz, eta, ll, r2, l0, 0), jnp.arange(d_all))
        return out[0], out[7], out[8]


def uniforms_to_normals(u):
    return ndtri(jnp.clip(u, 1e-12, 1 - 1e-12))


def rqmc_u_step(key, logml_of_shifts, U, n_props=1):
    """Independence MH update of the RQMC shift U given theta.

    logml_of_shifts : (r, d) shifts -> (r,) log p_hat(y | theta, U_j), theta
        fixed (e.g. ``lambda Us: marg.rqmc_logml_shifts(theta, P, Us)``).
    n_props : number of MH proposals U' ~ U(0,1)^d chained in this update.

    Proposals of an independence sampler do not depend on the current state,
    so the current shift and all n_props proposals are evaluated in ONE call
    (one proposal build); the accept/reject chain is then a scalar scan.
    Each step accepts with prob min(1, p_hat(U') / p_hat(U)).
    Returns (U_new, logml_new, n_accepted)."""
    k1, k2 = jax.random.split(key)
    props = jax.random.uniform(k1, (n_props,) + U.shape, dtype=U.dtype)
    ls = logml_of_shifts(jnp.concatenate([U[None], props]))
    logu = jnp.log(jax.random.uniform(k2, (n_props,)))

    def body(carry, j):
        idx, l = carry
        acc = logu[j] < ls[j + 1] - l
        return (jnp.where(acc, j + 1, idx), jnp.where(acc, ls[j + 1], l)), acc

    (idx, l), accs = jax.lax.scan(body, (0, ls[0]), jnp.arange(n_props))
    allU = jnp.concatenate([U[None], props])
    return allU[idx], l, jnp.sum(accs)
