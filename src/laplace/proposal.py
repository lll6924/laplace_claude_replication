"""Proposals q(z | theta, y) built from truncated Newton.

The estimators only need q to be a proper density that covers the
posterior: unbiasedness of the importance-sampling estimate holds for ANY
such q (it does not need the exact mode). So the default proposal is

    location m = K Newton steps from z0 (a fixed function of theta),
    precision  H(m) = Q(theta) + A^T W(m) A,

with gradients taken by unrolling the K steps. No optimality condition
and no implicit-function-theorem adjoint is needed. K = 0 gives the
prior-centred proposal; large K approaches the full Laplace approximation.

Draws are written as deterministic maps of standard normal base variates
E (shape (n, D) for Gaussian, (n, D + 1) for Student-t: the last column
drives the chi-square radius). That one representation serves PM (E is a
latent variable with a N(0, I) prior), QMC (E = Phi^{-1}(Sobol points)) and
RQMC (E = Phi^{-1}((points + U) mod 1)).

z0 must not depend on the chain's history (e.g. the previous mode), or the
extended target is no longer correct.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaincinv, gammaln, ndtr

import sparse_cholesky as sc


TAILS = ("mvt", "independent")


def base_dim(D, nu, tails="mvt"):
    if nu is None:
        return D
    return D + 1 if tails == "mvt" else 2 * D


def _log_t1(x, nu):
    return (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * jnp.log(nu * jnp.pi)
            - 0.5 * (nu + 1) * jnp.log1p(x**2 / nu))


def _chi2(e, nu):
    """chi^2_nu variate from a standard normal e (inverse CDF)."""
    return 2.0 * gammaincinv(nu / 2.0, jnp.clip(ndtr(e), 1e-15, 1 - 1e-15))


@jax.tree_util.register_pytree_node_class
class Proposal:
    """Location m, scale H^{-1} (H = L L^T in sparse_cholesky's permuted
    space), and tails:

    nu=None                     Gaussian.
    nu > 0, tails="mvt"         multivariate t: one shared chi^2 radius. In
                                high D this is a poor proposal (the shared
                                radius scales all D coordinates at once).
    nu > 0, tails="independent" z = m + L^{-T} t with independent t_nu
                                coordinates t_i: exact density
                                1/2 log det H + sum_i log t_nu(t_i).
    """

    def __init__(self, m, L, logdetH, nu=None, tails="mvt"):
        if tails not in TAILS:
            raise ValueError(f"tails must be one of {TAILS}")
        self.m, self.L, self.logdetH, self.nu, self.tails = m, L, logdetH, nu, tails

    def tree_flatten(self):
        return (self.m, self.L, self.logdetH), (self.nu, self.tails)

    @classmethod
    def tree_unflatten(cls, aux, leaves):
        return cls(*leaves, nu=aux[0], tails=aux[1])

    @property
    def D(self):
        return self.m.shape[-1]

    @property
    def base_dim(self):
        return base_dim(self.D, self.nu, self.tails)

    def _whiten_inv(self, eps):
        """x with x ~ N(0, H^{-1}) for eps ~ N(0, I); eps (n, D) -> (n, D)."""
        sym = self.L.sym
        xp = sc.solve_Lt(sym, self.L, eps.T)          # (D, n), permuted space
        return xp[sym.iperm].T

    def sample_and_log_prob(self, E):
        """z (n, D) and log q(z) (n,) from base normals E (n, base_dim)."""
        D = self.D
        eps = E[:, :D]
        r2 = jnp.sum(eps**2, axis=1)
        x = self._whiten_inv(eps)
        if self.nu is None:
            z = self.m + x
            lq = -0.5 * (D * jnp.log(2 * jnp.pi) - self.logdetH + r2)
            return z, lq
        nu = self.nu
        if self.tails == "independent":
            sym = self.L.sym
            # t coordinates live in the permuted (whitened) space.
            t = eps * jnp.sqrt(nu / _chi2(E[:, D:], nu))
            z = self.m + sc.solve_Lt(sym, self.L, t.T)[sym.iperm].T
            lq = 0.5 * self.logdetH + jnp.sum(_log_t1(t, nu), axis=1)
            return z, lq
        # chi^2_nu radius from the extra normal coordinate, by inverse CDF.
        s2 = nu / _chi2(E[:, D], nu)
        z = self.m + jnp.sqrt(s2)[:, None] * x
        maha = s2 * r2                                   # (z-m)^T H (z-m)
        lq = (gammaln((nu + D) / 2) - gammaln(nu / 2) - 0.5 * D * jnp.log(nu * jnp.pi)
              + 0.5 * self.logdetH - 0.5 * (nu + D) * jnp.log1p(maha / nu))
        return z, lq

    def log_prob(self, z):
        """log q(z) for z (n, D) (for diagnostics / tests)."""
        d = z - self.m
        sym = self.L.sym
        Ltd = _Lt_matvec(self.L, d)
        maha = jnp.sum(Ltd**2, axis=1)
        D = self.D
        if self.nu is None:
            return -0.5 * (D * jnp.log(2 * jnp.pi) - self.logdetH + maha)
        nu = self.nu
        if self.tails == "independent":
            return 0.5 * self.logdetH + jnp.sum(_log_t1(Ltd, nu), axis=1)
        return (gammaln((nu + D) / 2) - gammaln(nu / 2) - 0.5 * D * jnp.log(nu * jnp.pi)
                + 0.5 * self.logdetH - 0.5 * (nu + D) * jnp.log1p(maha / nu))


def _Lt_matvec(L, d):
    """Rows of L^T d_p (permuted) for d (n, D); via the dense factor (tests only)."""
    sym = L.sym
    Ld = L.to_dense()
    return (Ld.T @ d[:, sym.perm].T).T


def _log_joint(model, theta, y, q, z):
    """log p(y | z, theta) + log N(z; 0, Q^{-1}) up to z-free terms."""
    return (jnp.sum(model.loglik(y, model.eta(z, theta), theta))
            - 0.5 * z @ model.Q_matvec(q, z))


def _grad_z(model, theta, y, z):
    """grad_z log p(z, y | theta); theta enters through Q, the offset and the likelihood."""
    q = model.prior_precision(theta)
    _, g, _ = model.loglik_derivs(y, model.eta(z, theta), theta)
    return -model.Q_matvec(q, z) + model.At(g)


def _step(model, theta, y, q, z, damping, line_search):
    """One (line-searched) Newton step; returns (z_new, max |change|)."""
    eta = model.eta(z, theta)
    _, g, W = model.loglik_derivs(y, eta, theta)
    grad = -model.Q_matvec(q, z) + model.At(g)
    L = model.factor_H(model.H_values(q, W))
    d = sc.solve(model.sym, L, grad)
    if not line_search:
        z_new = z + damping * d
    else:
        alphas = damping * jnp.array([1.0, 0.5, 0.25, 0.125], dtype=z.dtype)
        cand = z + alphas[:, None] * d
        f = jax.vmap(lambda c: _log_joint(model, theta, y, q, c))(cand)
        f = jnp.where(jnp.isfinite(f), f, -jnp.inf)
        z_new = cand[jnp.argmax(f)]
    return z_new, jnp.max(jnp.abs(z_new - z))


def _z_init(model, dtype, z0):
    return jnp.zeros(model.D, dtype=dtype) if z0 is None else jnp.asarray(z0, dtype)


def newton(model, theta, y, q, K: int, z0=None, damping: float = 1.0,
           line_search: bool = True):
    """K Newton steps on log p(z | theta, y) from z0 (default 0), differentiated
    by unrolling (lax.scan): the backward pass runs through all K steps.

    With line_search (default), each step takes the step size in
    damping * {1, 1/2, 1/4, 1/8} that maximizes the log joint (a few
    likelihood evaluations, no extra factorization). Plain Newton from z = 0
    overshoots badly for count data. The choice is a deterministic function
    of theta, so the estimator stays unbiased."""
    z = _z_init(model, q.dtype, z0)
    if K > 0:
        z, _ = jax.lax.scan(
            lambda z, _: (_step(model, theta, y, q, z, damping, line_search)[0], None),
            z, None, length=K)
    return z


def mode(model, theta, y, z0=None, tol: float = 1e-9, max_iter: int = 50,
         damping: float = 1.0, line_search: bool = True):
    """Posterior mode z*(theta) by Newton iterated to tolerance, with the
    ADJOINT (implicit-function) gradient.

    Forward: a while_loop until max |step| < tol (or max_iter). Nothing in the
    loop is differentiated or stored.
    Backward: at the mode, grad_z log p(z*, theta) = 0, so
        dz*/dtheta = H^{-1} d(grad_z log p)/dtheta,  H = Q + A^T W A,
    and for a cotangent zbar,
        thetabar = vjp_theta[grad_z log p(z*, .)](H^{-1} zbar):
    one factorization, one solve and one VJP, whatever the iteration count.

    The iteration is still a deterministic function of theta, so the IS
    estimators stay unbiased. If it stops short of the exact mode, the
    gradient is that of a nearby function; HMC stays exact (leapfrog with any
    position-dependent force is reversible and volume-preserving, and the
    accept step uses the exact density), only acceptance can drop slightly.
    """

    @jax.custom_vjp
    def _mode(theta):
        q = model.prior_precision(theta)
        z = _z_init(model, q.dtype, z0)

        def cond(s):
            _, i, delta = s
            return (i < max_iter) & (delta > tol)

        def body(s):
            z, i, _ = s
            z, delta = _step(model, theta, y, q, z, damping, line_search)
            return z, i + 1, delta

        z, _, _ = jax.lax.while_loop(cond, body, (z, 0, jnp.asarray(jnp.inf, q.dtype)))
        return z

    def fwd(theta):
        z = _mode(theta)
        return z, (z, theta)

    def bwd(res, zbar):
        z, theta = res
        q = model.prior_precision(theta)
        _, _, W = model.loglik_derivs(y, model.eta(z, theta), theta)
        L = model.factor_H(model.H_values(q, W))
        u = sc.solve(model.sym, L, zbar)
        _, vjp = jax.vjp(lambda t: _grad_z(model, t, y, z), theta)
        return vjp(u)

    _mode.defvjp(fwd, bwd)
    return _mode(theta)


def _newton_loop(model, theta, y, q, z0, tol, max_iter, damping, line_search):
    z = _z_init(model, q.dtype, z0)

    def cond(s):
        _, i, delta = s
        return (i < max_iter) & (delta > tol)

    def body(s):
        z, i, _ = s
        z, delta = _step(model, theta, y, q, z, damping, line_search)
        return z, i + 1, delta

    z, _, _ = jax.lax.while_loop(cond, body, (z, 0, jnp.asarray(jnp.inf, q.dtype)))
    return z


def _W_and_dW(model, y, eta, theta):
    """W = -d2 loglik/d eta2 (floored) and dW/d eta = -d3 loglik (0 where floored)."""
    f = lambda e: jnp.sum(model.loglik(y, e, theta))
    h = lambda e: jax.jvp(jax.grad(f), (e,), (jnp.ones_like(e),))[1]
    negh, dnegh = jax.jvp(lambda e: -h(e), (eta,), (jnp.ones_like(eta),))
    W = jnp.maximum(negh, model.w_floor)
    return W, jnp.where(negh > model.w_floor, dnegh, 0.0)


def mode_adla(model, theta, y, z0=None, tol: float = 1e-9, max_iter: int = 50,
              damping: float = 1.0, line_search: bool = True):
    """(z_hat, h): the mode and the lower-triangle values of H = Q + A^T W A
    there, with the hand-derived ADLA gradient of Lai, Margossian & Sheldon
    (Algorithms 2-3; Margossian 2023), written in precision form so that all
    linear algebra is sparse.

    Covariance form (paper) -> precision form (here):
      K = Z Sigma Z^T       -> Q(theta), the sparse prior precision of z
      Sigma_hat = (K^-1+W)^-1 -> H^{-1}; only its entries on pattern(H) are
                               ever needed (the selected inverse), which the
                               caller gets as the cotangent hbar of log det H
      VJP_K, VJP_W, VJP_c   -> one VJP of theta -> (h(theta, z fixed),
                               c(z fixed, theta)), c = grad_z log p(z, y | theta)

    Backward, for cotangents (zbar, hbar):
      wbar   = d<hbar, h>/dW             (= diag(A Hinv A^T) when hbar = dlogdetH/dh)
      zbar  += A^T (wbar * dW/deta)      (the paper's s: third derivatives)
      u      = H^{-1} zbar               (one sparse solve)
      thbar  = VJP_theta[h](hbar) + VJP_theta[c](u)
    Nothing in the Newton iteration is differentiated.
    """

    @jax.custom_vjp
    def _f(theta):
        q = model.prior_precision(theta)
        z = _newton_loop(model, theta, y, q, z0, tol, max_iter, damping, line_search)
        W, _ = _W_and_dW(model, y, model.eta(z, theta), theta)
        return z, model.H_values(q, W)

    def fwd(theta):
        z, h = _f(theta)
        return (z, h), (z, h, theta)

    def bwd(res, cot):
        z, h, theta = res
        zbar, hbar = cot
        _, dW = _W_and_dW(model, y, model.eta(z, theta), theta)
        wbar = jax.ops.segment_sum(model._w_prod * hbar[model._w_pos], model._w_obs,
                                   num_segments=model.N)
        zbar = zbar + model.At(wbar * dW)
        u = sc.solve(model.sym, model.factor_H(h), zbar)

        def h_and_c(t):
            q = model.prior_precision(t)
            W, _ = _W_and_dW(model, y, model.eta(z, t), t)
            return model.H_values(q, W), _grad_z(model, t, y, z)

        _, vjp = jax.vjp(h_and_c, theta)
        return vjp((hbar, u))

    _f.defvjp(fwd, bwd)
    return _f(theta)


GRADIENTS = ("adjoint", "adla", "unroll")


def build(model, theta, y, q, K: int = 4, nu=None, z0=None, damping: float = 1.0,
          line_search: bool = True, tails: str = "mvt", gradient: str = "adla",
          tol: float = 1e-9, max_iter: int = 50):
    """Proposal with precision H evaluated at its location.

    gradient="adla" (default): converged mode; the paper's hand-derived
        ADLA gradient (Algorithms 2-3) in sparse precision form, `mode_adla`.
    gradient="adjoint": converged mode; JAX assembles the gradient around an
        implicit-function VJP of the mode (same values, same cost).
    gradient="unroll": location = K Newton steps, gradient by unrolling.
    """
    if gradient == "adla":
        m, h = mode_adla(model, theta, y, z0, tol, max_iter, damping, line_search)
        L = model.factor_H(h)
        return Proposal(m, L, sc.logdet(model.sym, L), nu, tails)
    if gradient == "adjoint":
        m = mode(model, theta, y, z0, tol, max_iter, damping, line_search)
    elif gradient == "unroll":
        m = newton(model, theta, y, q, K, z0, damping, line_search)
    else:
        raise ValueError(f"gradient must be one of {GRADIENTS}")
    _, _, W = model.loglik_derivs(y, model.eta(m, theta), theta)
    L = model.factor_H(model.H_values(q, W))
    return Proposal(m, L, sc.logdet(model.sym, L), nu, tails)
