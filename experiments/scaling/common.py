"""Synthetic GLMMs for the scalability study.

Model: C crossed grouping factors with k levels each (random intercepts),
p fixed effects, N = m * k observations, each observation assigned to one
random level of every factor.

    z_c ~ N(0, tau_c^2 I_k)                    latent, D = C * k
    eta = X beta + sum_c z_c[g_c]
    theta = (beta (p), log tau (C)[, log phi or log sigma])

Families: gaussian (exact check), poisson, bernoulli (logit), negbin
(mean mu, dispersion phi: var = mu + mu^2 / phi).
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from jax.scipy.special import gammaln

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
jax.config.update("jax_enable_x64", True)

import laplace as lp  # noqa: E402

FAMILIES = ("gaussian", "poisson", "bernoulli", "negbin")


def loglik_fn(family, p, C):
    extra = p + C  # index of the family's own hyperparameter, if any
    if family == "gaussian":
        return lambda y, e, th: -0.5 * jnp.log(2 * jnp.pi) - th[extra] \
            - 0.5 * ((y - e) / jnp.exp(th[extra])) ** 2
    if family == "poisson":
        return lambda y, e, th: y * e - jnp.exp(e) - gammaln(y + 1)
    if family == "bernoulli":
        return lambda y, e, th: y * e - jnp.logaddexp(0.0, e)
    if family == "negbin":
        def ll(y, e, th):
            phi = jnp.exp(th[extra])
            return (gammaln(y + phi) - gammaln(phi) - gammaln(y + 1)
                    + phi * th[extra] + y * e - (y + phi) * jnp.logaddexp(th[extra], e))
        return ll
    raise ValueError(family)


@dataclass
class Problem:
    family: str
    C: int
    k: int
    p: int
    m: int
    model: object
    y: np.ndarray
    X: np.ndarray
    groups: np.ndarray        # (C, N)
    theta_true: np.ndarray
    z_true: np.ndarray

    @property
    def D(self):
        return self.C * self.k

    @property
    def P(self):
        return self.theta_true.size


def make_problem(family="poisson", C=2, k=50, p=2, m=5, tau=0.6, seed=0,
                 ordering="best") -> Problem:
    rng = np.random.default_rng(seed)
    N = m * k
    D = C * k
    groups = np.stack([rng.permutation(np.arange(N) % k) for _ in range(C)])
    X = np.column_stack([np.ones(N)] + [rng.normal(size=N) for _ in range(p - 1)]) \
        if p > 0 else np.zeros((N, 0))
    beta = np.concatenate([[0.3], rng.normal(0, 0.3, max(p - 1, 0))])[:p]
    if family == "bernoulli":
        beta = beta.copy()
        if p:
            beta[0] = 0.0
    log_tau = np.full(C, np.log(tau))
    z = rng.normal(0, tau, (C, k))
    eta = X @ beta + sum(z[c][groups[c]] for c in range(C))
    extra = []
    if family == "gaussian":
        sigma = 0.5
        y = eta + rng.normal(0, sigma, N)
        extra = [np.log(sigma)]
    elif family == "poisson":
        y = rng.poisson(np.exp(eta)).astype(float)
    elif family == "bernoulli":
        y = rng.binomial(1, 1 / (1 + np.exp(-eta))).astype(float)
    elif family == "negbin":
        phi = 3.0
        mu = np.exp(eta)
        y = rng.poisson(rng.gamma(phi, mu / phi)).astype(float)
        extra = [np.log(phi)]
    theta = np.concatenate([beta, log_tau, extra])

    rows = np.concatenate([np.arange(N)] * C)
    cols = np.concatenate([c * k + groups[c] for c in range(C)])
    A = sp.csr_matrix((np.ones(N * C), (rows, cols)), shape=(N, D))
    Xj = jnp.asarray(X)
    reps = np.repeat(np.arange(C), k)

    model = lp.LatentGaussianModel(
        A=A, prior_pattern=sp.eye(D),
        prior_precision=lambda th: jnp.exp(-2 * th[p:p + C])[reps],
        prior_logdet=lambda th: -2 * k * jnp.sum(th[p:p + C]),
        loglik=loglik_fn(family, p, C),
        offset=(lambda th: Xj @ th[:p]) if p else None,
        ordering=ordering)
    return Problem(family, C, k, p, m, model, y, X, groups, theta, z.ravel())


def exact_gaussian_logml(prob: Problem, theta):
    """log N(y; X beta, sigma^2 I + A T A^T), via the Woodbury identity (dense in D)."""
    p, C, k = prob.p, prob.C, prob.k
    A = sp.csr_matrix(prob.model.A).toarray()
    tau2 = np.repeat(np.exp(2 * theta[p:p + C]), k)
    s2 = np.exp(2 * theta[p + C])
    r = prob.y - prob.X @ theta[:p]
    N = r.size
    F = np.diag(1 / tau2) + A.T @ A / s2
    Lf = np.linalg.cholesky(F)
    x = A.T @ r / s2
    sol = np.linalg.solve(Lf, x)
    logdet = N * np.log(s2) + np.sum(np.log(tau2)) + 2 * np.sum(np.log(np.diag(Lf)))
    quad = r @ r / s2 - sol @ sol
    return -0.5 * (N * np.log(2 * np.pi) + logdet + quad)


def timeit(f, *args, reps=5):
    """(compile+first-call seconds, median steady-state seconds)."""
    t0 = time.perf_counter()
    jax.block_until_ready(f(*args))
    first = time.perf_counter() - t0
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*args))
        ts.append(time.perf_counter() - t0)
    return first, float(np.median(ts))


from mixedjax.loo import psis  # noqa: E402  (installed from ../mixedjax)


def khat(logw):
    return float(psis(np.asarray(logw))[1])
