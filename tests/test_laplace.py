import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp
from scipy import stats
from scipy.special import gammaln, logsumexp, roots_hermite

jax.config.update("jax_enable_x64", True)

import laplace as lp


def ri_model(k=12, per=5, family="poisson", seed=0, prior_logdet=True):
    """Random-intercept model: z_g ~ N(0, tau^2), eta = b0 + z_g. theta = (b0, log tau[, log sigma])."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(k), per)
    N = g.size
    A = sp.csr_matrix((np.ones(N), (np.arange(N), g)), shape=(N, k))
    z = rng.normal(0, 0.7, k)
    eta = 0.3 + z[g]
    if family == "poisson":
        y = rng.poisson(np.exp(eta)).astype(float)
        ll = lambda y, e, th: y * e - jnp.exp(e) - jax.scipy.special.gammaln(y + 1)
    elif family == "gaussian":
        y = eta + rng.normal(0, 0.5, N)
        ll = lambda y, e, th: jax.scipy.stats.norm.logpdf(y, e, jnp.exp(th[2]))
    m = lp.LatentGaussianModel(
        A=A, prior_pattern=sp.eye(k),
        prior_precision=lambda th: jnp.full(k, jnp.exp(-2 * th[1])),
        loglik=ll, offset=lambda th: jnp.full(N, th[0]),
        prior_logdet=(lambda th: -2 * k * th[1]) if prior_logdet else None)
    return m, y, g


def exact_gaussian_logml(m, y, theta):
    A = np.asarray(sp.csr_matrix(m.A).todense())
    tau, sig = np.exp(theta[1]), np.exp(theta[2])
    C = tau**2 * A @ A.T + sig**2 * np.eye(len(y))
    return stats.multivariate_normal(np.full(len(y), theta[0]), C).logpdf(y)


def quad_poisson_logml(y, g, k, theta, order=80):
    x, w = roots_hermite(order)
    tau = np.exp(theta[1])
    tot = 0.0
    for j in range(k):
        yj = y[g == j]
        z = np.sqrt(2) * tau * x
        e = theta[0] + z[:, None]
        l = (yj * e - np.exp(e)).sum(1) - gammaln(yj + 1).sum()
        tot += logsumexp(l, b=w) - 0.5 * np.log(np.pi)
    return tot


def test_H_matches_dense():
    m, y, g = ri_model(family="poisson")
    th = jnp.array([0.2, -0.3])
    q = m.prior_precision(th)
    W = jnp.linspace(0.5, 2.0, m.N)
    H = m.H_dense(m.H_values(q, W))
    A = np.asarray(sp.csr_matrix(m.A).todense())
    ref = np.diag(np.asarray(q)) + A.T @ np.diag(np.asarray(W)) @ A
    np.testing.assert_allclose(H, ref, atol=1e-12)


@pytest.mark.parametrize("nu", [None, 5.0])
def test_gaussian_weights_constant_and_exact(nu):
    m, y, g = ri_model(family="gaussian")
    th = jnp.array([0.1, -0.4, np.log(0.5)])
    marg = lp.Marginal(m, jnp.asarray(y), n=16, K=1, nu=nu)
    E = marg.pm_normals(jax.random.PRNGKey(0))
    lw, _ = marg.log_weights(th, E)
    exact = exact_gaussian_logml(m, y, np.asarray(th))
    np.testing.assert_allclose(marg.laplace(th), exact, atol=1e-8)
    if nu is None:  # proposal is the exact posterior -> constant weights
        np.testing.assert_allclose(lw, exact, atol=1e-8)
    else:           # t proposal: weights vary but are unbiased; check a big n
        big = lp.Marginal(m, jnp.asarray(y), n=20000, K=1, nu=nu)
        est = big.logml(th, big.pm_normals(jax.random.PRNGKey(1)))
        assert abs(est - exact) < 0.05


def test_prior_logdet_from_factor():
    m1, y, _ = ri_model(prior_logdet=True)
    m2, _, _ = ri_model(prior_logdet=False)
    th = jnp.array([0.1, -0.4])
    q = m1.prior_precision(th)
    np.testing.assert_allclose(m1.Q_logdet(q, th), m2.Q_logdet(q, th), atol=1e-10)


@pytest.mark.parametrize("nu", [None, 4.0])
def test_proposal_logprob(nu):
    m, y, g = ri_model(family="poisson", k=6, per=3)
    th = jnp.array([0.2, -0.2])
    marg = lp.Marginal(m, jnp.asarray(y), K=3, nu=nu)
    prop = marg.proposal(th)
    E = jax.random.normal(jax.random.PRNGKey(2), (50, marg.base_dim))
    z, lq = prop.sample_and_log_prob(E)
    np.testing.assert_allclose(lq, prop.log_prob(z), atol=1e-8)
    Hinv = np.linalg.inv(np.asarray(m.H_dense(_h(m, jnp.asarray(y), th, prop))))
    if nu is None:
        ref = stats.multivariate_normal(np.asarray(prop.m), Hinv).logpdf(np.asarray(z))
    else:
        ref = stats.multivariate_t(np.asarray(prop.m), Hinv, df=nu).logpdf(np.asarray(z))
    np.testing.assert_allclose(lq, ref, atol=1e-8)


def _h(m, y, th, prop):
    q = m.prior_precision(th)
    _, _, W = m.loglik_derivs(y, m.eta(prop.m, th), th)
    return m.H_values(q, W)


def test_poisson_accuracy_and_unbiasedness():
    m, y, g = ri_model(family="poisson", k=10, per=4)
    th = np.array([0.2, -0.3])
    truth = quad_poisson_logml(y, g, 10, th)
    marg = lp.Marginal(m, jnp.asarray(y), n=4096, K=4)
    est = marg.logml(jnp.asarray(th), marg.pm_normals(jax.random.PRNGKey(0)))
    assert abs(est - truth) < 0.04          # MC sd at n=4096 is ~0.01
    assert abs(marg.laplace(jnp.asarray(th)) - truth) < 0.2
    # unbiasedness of p_hat (not log p_hat): n = 1, two Newton steps
    small = lp.Marginal(m, jnp.asarray(y), n=1, K=2)
    f = jax.jit(jax.vmap(lambda E: small.logml(jnp.asarray(th), E)))
    E = jax.random.normal(jax.random.PRNGKey(3), (40000, 1, small.base_dim))
    ratio = np.exp(np.asarray(f(E)) - truth)
    se = ratio.std() / np.sqrt(ratio.size)
    assert abs(ratio.mean() - 1) < 4 * se + 1e-3


def test_qmc_rqmc():
    m, y, g = ri_model(family="poisson", k=10, per=4)
    th = np.array([0.2, -0.3])
    truth = quad_poisson_logml(y, g, 10, th)
    marg = lp.Marginal(m, jnp.asarray(y), n=256, K=3)
    assert abs(marg.logml(jnp.asarray(th), marg.qmc_normals(0)) - truth) < 0.02
    P = marg.qmc_uniforms(0)
    th = jnp.asarray(th)
    f = lambda Us: marg.rqmc_logml_shifts(th, P, Us)
    U = jnp.full(marg.base_dim, 0.3)
    for r in (1, 5):
        U2, l2, acc = lp.rqmc_u_step(jax.random.PRNGKey(0), f, U, n_props=r)
        assert U2.shape == U.shape and 0 <= acc <= r
        # the returned value is the estimate at the returned shift
        np.testing.assert_allclose(l2, marg.logml(th, marg.rqmc_normals(P, U2)), atol=1e-10)


def test_rqmc_shared_proposal_matches_separate():
    """Batched shifts with one proposal build == one full logml call per shift."""
    for nu, tails in ((None, "mvt"), (5.0, "mvt"), (5.0, "independent")):
        m, y, g = ri_model(family="poisson", k=10, per=4)
        th = jnp.array([0.2, -0.3])
        marg = lp.Marginal(m, jnp.asarray(y), n=16, nu=nu, tails=tails)
        P = marg.qmc_uniforms(0)
        Us = jax.random.uniform(jax.random.PRNGKey(1), (6, marg.base_dim))
        got = marg.rqmc_logml_shifts(th, P, Us)
        want = jnp.stack([marg.logml(th, marg.rqmc_normals(P, U)) for U in Us])
        np.testing.assert_allclose(got, want, atol=1e-10)


def test_rqmc_u_step_invariance():
    """Independence MH on U must leave U(0,1)^d * p_hat(U)/p(y) invariant:
    starting from that target (weighted resample), the marginal of p_hat after
    one step keeps the target mean E[p_hat^2]/E[p_hat]."""
    m, y, g = ri_model(family="poisson", k=6, per=3)
    th = jnp.array([0.2, 0.3])
    marg = lp.Marginal(m, jnp.asarray(y), n=2)
    P = marg.qmc_uniforms(0)
    f = lambda Us: marg.rqmc_logml_shifts(th, P, Us)
    key = jax.random.PRNGKey(3)
    pool = jax.random.uniform(key, (20000, marg.base_dim))
    lpool = f(pool)
    w = jnp.exp(lpool - lpool.max())
    target_mean = float(jnp.sum(w * lpool) / jnp.sum(w))
    idx = jax.random.categorical(jax.random.PRNGKey(4), jnp.log(w), shape=(4000,))
    keys = jax.random.split(jax.random.PRNGKey(5), 4000)
    step = jax.jit(jax.vmap(lambda k, U: lp.rqmc_u_step(k, f, U, n_props=3)[1]))
    after = step(keys, pool[idx])
    se = float(jnp.std(lpool[idx]) / np.sqrt(4000))
    assert abs(float(after.mean()) - target_mean) < 5 * se + 1e-3


def test_gradient_matches_finite_difference():
    m, y, g = ri_model(family="poisson", k=8, per=4)
    for nu in (None, 5.0):
        marg = lp.Marginal(m, jnp.asarray(y), n=4, K=2, nu=nu)
        E = marg.pm_normals(jax.random.PRNGKey(5))
        f = lambda th: marg.logml(th, E)
        th = jnp.array([0.2, -0.3])
        gr = jax.grad(f)(th)
        h = 1e-6
        fd = [(f(th + h * e) - f(th - h * e)) / (2 * h) for e in jnp.eye(2)]
        np.testing.assert_allclose(gr, fd, rtol=1e-5, atol=1e-6)


def test_sample_latent_shape():
    m, y, g = ri_model(family="poisson", k=8, per=4)
    marg = lp.Marginal(m, jnp.asarray(y), n=8, K=2)
    z = marg.sample_latent(jax.random.PRNGKey(0), jnp.array([0.2, -0.3]),
                           marg.pm_normals(jax.random.PRNGKey(1)))
    assert z.shape == (8,)


def test_independent_t_tails():
    m, y, g = ri_model(family="poisson", k=6, per=3)
    th = jnp.array([0.2, -0.2])
    marg = lp.Marginal(m, jnp.asarray(y), K=4, nu=4.0, tails="independent")
    assert marg.base_dim == 2 * m.D
    prop = marg.proposal(th)
    E = jax.random.normal(jax.random.PRNGKey(2), (50, marg.base_dim))
    z, lq = prop.sample_and_log_prob(E)
    np.testing.assert_allclose(lq, prop.log_prob(z), atol=1e-8)
    # with the dense factor: z = m + L_p^{-T} t, density |L| prod t(t_i)
    Ld = np.asarray(prop.L.to_dense())
    t = (Ld.T @ np.asarray(z - prop.m)[:, prop.L.sym.perm].T).T
    ref = 0.5 * float(prop.logdetH) + stats.t(4.0).logpdf(t).sum(1)
    np.testing.assert_allclose(lq, ref, atol=1e-8)
    # unbiased: large-n estimate matches quadrature
    truth = quad_poisson_logml(y, g, 6, np.asarray(th))
    big = lp.Marginal(m, jnp.asarray(y), n=20000, K=4, nu=4.0, tails="independent")
    assert abs(big.logml(th, big.pm_normals(jax.random.PRNGKey(1))) - truth) < 0.03


@pytest.mark.parametrize("family", ["poisson", "gaussian"])
def test_adjoint_gradient(family):
    """Adjoint (implicit-function) gradient: matches finite differences and the
    unrolled gradient at convergence, for both the IS estimator and Laplace."""
    m, y, g = ri_model(family=family, k=8, per=4)
    th = jnp.array([0.2, -0.3] + ([np.log(0.5)] if family == "gaussian" else []))
    adj = lp.Marginal(m, jnp.asarray(y), n=4, gradient="adjoint")
    unr = lp.Marginal(m, jnp.asarray(y), n=4, K=30, gradient="unroll")
    E = adj.pm_normals(jax.random.PRNGKey(5))
    for f_adj, f_unr in ((lambda t: adj.logml(t, E), lambda t: unr.logml(t, E)),
                         (adj.laplace, unr.laplace)):
        np.testing.assert_allclose(f_adj(th), f_unr(th), atol=1e-10)
        ga, gu = jax.grad(f_adj)(th), jax.grad(f_unr)(th)
        np.testing.assert_allclose(ga, gu, rtol=1e-7, atol=1e-8)
        h = 1e-6
        fd = [(f_adj(th + h * e) - f_adj(th - h * e)) / (2 * h) for e in jnp.eye(th.size)]
        np.testing.assert_allclose(ga, fd, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("family", ["poisson", "gaussian"])
def test_adla_gradient_matches_adjoint(family):
    """Paper's hand-derived ADLA (sparse) == autodiff adjoint, for IS and Laplace."""
    m, y, g = ri_model(family=family, k=8, per=4)
    th = jnp.array([0.2, -0.3] + ([np.log(0.5)] if family == "gaussian" else []))
    a = lp.Marginal(m, jnp.asarray(y), n=4, gradient="adla")
    b = lp.Marginal(m, jnp.asarray(y), n=4, gradient="adjoint")
    E = a.pm_normals(jax.random.PRNGKey(5))
    for fa, fb in ((lambda t: a.logml(t, E), lambda t: b.logml(t, E)), (a.laplace, b.laplace)):
        np.testing.assert_allclose(fa(th), fb(th), atol=1e-12)
        np.testing.assert_allclose(jax.grad(fa)(th), jax.grad(fb)(th), rtol=1e-10, atol=1e-12)


def test_adjoint_converges_from_far():
    m, y, g = ri_model(family="poisson", k=8, per=4)
    th = jnp.array([3.0, 1.5])           # far from the data: Newton needs many steps
    z = lp.mode(m, th, jnp.asarray(y))
    np.testing.assert_allclose(lp.proposal._grad_z(m, th, jnp.asarray(y), z), 0, atol=1e-8)


def test_rqmc_coordinate_sweep_incremental_matches_naive():
    """Paper's Algorithm 4: incremental rank-1 sweep == recomputing every draw."""
    for fam, C in (("poisson", 2), ("bernoulli", 1)):
        import sys, os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "scaling"))
        from common import make_problem
        prob = make_problem(fam, C=C, k=12, p=2, m=4)
        marg = lp.Marginal(prob.model, jnp.asarray(prob.y), n=8)
        P = marg.qmc_uniforms(0)
        th = jnp.asarray(prob.theta_true)
        U = jax.random.uniform(jax.random.PRNGKey(2), (marg.base_dim,))
        key = jax.random.PRNGKey(7)
        Ui, li, ai = marg.rqmc_coordinate_sweep(key, th, P, U, step=0.3, incremental=True)
        Un, ln, an = marg.rqmc_coordinate_sweep(key, th, P, U, step=0.3, incremental=False)
        np.testing.assert_allclose(Ui, Un, atol=1e-12)
        np.testing.assert_allclose(li, ln, atol=1e-8)
        assert int(ai) == int(an) and 0 < int(ai) <= marg.base_dim
        # the carried value is the estimate at the final shift
        np.testing.assert_allclose(li, marg.logml(th, marg.rqmc_normals(P, Ui)), atol=1e-8)


def test_rqmc_coordinate_sweep_invariance():
    """Coordinate random-walk MH leaves U(0,1)^d * p_hat(U) invariant."""
    m, y, g = ri_model(family="poisson", k=6, per=3)
    th = jnp.array([0.2, 0.3])
    marg = lp.Marginal(m, jnp.asarray(y), n=2)
    P = marg.qmc_uniforms(0)
    f = lambda Us: marg.rqmc_logml_shifts(th, P, Us)
    pool = jax.random.uniform(jax.random.PRNGKey(3), (20000, marg.base_dim))
    lpool = f(pool)
    w = jnp.exp(lpool - lpool.max())
    target_mean = float(jnp.sum(w * lpool) / jnp.sum(w))
    idx = jax.random.categorical(jax.random.PRNGKey(4), jnp.log(w), shape=(4000,))
    keys = jax.random.split(jax.random.PRNGKey(5), 4000)
    sweep = jax.jit(jax.vmap(lambda k, U: marg.rqmc_coordinate_sweep(k, th, P, U, 0.5)[1]))
    after = sweep(keys, pool[idx])
    se = float(jnp.std(lpool[idx]) / np.sqrt(4000))
    assert abs(float(after.mean()) - target_mean) < 5 * se + 1e-3
