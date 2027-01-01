"""Experiment E: cost of one RQMC U | theta update, old vs shared proposal.

old    : two full logml calls (current U, proposed U'), each with its own mode
         solve and factorization -- the scheme as written.
shared : one proposal build, current + n_props shifts evaluated in one batch
         (`rqmc_u_step` with `Marginal.rqmc_logml_shifts`).
grad   : one value_and_grad of the RQMC logml (= one leapfrog step) for scale.
n = 64, adjoint, at theta_true."""
import json, warnings
warnings.filterwarnings("ignore")
import jax, jax.numpy as jnp
from common import lp, make_problem, timeit


def old_step(marg, P):
    def step(key, th, U):
        f = lambda U: marg.logml(th, marg.rqmc_normals(P, U))
        k1, k2 = jax.random.split(key)
        l0 = f(U)                                     # proposal build #1
        U1 = jax.random.uniform(k1, U.shape)
        l1 = f(U1)                                    # proposal build #2
        acc = jnp.log(jax.random.uniform(k2)) < l1 - l0
        return jnp.where(acc, U1, U), jnp.where(acc, l1, l0), acc
    return jax.jit(step)


def new_step(marg, P, r):
    return jax.jit(lambda key, th, U: lp.rqmc_u_step(
        key, lambda Us: marg.rqmc_logml_shifts(th, P, Us), U, r))


with open("results/exp_e_rqmc_step.jsonl", "w") as fh:
    for fam in ("poisson", "bernoulli"):
        for C, k in ((2, 25), (2, 100), (2, 400), (1, 800), (1, 3200)):
            prob = make_problem(fam, C=C, k=k, p=2, m=5)
            marg = lp.Marginal(prob.model, jnp.asarray(prob.y), n=64)
            P = marg.qmc_uniforms(0)
            th = jnp.asarray(prob.theta_true)
            U = jax.random.uniform(jax.random.PRNGKey(1), (marg.base_dim,))
            key = jax.random.PRNGKey(2)
            r = dict(family=fam, C=C, k=k, D=prob.D, n=64)
            r["old"] = timeit(old_step(marg, P), key, th, U)[1]
            for npr in (1, 4, 16):
                r[f"new{npr}"] = timeit(new_step(marg, P, npr), key, th, U)[1]
            r["build"] = timeit(jax.jit(lambda t: marg.prepare(t)[2].m), th)[1]
            g = jax.jit(jax.value_and_grad(lambda t, U: marg.logml(t, marg.rqmc_normals(P, U))))
            r["grad"] = timeit(g, th, U)[1]
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print({x: (round(v * 1e3, 2) if isinstance(v, float) else v) for x, v in r.items()}, flush=True)
