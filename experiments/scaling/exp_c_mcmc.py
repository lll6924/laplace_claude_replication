"""Experiment C: posterior of theta from MCMC with the latent field
marginalized (laplace / pm / qmc / rqmc) vs full NUTS over theta and all
latents (non-centered). Also used for the hyperparameter sweep (vary p, C).

usage: python exp_c_mcmc.py <family> <k> <C> <p> <method> [n] [K] [seed] [m] [gradient] [n_props]
method rqmc: U-step with the proposal built once per sweep, n_props proposals;
method rqmc_old: the scheme as written (two full logml calls per U-step).
method rqmc_coord / rqmc_coord_naive: the paper's Algorithm 4 (random-walk MH,
Uniform(-0.1, 0.1), one step per coordinate of U), incremental or recomputing.
writes one JSON line to results/exp_c.jsonl
"""
import os
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import json
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin
from numpyro.infer import HMCGibbs, MCMC, NUTS

from common import lp, make_problem
from laplace import numpyro as lpn

CHAINS, WARMUP, SAMPLES = 4, 500, 1000
TREE = 8  # max tree depth (255 leapfrog steps), same for every method


def theta_prior(prob):
    p, C = prob.p, prob.C
    parts = [numpyro.sample("beta", dist.Normal(0, 2).expand([p]).to_event(1))] if p else []
    parts.append(numpyro.sample("log_tau", dist.Normal(-0.5, 1).expand([C]).to_event(1)))
    if prob.family in ("gaussian", "negbin"):
        parts.append(numpyro.sample("log_extra", dist.Normal(0, 1).expand([1]).to_event(1)))
    return jnp.concatenate(parts)


def model_full(prob):
    th = theta_prior(prob)
    p, C, k = prob.p, prob.C, prob.k
    zeta = numpyro.sample("zeta", dist.Normal().expand([C * k]).to_event(1))
    z = zeta * jnp.repeat(jnp.exp(th[p:p + C]), k)
    eta = prob.model.eta(z, th)
    numpyro.factor("y", jnp.sum(prob.model.loglik(jnp.asarray(prob.y), eta, th)))


def theta_of(prob, sites):
    parts = [sites["beta"]] if prob.p else []
    parts.append(sites["log_tau"])
    if prob.family in ("gaussian", "negbin"):
        parts.append(sites["log_extra"])
    return jnp.concatenate(parts)


def old_rqmc_gibbs_fn(marg, theta_fn, P):
    """U-step as written in the scheme: mode solve + factorization for U and for U'."""
    def gibbs_fn(rng_key, gibbs_sites, hmc_sites):
        th = theta_fn(hmc_sites)
        f = lambda U: marg.logml(th, marg.rqmc_normals(P, U))
        U = gibbs_sites["y_U"]
        k1, k2 = jax.random.split(rng_key)
        U1 = jax.random.uniform(k1, U.shape)
        acc = jnp.log(jax.random.uniform(k2)) < f(U1) - f(U)
        return {"y_U": jnp.where(acc, U1, U)}
    return gibbs_fn


def run(family, k, C, p, method, n=8, K=4, seed=0, m=5, gradient="unroll", n_props=1):
    prob = make_problem(family, C=C, k=k, p=p, m=m, seed=seed)
    y = jnp.asarray(prob.y)
    marg = lp.Marginal(prob.model, y, n=n, K=K, gradient=gradient)
    P = marg.qmc_uniforms(0)

    if method == "full":
        kernel = NUTS(lambda: model_full(prob), max_tree_depth=TREE)
    else:
        def model():
            th = theta_prior(prob)
            lpn.marginal_factor("y", marg, th, method="rqmc" if method.startswith("rqmc") else method,
                                points=P)
        if method == "rqmc":
            kernel = HMCGibbs(NUTS(model, max_tree_depth=TREE), gibbs_fn=lpn.rqmc_gibbs_fn(
                "y", marg, lambda s: theta_of(prob, s), points=P, n_props=n_props),
                gibbs_sites=["y_U"])
        elif method.startswith("rqmc_coord"):
            kernel = HMCGibbs(NUTS(model, max_tree_depth=TREE), gibbs_fn=lpn.rqmc_gibbs_fn(
                "y", marg, lambda s: theta_of(prob, s), points=P, update="coordinate",
                incremental=not method.endswith("naive")), gibbs_sites=["y_U"])
        elif method == "rqmc_old":
            kernel = HMCGibbs(NUTS(model, max_tree_depth=TREE), gibbs_fn=old_rqmc_gibbs_fn(
                marg, lambda s: theta_of(prob, s), P), gibbs_sites=["y_U"])
        else:
            kernel = NUTS(model, max_tree_depth=TREE)
    warmup, samples = WARMUP, SAMPLES
    if C >= 2 and C * k >= 800 and method != "full":   # crossed D >= 800: ~30+ ms per step
        warmup, samples = 300, 300
    mcmc = MCMC(kernel, num_warmup=warmup, num_samples=samples, num_chains=CHAINS,
                chain_method="parallel", progress_bar=False)
    t0 = time.perf_counter()
    mcmc.run(jax.random.PRNGKey(seed), extra_fields=("diverging", "num_steps")
             if not method.startswith("rqmc") else ())
    s = jax.block_until_ready(mcmc.get_samples(group_by_chain=True))  # dispatch is async
    wall = time.perf_counter() - t0
    th = np.asarray(jax.vmap(jax.vmap(lambda d: theta_of(prob, d)))(
        {kk: s[kk] for kk in ("beta", "log_tau", "log_extra") if kk in s}))
    ess = np.asarray(effective_sample_size(th))
    rhat = np.asarray(split_gelman_rubin(th))
    out = dict(family=family, k=k, C=C, p=p, m=m, gradient=gradient, D=prob.D, P=prob.P, N=prob.y.size,
               method=method, n=n, K=K, seed=seed, wall=wall, warmup=warmup, samples=samples, wall_blocked=True,
               mean=th.reshape(-1, prob.P).mean(0).tolist(),
               sd=th.reshape(-1, prob.P).std(0).tolist(),
               ess=ess.tolist(), rhat=rhat.tolist(), min_ess=float(ess.min()),
               min_ess_per_s=float(ess.min() / wall), max_rhat=float(rhat.max()),
               theta_true=prob.theta_true.tolist())
    if method.startswith("rqmc"):
        Us = np.asarray(s["y_U"])                       # (chains, draws, d)
        moved = np.any(Us[:, 1:] != Us[:, :-1], axis=-1)
        out["u_accept"] = float(moved.mean())        # fraction of sweeps U changed
        out["u_coord_accept"] = float(np.mean(Us[:, 1:] != Us[:, :-1]))  # per coordinate
        out["n_props"] = n_props if method == "rqmc" else 1
    else:
        ex = mcmc.get_extra_fields(group_by_chain=True)
        out["divergences"] = int(np.sum(ex["diverging"]))
        out["mean_steps"] = float(np.mean(ex["num_steps"]))
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    family, k, C, p, method = a[0], int(a[1]), int(a[2]), int(a[3]), a[4]
    n = int(a[5]) if len(a) > 5 else 8
    K = int(a[6]) if len(a) > 6 else 4
    seed = int(a[7]) if len(a) > 7 else 0
    m = int(a[8]) if len(a) > 8 else 5
    gradient = a[9] if len(a) > 9 else "unroll"
    n_props = int(a[10]) if len(a) > 10 else 1
    try:
        r = run(family, k, C, p, method, n, K, seed, m, gradient, n_props)
    except Exception as e:
        r = dict(family=family, k=k, C=C, p=p, m=m, gradient=gradient, method=method,
                 n=n, K=K, error=repr(e))
    with open("results/exp_c.jsonl", "a") as fh:
        fh.write(json.dumps(r) + "\n")
    print(json.dumps({x: r.get(x) for x in ("family", "D", "P", "method", "n", "K", "wall",
                                             "min_ess", "max_rhat", "divergences", "u_accept", "error")}),
          flush=True)
