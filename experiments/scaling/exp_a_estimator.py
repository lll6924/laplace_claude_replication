"""Experiment A: estimator quality and cost vs latent dimension D, family,
observations per latent (m) and Newton steps K, at theta = theta_true.

For each setting: S = 2048 log weights per K -> var(log w), k-hat, ESS/S;
sd of log p_hat at n = 1, 4, 16, 64 (from disjoint groups of the K = 2 draws);
Laplace error vs reference (exact for gaussian, else IS with K = 4, S = 2048);
jit time of value_and_grad(log p_hat) at n = 4, K = 2 and of the Laplace
approximation.
"""
import json
import sys
import warnings
warnings.filterwarnings("ignore")
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from common import FAMILIES, exact_gaussian_logml, khat, lp, make_problem, timeit

S, BATCH = 2048, 256
KS = (0, 1, 2, 4)


def run(family, k, m, C=2, p=2, seed=0):
    prob = make_problem(family, C=C, k=k, p=p, m=m, seed=seed)
    th = jnp.asarray(prob.theta_true)
    y = jnp.asarray(prob.y)
    out = dict(family=family, C=C, k=k, D=prob.D, m=m, N=prob.y.size, p=p, P=prob.P)
    lws = {}
    for K in KS + ("t4",):
        nu = 5.0 if K == "t4" else None
        marg = lp.Marginal(prob.model, y, n=BATCH, K=4 if K == "t4" else K, nu=nu)
        f = jax.jit(lambda E: marg.log_weights(th, E)[0])
        key = jax.random.PRNGKey(100 + (9 if K == "t4" else K))
        lw = np.concatenate([np.asarray(f(jax.random.normal(kk, (BATCH, marg.base_dim))))
                             for kk in jax.random.split(key, S // BATCH)])
        lws[K] = lw
        w = np.exp(lw - lw.max())
        const = np.var(lw) < 1e-12
        out[f"K{K}"] = dict(logw_var=float(np.var(lw)), khat=None if const else khat(lw),
                            ess_frac=float(w.sum() ** 2 / (w**2).sum() / S))
    if family == "gaussian":
        ref = float(exact_gaussian_logml(prob, prob.theta_true))
        out["is_err_K4"] = float(logsumexp(lws[4]) - np.log(S) - ref)
    else:
        ref = float(logsumexp(lws[4]) - np.log(S))
    out["ref_logml"] = ref
    margL = lp.Marginal(prob.model, y, K=4)
    out["laplace_err"] = float(margL.laplace(th)) - ref
    margL1 = lp.Marginal(prob.model, y, K=1)
    out["laplace_K1_err"] = float(margL1.laplace(th)) - ref
    lw2 = lws[2]
    out["sd_logphat_K2"] = {n: float(np.std(logsumexp(lw2.reshape(-1, n), axis=1) - np.log(n)))
                            for n in (1, 4, 16, 64)}
    out["bias_logphat_K2"] = {n: float(np.mean(logsumexp(lw2.reshape(-1, n), axis=1)
                                               - np.log(n)) - ref) for n in (1, 4, 16, 64)}
    # timing
    marg = lp.Marginal(prob.model, y, n=4, K=2)
    E = marg.pm_normals(jax.random.PRNGKey(0))
    vg = jax.jit(jax.value_and_grad(lambda t, E: marg.logml(t, E), argnums=(0, 1)))
    out["t_compile_pm"], out["t_pm_vg"] = timeit(vg, th, E)
    vl = jax.jit(jax.value_and_grad(lambda t: margL.laplace(t)))
    out["t_compile_la"], out["t_la_vg"] = timeit(vl, th)
    return out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    settings = []
    if which in ("D", "all"):
        settings += [(f, k, 5) for f in FAMILIES for k in (25, 100, 400, 1600)]
    if which in ("m", "all"):
        settings += [(f, 100, m) for f in FAMILIES for m in (2, 20, 80)]
    path = f"results/exp_a_{which}.jsonl"
    with open(path, "w") as fh:
        for f, k, m in settings:
            t0 = time.time()
            try:
                r = run(f, k, m)
            except Exception as e:  # record and keep going
                r = dict(family=f, k=k, m=m, error=repr(e))
            r["wall"] = time.time() - t0
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(json.dumps({x: r.get(x) for x in ("family", "D", "m", "wall", "laplace_err", "error")}),
                  {K: r.get(f"K{K}") for K in KS + ("t4",)}, flush=True)
