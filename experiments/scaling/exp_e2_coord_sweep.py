"""Experiment E2: cost of one U | theta update with the paper's coordinate-wise
random-walk MH (Algorithm 4): recompute all n draws per coordinate (naive, as
written) vs rank-1 incremental updates. n = 64, adjoint, theta_true. Also the
acceptance rate per coordinate at step 0.1."""
import json, warnings
warnings.filterwarnings("ignore")
import jax, jax.numpy as jnp
from common import lp, make_problem, timeit

with open("results/exp_e2_coord_sweep.jsonl", "w") as fh:
    for fam in ("poisson", "bernoulli"):
        for C, k in ((2, 25), (2, 100), (2, 400), (1, 800)):
            prob = make_problem(fam, C=C, k=k, p=2, m=5)
            marg = lp.Marginal(prob.model, jnp.asarray(prob.y), n=64)
            P = marg.qmc_uniforms(0)
            th = jnp.asarray(prob.theta_true)
            U = jax.random.uniform(jax.random.PRNGKey(1), (marg.base_dim,))
            key = jax.random.PRNGKey(2)
            inc = jax.jit(lambda k_, t, u: marg.rqmc_coordinate_sweep(k_, t, P, u, 0.1, True))
            nai = jax.jit(lambda k_, t, u: marg.rqmc_coordinate_sweep(k_, t, P, u, 0.1, False))
            r = dict(family=fam, C=C, k=k, D=prob.D, n=64)
            r["inc"] = timeit(inc, key, th, U, reps=3)[1]
            r["naive"] = timeit(nai, key, th, U, reps=3)[1]
            _, _, na = inc(key, th, U)
            r["accept"] = float(na) / marg.base_dim
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print(r, flush=True)
