"""Experiment G: the paper's hand-derived ADLA gradient (Alg. 2-3) vs our
autodiff adjoint, BOTH on the same sparse precision-form linear algebra.
The only difference is how the gradient is assembled. Times value_and_grad
of Laplace and PM (n = 8) at theta_true; D sweep (crossed and nested) and
P sweep (fixed effects and variance components) at D = 400."""
import json, warnings
warnings.filterwarnings("ignore")
import jax, jax.numpy as jnp, numpy as np
from common import lp, make_problem, timeit

settings = [("D", f, 2, k, 2) for f in ("poisson", "bernoulli") for k in (25, 100, 400, 1600)]
settings += [("D", f, 1, k, 2) for f in ("poisson", "bernoulli") for k in (800, 3200)]
settings += [("P", "bernoulli", 2, 200, p) for p in (1, 16, 64, 256)]
settings += [("P", "bernoulli", C, 400 // C, 2) for C in (1, 4, 16)]
with open("results/exp_g_sparse_adla.jsonl", "w") as fh:
    for sweep, fam, C, k, p in settings:
        prob = make_problem(fam, C=C, k=k, p=p, m=5)
        th, y = jnp.asarray(prob.theta_true), jnp.asarray(prob.y)
        r = dict(sweep=sweep, family=fam, C=C, k=k, p=p, D=prob.D, P=prob.P)
        g = {}
        for name in ("adjoint", "adla"):
            mg = lp.Marginal(prob.model, y, n=8, gradient=name)
            E = mg.pm_normals(jax.random.PRNGKey(0))
            la = jax.jit(jax.value_and_grad(mg.laplace))
            pm = jax.jit(jax.value_and_grad(lambda t, E: mg.logml(t, E)))
            r[f"la_{name}"] = timeit(la, th)[1]
            r[f"pm_{name}"] = timeit(pm, th, E)[1]
            r[f"la_fwd_{name}"] = timeit(jax.jit(mg.laplace), th)[1]
            g[name] = (np.asarray(la(th)[1]), np.asarray(pm(th, E)[1]))
        r["la_grad_diff"] = float(np.max(np.abs(g["adjoint"][0] - g["adla"][0])))
        r["pm_grad_diff"] = float(np.max(np.abs(g["adjoint"][1] - g["adla"][1])))
        fh.write(json.dumps(r) + "\n"); fh.flush()
        print({x: (round(v * 1e3, 3) if isinstance(v, float) and v < 100 else v) for x, v in r.items()}, flush=True)
