"""Experiment D: per-evaluation cost, adjoint vs unrolled gradients.
value_and_grad of Laplace and of PM (n = 8) at theta_true and at a far point
(theta_true + 1.5, as in warmup), crossed (C = 2) and nested (C = 1)."""
import json, warnings
warnings.filterwarnings("ignore")
import jax, jax.numpy as jnp, numpy as np
from common import lp, make_problem, timeit

rows = []
with open("results/exp_d_adjoint.jsonl", "w") as fh:
    for fam in ("poisson", "bernoulli"):
        for C, k in ((2, 25), (2, 100), (2, 400), (2, 1600), (1, 800), (1, 3200)):
            prob = make_problem(fam, C=C, k=k, p=2, m=5)
            y = jnp.asarray(prob.y)
            for where, th in (("true", prob.theta_true), ("far", prob.theta_true + 1.5)):
                th = jnp.asarray(th)
                r = dict(family=fam, C=C, k=k, D=prob.D, at=where)
                # iterations the adjoint forward pass needs
                q = prob.model.prior_precision(th)
                z, it = jnp.zeros(prob.D), 0
                for it in range(1, 51):
                    z, dlt = lp.proposal._step(prob.model, th, y, q, z, 1.0, True)
                    if dlt < 1e-9:
                        break
                r["iters"] = it
                for name, kw in (("adj", dict(gradient="adjoint")),
                                 ("unr4", dict(gradient="unroll", K=4)),
                                 ("unr12", dict(gradient="unroll", K=12))):
                    mg = lp.Marginal(prob.model, y, n=8, **kw)
                    E = mg.pm_normals(jax.random.PRNGKey(0))
                    la = jax.jit(jax.value_and_grad(mg.laplace))
                    pm = jax.jit(jax.value_and_grad(lambda t, E: mg.logml(t, E), argnums=(0, 1)))
                    r[f"la_{name}"] = timeit(la, th)[1]
                    r[f"pm_{name}"] = timeit(pm, th, E)[1]
                    r[f"la_fwd_{name}"] = timeit(jax.jit(mg.laplace), th)[1]
                fh.write(json.dumps(r) + "\n"); fh.flush()
                print({x: (round(v * 1e3, 2) if isinstance(v, float) else v) for x, v in r.items()}, flush=True)
