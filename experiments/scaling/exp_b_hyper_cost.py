"""Experiment B: cost of one value_and_grad vs number of hyperparameters P,
at D = 400 (bernoulli), K = 4. Sweeps p (fixed effects) at C = 2, and C
(variance components, D = C * k fixed) at p = 2. Also nnz(L) and var(log w)."""
import json, os, time, warnings
warnings.filterwarnings("ignore")
WAIT_PID = int(os.environ.get("WAIT_PID", "0"))
while WAIT_PID:
    try:
        os.kill(WAIT_PID, 0); time.sleep(20)
    except ProcessLookupError:
        break
import jax, jax.numpy as jnp, numpy as np
from common import lp, make_problem, timeit

rows = []
settings = [(2, 200, p) for p in (1, 4, 16, 64, 256)] + \
           [(C, 400 // C, 2) for C in (1, 2, 4, 8, 16)]
with open("results/exp_b.jsonl", "w") as fh:
    for C, k, p in settings:
        prob = make_problem("bernoulli", C=C, k=k, p=p, m=5)
        th, y = jnp.asarray(prob.theta_true), jnp.asarray(prob.y)
        mg = lp.Marginal(prob.model, y, n=8, K=4)
        E = mg.pm_normals(jax.random.PRNGKey(0))
        pm = jax.jit(jax.value_and_grad(lambda t, E: mg.logml(t, E), argnums=(0, 1)))
        la = jax.jit(jax.value_and_grad(lambda t: mg.laplace(t)))
        full = jax.jit(jax.value_and_grad(lambda t, z: jnp.sum(prob.model.loglik(
            y, prob.model.eta(z, t), t)) - 0.5 * z @ z, argnums=(0, 1)))
        r = dict(C=C, k=k, p=p, D=prob.D, P=prob.P, nnz_L=int(prob.model.sym.nnz_L))
        r["compile_pm"], r["t_pm"] = timeit(pm, th, E)
        r["compile_la"], r["t_la"] = timeit(la, th)
        r["compile_full"], r["t_full"] = timeit(full, th, jnp.zeros(prob.D))
        lw, _ = lp.Marginal(prob.model, y, n=2048, K=4).log_weights(
            th, jax.random.normal(jax.random.PRNGKey(1), (2048, prob.D)))
        r["logw_var"] = float(lw.var())
        fh.write(json.dumps(r) + "\n"); fh.flush()
        print(r, flush=True)
