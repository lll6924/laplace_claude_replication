"""Experiment A2: proposal tails vs D and family (K = 4, theta = theta_true).
gauss | mvt nu=5 | independent t nu in (3, 5, 10). S = 2048 weights each:
var(log w), k-hat, and sd / bias of log p_hat at n = 16 vs the best estimate.
"""
import json, warnings
warnings.filterwarnings("ignore")
import jax, numpy as np
from jax.scipy.special import logsumexp
from common import FAMILIES, exact_gaussian_logml, khat, lp, make_problem

S, B = 2048, 256
PROPS = [("gauss", None, "mvt"), ("mvt5", 5.0, "mvt"), ("ind3", 3.0, "independent"),
         ("ind5", 5.0, "independent"), ("ind10", 10.0, "independent")]
with open("results/exp_a2_tails.jsonl", "w") as fh:
    for fam in FAMILIES[1:]:
        for k in (25, 100, 400, 1600):
            prob = make_problem(fam, C=2, k=k, p=2, m=5)
            th, y = jax.numpy.asarray(prob.theta_true), jax.numpy.asarray(prob.y)
            res, est = {}, {}
            for name, nu, tails in PROPS:
                mg = lp.Marginal(prob.model, y, n=B, K=4, nu=nu, tails=tails)
                f = jax.jit(lambda E: mg.log_weights(th, E)[0])
                lw = np.concatenate([np.asarray(f(jax.random.normal(kk, (B, mg.base_dim))))
                                     for kk in jax.random.split(jax.random.PRNGKey(7), S // B)])
                g16 = logsumexp(lw.reshape(-1, 16), axis=1) - np.log(16)
                res[name] = dict(logw_var=float(lw.var()), khat=khat(lw),
                                 sd16=float(g16.std()), mean16=float(g16.mean()),
                                 logml=float(logsumexp(lw) - np.log(S)))
            best = max(r["logml"] for r in res.values())  # IS underestimates: take the largest
            for r in res.values():
                r["bias16"] = r["mean16"] - best
            out = dict(family=fam, D=prob.D, props=res)
            fh.write(json.dumps(out) + "\n"); fh.flush()
            print(fam, prob.D, {n: (round(r["khat"], 2), round(r["sd16"], 2), round(r["bias16"], 2))
                                for n, r in res.items()}, flush=True)
