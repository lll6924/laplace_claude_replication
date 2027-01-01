"""Thin NumPyro integration.

Inside a NumPyro model, after sampling theta:

    lp.numpyro.marginal_factor("y", marg, theta, method="pm")

adds log p_hat(y | theta, .) as a factor and, for pm / rqmc, the auxiliary
site it needs (``<name>_eps`` ~ N(0, I) or ``<name>_U`` ~ U(0, 1)). With plain
NUTS, pm samples E jointly with theta. For rqmc, U should be updated by
`rqmc_gibbs_fn` inside `numpyro.infer.HMCGibbs`, as in the RQMC scheme.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist

from .estimators import rqmc_u_step

METHODS = ("laplace", "pm", "qmc", "rqmc")


def marginal_factor(name, marg, theta, method="pm", points=None):
    """Add the (estimated) marginal likelihood of marg.y as a factor.

    points : fixed (n, base_dim) uniforms for qmc / rqmc; default
             marg.qmc_uniforms(seed=0). Pass the same array on every call.
    Returns the auxiliary value (E or U) or None.
    """
    if method == "laplace":
        numpyro.factor(name, marg.laplace(theta))
        return None
    if method == "pm":
        E = numpyro.sample(f"{name}_eps",
                           dist.Normal().expand([marg.n, marg.base_dim]).to_event(2))
        numpyro.factor(name, marg.logml(theta, E))
        return E
    P = marg.qmc_uniforms(0) if points is None else points
    if method == "qmc":
        from .estimators import uniforms_to_normals
        numpyro.factor(name, marg.logml(theta, uniforms_to_normals(P)))
        return None
    if method == "rqmc":
        U = numpyro.sample(f"{name}_U",
                           dist.Uniform(0.0, 1.0).expand([marg.base_dim]).to_event(1))
        numpyro.factor(name, marg.logml(theta, marg.rqmc_normals(P, U)))
        return U
    raise ValueError(f"method must be one of {METHODS}, not {method!r}")


def rqmc_gibbs_fn(name, marg, theta_fn, points=None, n_props=1, update="coordinate",
                  step=0.1, incremental=True):
    """gibbs_fn for numpyro.infer.HMCGibbs updating the shift ``<name>_U``.

    theta_fn : dict of HMC sites (constrained values) -> theta as passed to
               marginal_factor.
    update   : "coordinate" (default) -- the paper's Algorithm 4: one
               random-walk MH step (Uniform(-step, step), mod 1) per
               coordinate of U, with incremental (rank-1) updates of the draws;
               "independent" -- n_props whole-U independence proposals.
    n_props  : independence-MH proposals per Gibbs sweep. The proposal is
               built once per sweep and shared by all of them, so extra
               proposals cost only n draws + likelihood evaluations each.
    incremental : for update="coordinate", rank-1 updates of the n draws
               instead of recomputing them for every coordinate.
    """
    P = marg.qmc_uniforms(0) if points is None else points
    site = f"{name}_U"

    def gibbs_fn(rng_key, gibbs_sites, hmc_sites):
        theta = theta_fn(hmc_sites)
        if update == "coordinate":
            U, _, _ = marg.rqmc_coordinate_sweep(rng_key, theta, P, gibbs_sites[site],
                                                 step, incremental)
            return {site: U}
        f = lambda Us: marg.rqmc_logml_shifts(theta, P, Us)
        U, _, _ = rqmc_u_step(rng_key, f, gibbs_sites[site], n_props)
        return {site: U}

    return gibbs_fn
