# laplace

The corrected integrated Laplace approximation of Lai, Margossian &
Sheldon (NeurIPS 2026) for latent Gaussian models in JAX, on sparse linear
algebra. The latent field is integrated out by importance sampling from
the Laplace proposal: plain ADLA, pseudo-marginal (PM), QMC or randomized
QMC (RQMC). The paper's method is written in precision form so that every
factorization, solve and selected inverse uses the differentiable
supernodal sparse Cholesky in `sparse_cholesky`. Defaults follow the
paper: the hand-derived ADLA gradient (Alg. 2-3) and the coordinate-wise
RQMC update (Alg. 4), the latter made incremental.

```
sparse_cholesky   linear algebra (lives in ../mixedjax for now)
laplace           proposals q(z | theta, y) + estimators of p(y | theta)   <- this package
frontends         mixedjax (GLMMs), later GMRF / spatial models
```

The package knows nothing about formulas. A frontend supplies a sparse
prior-precision pattern, a sparse design `A` and an elementwise
log-likelihood.

## Install

```bash
pip install -e ../mixedjax      # provides sparse_cholesky
pip install -e ".[numpyro,dev]"
```

## Model

```
z | theta    ~ N(0, Q(theta)^{-1})         D latents, Q sparse with a fixed pattern
eta          = A z + offset(theta)
y_i | eta_i  ~ exp(loglik(y_i, eta_i, theta))
```

The Hessian H = Q + AᵀWA has a fixed pattern too, so `sparse_cholesky.analyze`
runs once, and every Newton step, log-determinant and draw reuses it.

```python
import laplace as lp

model = lp.LatentGaussianModel(
    A=A,                                   # scipy.sparse (N, D)
    prior_pattern=sp.eye(D),               # pattern of Q (must include the diagonal)
    prior_precision=lambda th: ...,        # lower-triangle values of Q(theta)
    prior_logdet=lambda th: ...,           # optional; else from a Cholesky of Q
    loglik=lambda y, eta, th: ...,         # elementwise, (N,)
    offset=lambda th: X @ th[:p])          # optional

marg = lp.Marginal(model, y, n=8)          # n draws; proposal at the mode, adjoint gradient
marg.laplace(theta)                        # Laplace approximation (biased)
marg.logml(theta, E)                       # log p_hat(y | theta, E); E (n, base_dim) normals
marg.sample_latent(key, theta, E)          # exact draw of z | theta, y on the extended target
marg.diagnostics(theta, E)                 # var(log w), ESS
```

Inside NumPyro:

```python
from laplace import numpyro as lpn

def model():
    theta = ...                                         # sample hyperparameters
    lpn.marginal_factor("y", marg, theta, method="pm")  # or laplace / qmc / rqmc

# RQMC: update the shift U between NUTS steps with the paper's coordinate-wise
# random-walk MH (Alg. 4). Draws are updated by rank 1 per coordinate, so no
# Newton solve or factorization is repeated inside the sweep.
kernel = HMCGibbs(NUTS(model), gibbs_fn=lpn.rqmc_gibbs_fn("y", marg, theta_fn),
                  gibbs_sites=["y_U"])
# update="independent", n_props=4: whole-U independence MH instead.
```

## Design

- **The proposal is the abstraction, not "the Laplace approximation".**
  p̂ = (1/n) Σ p(zᵢ|θ) p(y|zᵢ,θ) / q(zᵢ) is unbiased for any proper q
  whose support covers the posterior. The precision is H at the location.
- **ADLA gradient (default, `gradient="adla"`).** The location is the
  mode, found by Newton iterated to tolerance in a `while_loop`. The
  gradient is the hand-derived ADLA of Lai, Margossian & Sheldon
  (Algorithms 2-3), rewritten in precision form so every factorization,
  solve and selected inverse is sparse (`proposal.mode_adla`). Nothing in
  the Newton loop is differentiated. `gradient="adjoint"` lets JAX assemble
  the same gradient around an implicit-function VJP of the mode; values and
  cost are identical.
  `gradient="unroll"` instead takes K Newton steps and differentiates
  through all of them. That variant is unbiased without convergence, but
  it is slower (see the study) and fragile when K is too small far from
  the mode.
- **Line search.** Plain Newton from z = 0 overshoots badly for count data
  (Poisson, K = 1: var(log w) = 61 against 4.0 with line search). Each step
  takes the best of {1, ½, ¼, ⅛} × the Newton step by log joint. That costs
  a few likelihood evaluations and no extra factorization. It remains a
  deterministic function of θ, so unbiasedness is unaffected.
- **z₀ must not depend on the chain's history**, such as the previous
  mode, or the extended target changes.
- **One representation for all estimators.** Draws are deterministic
  maps of standard-normal base variates E. PM samples E with a N(0, I)
  prior. QMC uses Φ⁻¹(scrambled Sobol). RQMC uses Φ⁻¹((P + U) mod 1) with
  the shift U as an auxiliary variable.
- **Tails.** `nu=None` gives a Gaussian. `nu, tails="mvt"` gives a
  multivariate t with one shared χ² radius, which is a bad idea in high D
  (see the study). `nu, tails="independent"` gives z = m + L⁻ᵀt with
  independent tν coordinates: an exact density, and the same cost.
- **With `gradient="unroll"`, use K ≥ 4.** K = 2 is enough at the
  posterior mode. Far from it, during warmup from random inits, it trapped
  2 of 4 pseudo-marginal chains.

## Tests

```bash
PYTHONPATH=src python -m pytest -q
```

The suite covers:
- With a Gaussian likelihood the proposal is exact: the weights are
  constant and equal the closed-form marginal.
- Poisson random intercepts against 1-D Gauss–Hermite quadrature: the
  IS estimate, the Laplace error, and E[p̂] = p (40 000 replicates).
- Proposal log-densities against `scipy.stats` (Gaussian, multivariate t,
  independent t).
- Gradients of the PM estimator against finite differences.
- The paper's ADLA gradient against the autodiff adjoint; the adjoint
  against finite differences and the converged
  unrolled gradient, and convergence of the mode from far away.
- QMC/RQMC accuracy and the RQMC U-step.

## Results

Simulated GLMMs (random intercepts, nested C = 1 or crossed C = 2 factors),
Gaussian, Poisson, negative binomial and Bernoulli likelihoods, D = 50 to
3200 latents, P = 3 to 258 hyperparameters, compared with full NUTS
(non-centered). Details and all tables:
[experiments/scaling/RESULTS.md](experiments/scaling/RESULTS.md).

**Where the paper's conclusions hold.**

| Paper's conclusion | Holds when | Evidence |
|---|---|---|
| ADLA alone has a non-vanishing error; importance sampling removes it | large D, weak data per latent (negligible for Gaussian data or m = 80 obs./group: ≤ 0.06 sd) | ADLA's posterior means off by 0.65 sd (Bernoulli crossed, D = 200), 0.85 sd (nested, D = 800), 1.8 sd (D = 3200); PM and RQMC bring this to ≤ 0.13 sd (Monte Carlo noise) |
| RQMC is correct with modest n | everywhere it ran (n = 64, D ≤ 800) | error ≤ 0.13 sd in every run |
| QMC can keep an error at large n and do worse than ADLA | nested Poisson at large D; fine elsewhere | D = 800: QMC 0.21 sd vs ADLA 0.22 (PM 0.01); D = 3200: 0.79 vs 0.38 |
| PM is correct but can be too slow | large D: high weight variance or large auxiliary dimension n·D | crossed Poisson D = 800 timed out; nested Bernoulli D = 3200 collapsed (R̂ 357) |
| Marginalization is computationally worthwhile vs full HMC | strong data per group (count data, m ≥ 20), where non-centered NUTS has bad geometry | m = 80: PM/QMC 2–7× and ADLA up to 18× the ESS/s of full NUTS; at m ≤ 5 full NUTS is 2–100× faster; Bernoulli never switches |
| Importance weights are usable (k̂ ≈ 0.5) | small D | var(log w) grows linearly in D; at P = 66, k̂ = 1.1 and every marginal method failed |

The correction matters most with weak data and large D; marginalization
pays most with strong data per group. The paper's SKIM example sits where
both apply.

**Implementation.**

- The paper's hand-derived ADLA gradient in sparse precision form equals
  JAX autodiff around an implicit-function VJP of the mode (to 1e-11) and
  costs the same, D = 50 to 3200, P = 3 to 258. Both avoid differentiating
  the Newton iterations; unrolling 12 steps is 2.5–6× slower.
- Cost per value+gradient with sparse algebra: crossed designs
  (randomly crossed, L 20–52% dense) grow about D^2–2.7 (0.3 ms at
  D = 50, 21 ms at 800, 435 ms at 3200, Poisson); nested designs are
  near-linear (1.1 ms at D = 800, 3.7 ms at 3200). Extra fixed effects
  are free (same cost from p = 1 to 256); extra crossed factors add
  fill-in, cost and weight variance.
- The incremental Alg. 4 sweep gives the same chain as the sweep as
  written at 2.6–5.6× less cost per U-update.
