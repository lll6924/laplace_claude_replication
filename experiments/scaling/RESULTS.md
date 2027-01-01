# Scalability of the laplace estimators

The package implements the corrected ILA of Lai, Margossian & Sheldon
(PM-, QMC- and RQMC-ADLA) with sparse linear algebra: the Laplace
approximation is written in precision form on z (H = Q + AᵀWA, sparse
Cholesky) instead of covariance form on Az (dense K). Defaults follow the
paper: the converged mode with the paper's hand-derived ADLA gradient
(Alg. 2–3, `gradient="adla"`), and the paper's coordinate-wise RQMC
update (Alg. 4, `update="coordinate"`). Every number below comes from
[results/tables.md](results/tables.md), built by `make_tables.py` from
`results/*.jsonl`.

## The paper's method on sparse algebra (update, 2026-12-31)

- **ADLA gradient, sparse.** Algorithms 2–3 carry over one to one: K →
  Q(θ), Σ̂ → H⁻¹ (only its entries on the pattern of H are needed: the
  selected inverse, obtained from the sparse factorization's backward
  pass), and VJP_K, VJP_W, VJP_c → one VJP of θ ↦ (H(θ, ẑ), ∇_z log p(ẑ, θ)).
  The paper's s term (third derivatives) enters as Aᵀ(diag(AH⁻¹Aᵀ) ⊙
  ∂W/∂η). Code: `proposal.mode_adla`.
- **Check.** Identical to JAX autodiff around an implicit-function VJP
  (`gradient="adjoint"`) to 1e-11 or better in every setting, and both
  match finite differences (table G).
- **Cost (table G).** With the same sparse algebra underneath, the
  hand-derived ADLA gradient and the autodiff adjoint cost the same, within
  timing noise, from D = 50 to 3200 and P = 3 to 258. The gradient adds
  about 1.3–1.6× the forward pass. Both avoid differentiating through the
  Newton iterations, which is where the gain over naive autodiff is:
  unrolling K = 12 steps is 2.5–6× slower (table D).
- **Earlier claim withdrawn.** A previous version compared a dense
  implementation of Algorithm 2 with the sparse package and attributed the
  difference to the gradient. That comparison changed the linear algebra
  as well; with the algebra held fixed there is no difference. The dense
  baseline was removed.
- **RQMC update (Alg. 4), made incremental.** Changing U[d] moves every
  draw along one direction H^{-1/2}e_d, so Az and zᵀQz update by rank 1 and
  only the likelihood is recomputed. The chains are identical to the
  as-written sweep (same ESS to every digit in all 8 pairs), and the sweep
  costs 2.6–5.6× less per U-update (table E2), 2.5–2.7× less end to end at
  D = 800 (table C8). This is now the default.
- **Alternative U-update, measured.** A whole-U independence step (shared
  proposal, one evaluation per sweep) reached higher θ ESS/s than the
  incremental Alg. 4 in these runs (ratio 0.23–0.8 in favour of the
  independence step, larger gap at larger D). Both target the same
  posterior and agree on it. It is kept as `update="independent"`.

## Summary

1. **PM and RQMC are correct everywhere they mixed; QMC is not.** PM and
   RQMC reproduce the full-NUTS posterior of θ to within 0.13 posterior sd,
   mostly within 0.08 (Monte Carlo noise), across 4 likelihoods, D up to
   800 crossed and P up to 34. QMC (fixed points, n = 64) matches too
   except for nested Poisson at large D, where it keeps a bias as large as
   or larger than Laplace's: 0.21 sd vs 0.22 at D = 800 and 0.79 sd vs 0.38
   at D = 3200 (PM: 0.01 at D = 800). This is the failure mode the paper
   reports for QMC. The Gaussian case is exact to 1e-13.
2. **The Laplace approximation is biased, and the bias grows with D.** It
   underestimates log p(y|θ) by about 0.004 per latent (nested) to 0.007
   (crossed), checked against quadrature. Posterior means move by up to
   0.63 sd (crossed, D = 200), 0.88 sd (nested, D = 800) and 1.8 sd
   (nested Bernoulli, D = 3200).
3. **The variance of the log weights is linear in D**, at a rate set by
   the likelihood and the design. At m = 5 observations per latent the
   rate is 0.039 for Poisson, 0.0045 for negative binomial and 0.00087 for
   Bernoulli. More crossed factors raise it at fixed D (0.13 → 3.9 from
   C = 1 to 16 at D = 400). The rate is the same at D = 50 and D = 3200, so
   a small pilot run predicts what PM needs at scale.
4. **Pseudo-marginal HMC has two separate limits:**
   - weight variance (crossed Poisson at D = 800 timed out);
   - the dimension of the auxiliary variable: n·D = 25 600 for nested
     Bernoulli at D = 3200 collapsed (R̂ 357, every draw divergent) even
     though its weight variance was small.

   QMC, with no auxiliary variable, ran fine on that same problem.
5. **On cost, full NUTS (non-centered) usually wins** when there are few
   observations per group, with either gradient. Each gradient is O(N), against a sparse
   Cholesky for the marginal methods. For a randomly crossed design L is
   20–52% dense, so marginal cost grows about D^2–2.7. At m = 5, full NUTS
   has 5–100× higher min-ESS/s with the unrolled gradient. With the adjoint
   gradient it is still 7–20× ahead on the crossed D = 200 problems.
6. **Marginalization wins when the data per group are strong** (m = 20–80).
   That is where non-centered NUTS develops bad geometry. Min-ESS/s from
   the clean rerun (nothing else running), adjoint gradient:

   | family | m | full | laplace | PM | QMC |
   |---|---|---|---|---|---|
   | Poisson | 20 | 334 | 886 | 352 | 456 |
   | Poisson | 80 | 54 | 253 | 120 | 111 |
   | negbin | 20 | 148 | 694 | 264 | 231 |
   | negbin | 80 | 9.6 | 170 | 67 | 57 |

   The exact methods (PM, QMC) beat full NUTS by 2–7× at m = 80, and
   Laplace by up to 18×. At m = 2 full NUTS wins. Bernoulli never flips:
   Bernoulli data stay weak even at m = 80 (full 425 against Laplace 324).
7. **Hyperparameters.** Fixed effects are free: the marginal's gradient
   costs the same 9 ms from p = 1 to 256 (reverse mode), and MCMC was fine
   to P = 34. At P = 66 (64 fixed effects) every marginal sampler failed
   to mix (R̂ 4–59), and full NUTS itself was marginal (R̂ 1.017,
   ESS 157). The cause has been found; it is not a sampler bug. With 64
   fixed effects the posterior puts the variance components at
   τ ≈ 2.7 (log τ ≈ 1, against 0.6 in the generating model). At that scale,
   5 binary observations per level leave each latent's posterior far from
   Gaussian: var(log w) = 24 and k̂ = 1.1 at the posterior τ, and 400 at
   log τ = 2. The Laplace-based proposal fails there, so PM and QMC can't
   work with n = 8 or 64, and the Laplace approximation is unreliable. Its
   chains drift to log τ ≈ 2.2 from any start. See
   [results/p66_diagnosis.txt](results/p66_diagnosis.txt). Variance components
   (crossed factors) are expensive: they add fill-in, cost and weight
   variance.
8. **Heavier-tailed proposals don't help in high D.** Neither the
   multivariate t (shared radius) nor independent-t coordinates
   (`tails="independent"`) beat the Gaussian proposal beyond D = 50. The
   mismatch that matters is skewness, not tails.
9. **RQMC U-step: building the proposal once per sweep is the right
   implementation but buys little.** The U | θ step is now 1.7–1.8×
   cheaper on crossed designs, and the chain is identical. End to end it
   saves at most 7% of wall time (4–7% at D ≥ 200, noise at D = 50), because one U-step is a small share of a
   sweep that also runs dozens of NUTS gradients. Four proposals per sweep
   cost almost nothing extra on crossed designs and raise U's acceptance
   (Poisson D = 200: 0.54 → 0.77). θ's ESS/s doesn't change (0.85–1.4×,
   median about 1.0), so θ's mixing was never limited by U here.
## Setup

Synthetic GLMMs (`common.py`):
- C grouping factors with k levels each, so D = C·k random intercepts.
- p fixed effects, and N = m·k observations, each assigned to a random
  level of every factor. For C ≥ 2 the factors are crossed.
- τ = 0.6; θ = (β, log τ_c[, log φ or log σ]).

Families: Gaussian (σ = 0.5), Poisson, Bernoulli-logit and negative
binomial (φ = 3). Defaults are C = 2, p = 2 and m = 5.

The proposal is K line-searched Newton steps from z = 0, with Gaussian
tails unless stated.

MCMC settings:
- NumPyro NUTS, 4 parallel chains, 500 warmup + 1000 draws, max tree
  depth 8, `init_to_uniform`.
- The marginalized methods on crossed D = 800 use 300 + 300.
- "full" is non-centered NUTS over θ and all latents. It is the reference
  for the Δmean/sd and log-sd-ratio columns, which take the maximum over
  the θ components, in units of the full posterior sd.
- PM uses n = 8 (NUTS samples E jointly). QMC uses n = 64 fixed scrambled
  Sobol points. RQMC uses n = 64 with the shift U updated by independence
  MH in `HMCGibbs`. Since the RQMC update, each Gibbs sweep builds the
  proposal once and evaluates the current shift and all proposals against
  it. Earlier RQMC rows, labelled `rqmc_old` in tables.md, used the
  scheme as written, with two full builds per step.

Machine: 10-core Apple laptop, CPU, float64. The processes ran at nice 5
(set by the harness). Two stretches ran two experiments at once, so their
wall times include contention:
- the m-sweep (C5) alongside the crossed D = 800 runs;
- the cost benchmark (B) alongside one MCMC run.

Relative comparisons within a table are fair; absolute times are pessimistic.

## A. Estimator quality vs D, family, m and K

For each setting, θ = θ_true and S = 2048 weights.

| family (m = 5) | var(log w)/D at K = 4 | sd log p̂, n = 64, D = 800 | k̂, D = 3200 |
|---|---|---|---|
| Poisson | 0.039 (0.038–0.040, D = 50…3200) | 3.4 | 4.4 |
| negbin | 0.0045 | 0.33 | 1.5 |
| Bernoulli | 0.00087 | 0.10 | 0.65 |

- **Why Poisson is the hard case.** With 5 counts per latent, each latent's
  posterior is a skewed log-gamma shape. Bernoulli data with m = 5 barely
  move each latent from its Gaussian prior. More observations per latent
  help Poisson: var(log w) at D = 200 falls from 7.7 at m = 5 to 1.1 at
  m = 80.
- **Newton steps.** One plain Newton step from z = 0 overshoots for count
  data. With line search, K = 2 is near-converged at θ_true for Bernoulli
  and negbin. Poisson needs K = 4, and more data needs more steps: at m = 80,
  var 531 at K = 2 and 1.07 at K = 4. Far from the mode, during warmup,
  K = 2 trapped PM chains. (The default is now the converged mode with the
  adjoint gradient; K applies only to `gradient="unroll"`.)
- **Reference values.** For the Gaussian case the reference is exact. For
  the others it is IS with K = 4 and S = 2048. That is trustworthy only where
  k̂ < 0.7: Bernoulli and negbin to D = 800, Poisson to D = 200. The Poisson
  "LA err" at D ≥ 800 is therefore not meaningful.
  [results/quadrature_check.txt](results/quadrature_check.txt) checks the
  method against Gauss–Hermite quadrature on nested designs. IS is within
  0.003 for Bernoulli and negbin but 0.14 short for Poisson. Laplace is
  −0.0038 per latent.
- **Cost of one value-and-gradient** (crossed, K = 4 Laplace): 0.4 ms at
  D = 50, 2.1 ms at 200, 30 ms at 800, and 0.7 s at 3200. That follows the
  fill-in: L is 52% → 20% dense, and predicted flops grow about D^2.7. A
  single factor leaves H diagonal.

## A2. Proposal tails

The table reports k̂ and sd(log p̂) at n = 16, with K = 4.
- **Shared-radius multivariate t (ν = 5):** worse than Gaussian at every
  D ≥ 200.
- **Independent t:** ν = 10 helps a little at D = 50 (Poisson k̂ 0.11 vs
  0.50). It is worse than Gaussian from D = 200, and ν = 3 is catastrophic
  (Poisson k̂ 29 at D = 800). The excess dispersion in every coordinate
  compounds over D.
- **What would help instead:** a proposal that models per-latent skewness,
  such as a skew-normal or a coordinatewise transform.

## B. Cost vs number of hyperparameters (Bernoulli, D = 400)

| varying | range | nnz(L) | ms PM v+g (n = 8) | ms LA v+g | ms full v+g | var log w |
|---|---|---|---|---|---|---|
| fixed effects p (C = 2) | 1 → 256 | 27 780 | 9.2 → 9.7 | 8.5 → 9.0 | 0.08 → 0.15 | 0.33 → 0.23 |
| crossed factors C (p = 2) | 1, 2, 4, 8, 16 | 400 → 75 408 | 1.1, 9.4, 18, 21, 23 | 1.0, 9.1, 17, 20, 22 | ~0.07 | 0.13, 0.32, 0.90, 2.1, 3.9 |

## C. MCMC vs full NUTS

The complete tables are C1–C5 in [results/tables.md](results/tables.md).

**C1, crossed, family × D.**
- **Accuracy.** PM, QMC and RQMC are accurate in every completed run,
  with Δmean/sd ≤ 0.14. Laplace is off by 0.63 sd (Bernoulli D = 200) and
  0.28 sd (negbin D = 800).
- **Cost.** At D = 200 full NUTS reaches 500–830 min-ESS/s against 15–170
  for the marginal methods.
- **D = 800.** Bernoulli and negbin finished, but slowly: PM needed 1190 s
  and 1430 s for ESS of 406 and 2260, with 31 leapfrog steps per iteration
  against 15 at D = 200. Poisson Laplace and PM, and Bernoulli Laplace,
  hit the 45-minute limit. Poisson QMC and RQMC were skipped for that
  reason.

**C2, fixed effects.** Every method is accurate to P = 34. At P = 66, all
marginal methods failed:

| method | K | R̂ | mean steps |
|---|---|---|---|
| Laplace | 4 | 3.9 | 222 |
| Laplace | 12 | 59 | 236 (501 divergences) |
| PM | 4 | 16.5 | 255 |
| QMC | 4 | 7.4 | 195 |

Ruled out as causes:
- **An unconverged Newton iteration:** K = 12 reaches gradient 1e-15 and
  fails too.
- **Line-search discontinuities:** along a θ-line the second differences
  stay at 4e-6, so the density is smooth.
- **Non-finite values:** none at 200 random inits.

**C3, variance components** (crossed, D = 200). Accuracy holds for C = 1,
4 and 8. Cost rises with C, and full NUTS stays 20–200× ahead in ESS/s.

**C4, one factor (H diagonal), large D.**
- **Laplace bias** grows: 0.88 sd at D = 800 and 1.8 sd at D = 3200
  (Bernoulli).
- **QMC** is accurate at D = 3200 (0.07 sd), at 21 ESS/s against 101 for
  full.
- **PM** works at D = 800 (Poisson ESS 8680; Bernoulli 5690). It collapses
  for Bernoulli at D = 3200, and Poisson at D = 3200 timed out.

**C5, observations per group** (nested, D = 100, K = 6). This is the
regime where marginalizing pays off; see summary item 6. Non-centered
full NUTS degrades as m grows: Poisson at m = 80 has R̂ 1.02 and ESS 155;
negbin at m = 80 has ESS 233 in 42 s.

## Adjoint gradient (update)

The overnight study differentiated the proposal location by unrolling K
Newton steps (`lax.scan`). It then moved to the converged mode with an
implicit-function gradient (`gradient="adjoint"`, `laplace.mode`); the
default is now the paper's hand-derived ADLA on the same mode
(`gradient="adla"`), which gives identical numbers:
- **Forward:** a `while_loop` runs Newton with line search until the step
  is below 1e-9 (at most 50 iterations). Nothing in the loop is stored or
  differentiated, and K no longer exists as a tuning knob.
- **Backward:** a `custom_vjp` uses ∇_z log p(z*, θ) = 0, so
  θ̄ = vjp_θ[∇_z log p(z*, ·)](H⁻¹ z̄). That costs one factorization, one
  solve and one VJP, whatever the iteration count. The log-determinant
  and W(z*) terms differentiate through `sparse_cholesky`'s own VJP rule.
- **Tests:** gradients match finite differences and the unrolled gradient
  at convergence (K = 30) to about 1e-8, for both the IS estimator and
  Laplace. Convergence from a far-off θ is also tested.

Results:
- **Per-gradient cost, same process** (table D): 1.3–2.4× faster than
  unrolled K = 4 near the mode, e.g. crossed Bernoulli at D = 3200 takes
  267 ms instead of 639 ms. It is about even far from the mode, where it
  needs 7–14 iterations instead of 4. It is 2.5–6× faster than K = 12. The
  backward pass costs 0.2–0.6× the forward pass, against 2–3× for unrolling.
- **MCMC** (table C6, same seeds and settings). The clean m-sweep
  comparison, where both sides ran alone, gives a median min-ESS/s gain of
  **1.4×** (range 0.93–2.2) over unrolled K = 6. The C1 and C4 ratios
  (median 1.9× and 1.55×) overstate the gain, because those unrolled runs
  shared the machine with another job.
- **Accuracy is unchanged.** Δmean/sd and the Laplace bias are the same,
  as expected: the unrolled K = 4–6 runs were already essentially at the
  mode near the posterior.
- **What it does not change:** full NUTS's 7–20× lead at m = 5 on crossed
  designs, which comes from the factorization itself; the m ≥ 20 crossover;
  and the P = 66 failure, which needs a better proposal, not a better
  gradient.

## RQMC U-step: reuse the proposal (update)

**What changed.** θ is fixed while U is updated, so the mode, the
factorization of H, L, log|H| and the prior log-determinant are identical
for the current shift U and any proposed U′. The scheme as written calls
the full estimator twice, once for U and once for U′, which means two mode
solves and two factorizations. Now:

- `Marginal.prepare(θ)` builds those pieces once, and
  `Marginal.rqmc_logml_shifts(θ, P, Us)` evaluates any number of shifts
  against them in one batch of r·n draws.
- `rqmc_u_step(key, logml_of_shifts, U, n_props)` runs n_props chained
  independence-MH proposals. Their proposals don't depend on the current
  state, so the current U and all n_props proposals are evaluated in one
  call, and the accept/reject chain is a scalar scan.
- `rqmc_gibbs_fn(..., n_props=1)` uses it. Tests check that it matches
  separate full calls to 1e-10 for Gaussian, mvt and independent-t, that
  the returned value is the estimate at the returned shift, and that the
  step leaves the U target invariant. That last test has power: an
  always-accept sampler would miss by 25 standard errors.

**Cost of one U-step** (table E, n = 64, ms):

| design | old (2 builds) | shared, 1 proposal | shared, 4 | one leapfrog |
|---|---|---|---|---|
| crossed D = 200 (Poisson) | 2.97 | 1.91 | 2.30 | 2.15 |
| crossed D = 800 (Poisson) | 32.7 | 17.9 | 20.5 | 23.2 |
| nested D = 800 (Poisson) | 2.86 | 2.39 | 4.60 | 2.13 |
| nested D = 3200 (Bernoulli) | 10.0 | 9.09 | 26.8 | 8.60 |

- **Crossed designs:** the build (mode plus factorization) dominates, so
  sharing it is 1.5–1.8× cheaper, and extra proposals are nearly free
  (+15–25% for four).
- **Nested designs:** H is diagonal and the build is cheap. The n = 64
  draws and likelihood terms dominate instead, so the saving is only
  1.1–1.2×, and extra proposals cost linearly.

**MCMC** (table C7: 10 crossed configurations, D = 50/200/800, old against
shared run back to back on an otherwise idle machine):

- **Same sampler.** Old and shared produce identical chains: the same
  keys, the same accept decisions and the same posterior summaries (θ means and ESS match exactly in all 10 pairs).
  Shared is 2–7% faster in wall time at D ≥ 200 (D = 800 negbin: 139 → 131 s); at D = 50 the difference is noise (−1.5% to +4%). That
  is the expected size. A sweep is one U-step plus a NUTS trajectory of
  roughly 10–30 gradients, so even a free U-step could save at most a few
  percent.
- **Several proposals per sweep.** With four, U's acceptance rises where
  it was low:

  | case | acceptance with 1 proposal | with 4 proposals |
  |---|---|---|
  | Poisson D = 200 | 0.54 | 0.77 |
  | negbin D = 200 | 0.86 | 0.99 |
  | negbin D = 800 | 0.58 | 0.85 |

  θ's min ESS/s moved 0.85–1.4× against old (median about 1.0). The one
  clear gain is negbin D = 800 (1.4×), the case where U was stickiest.
  Elsewhere U already moved on 86–100% of sweeps, so better U mixing
  can't show up in θ.
- **Accuracy:** unchanged; max |Δmean|/sd stays within 0.02–0.13 of full
  NUTS.

**Takeaway.** Keep the shared build; it is strictly better. Use more
proposals per sweep on crossed designs when U's acceptance falls below
about 0.6, because they are cheap there. Neither change alters the
comparison with full NUTS: RQMC's cost is the NUTS gradients, not the
U-step. U would only become the bottleneck where var(log p̂) is large,
and those are the regimes where the proposal itself is failing (as at
P = 66).

## Caveats

- One seed per setting, θ fixed at θ_true for A and B, and synthetic data
  only.
- **Full NUTS is the reference, not the truth.** Where its ESS is low
  (P = 66; Poisson m = 80), the Δmean columns contain its own noise.
- **Wall-time bug, fixed.** At first, NumPyro's asynchronous dispatch
  made `mcmc.run` return before the chains finished, so wall times
  measured only compile and dispatch. Every affected run was rerun with
  blocking. ESS and accuracy were reproduced exactly (same seeds), and all
  reported times are the blocked ones.
- **Shortened runs.** Crossed D = 800 marginal runs used 300 + 300
  iterations. Two queued K = 12 runs (PM and QMC at P = 66) were skipped
  after Laplace K = 12 failed.
- **Unfavourable design for the marginal methods.** The crossed design is
  close to the worst case for sparse Cholesky. Nested, spatial and GMRF
  structures (banded or planar) would fill in far less.

## Open questions

1. **Large variance components with weak data** (the P = 66 case). The
   Laplace proposal breaks down when τ is large and the per-level data are
   binary and few. Candidate fixes: a skew-aware proposal, more draws with
   adaptive n, or not marginalizing the affected levels.
2. **Skew-aware proposals.** The per-latent weight variance (0.039 for
   Poisson at m = 5) comes from skewness. A cheap per-coordinate skew
   correction in whitened space would attack the dominant term.
3. **PM's auxiliary dimension.** Correlated or blocked updates of E,
   instead of NUTS over all n·D of them, or RQMC/QMC, which carry no such
   variable.
4. *(Done: the adjoint gradient iterates to convergence.)* The remaining
   cost lever is the factorization itself: the backward pass now adds only
   about 0.2–0.6× the forward pass.
5. **Linear algebra for crossed designs.** A selected inverse, or CG with
   stochastic log-determinants, before marginalizing can compete with
   full NUTS there.
