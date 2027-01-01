"""Build markdown tables from results/*.jsonl -> results/tables.md"""
import json
import numpy as np


def load(p):
    try:
        return [json.loads(l) for l in open(p)]
    except FileNotFoundError:
        return []


def g(x, d=3):
    if x is None:
        return "–"
    if isinstance(x, str):
        return x
    if not np.isfinite(x):
        return "inf"
    return f"{x:.{d}g}"


out = []
A = [r for r in load("results/exp_a_all.jsonl") if "error" not in r]

out.append("### A1. log-weight variance, k̂ and cost vs D (m = 5 obs per latent, θ = θ_true)\n")
out.append("| family | D | N | var log w K=1 | K=2 | K=4 | k̂ K=4 | var/D K=4 | sd log p̂ (K=2) n=4 | n=16 | n=64 | LA err (K=4) | ms PM v+g (n=4, K=2) | ms LA v+g (K=4) |")
out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in A:
    if r["m"] != 5:
        continue
    gauss = r["family"] == "gaussian"
    out.append("| " + " | ".join([
        r["family"], str(r["D"]), str(r["N"]),
        *(("0",) * 3 if gauss else [g(r[f"K{k}"]["logw_var"]) for k in (1, 2, 4)]),
        "–" if gauss else g(r["K4"]["khat"], 2),
        "0" if gauss else g(r["K4"]["logw_var"] / r["D"], 2),
        *(("0",) * 3 if gauss else [g(r["sd_logphat_K2"][str(n)], 2) for n in (4, 16, 64)]),
        g(r["laplace_err"], 2) if not gauss else f"{abs(r['laplace_err']):.0e}",
        g(r["t_pm_vg"] * 1e3), g(r["t_la_vg"] * 1e3)]) + " |")

out.append("\n### A1b. Observations per latent m (D = 200)\n")
out.append("| family | m | var log w K=2 | K=4 | k̂ K=4 | sd log p̂ (K=2) n=16 | LA err (K=4) |")
out.append("|---|---|---|---|---|---|---|")
for r in sorted([r for r in A if r["D"] == 200 and r["family"] != "gaussian"],
                key=lambda r: (r["family"], r["m"])):
    out.append("| " + " | ".join([r["family"], str(r["m"]), g(r["K2"]["logw_var"]),
                                   g(r["K4"]["logw_var"]), g(r["K4"]["khat"], 2),
                                   g(r["sd_logphat_K2"]["16"], 2), g(r["laplace_err"], 2)]) + " |")

A2 = load("results/exp_a2_tails.jsonl")
if A2:
    names = list(A2[0]["props"])
    out.append("\n### A2. Proposal tails (K = 4): k̂ / sd of log p̂ at n = 16\n")
    out.append("| family | D | " + " | ".join(names) + " |")
    out.append("|---|---|" + "---|" * len(names))
    for r in A2:
        out.append(f"| {r['family']} | {r['D']} | " + " | ".join(
            f"{g(r['props'][n]['khat'], 2)} / {g(r['props'][n]['sd16'], 2)}" for n in names) + " |")

_latest = {}
for r in load("results/exp_c.jsonl"):
    r.setdefault("gradient", "unroll")
    if r.get("method") == "rqmc":
        # rows written before the shared-proposal U-step have no n_props: they
        # used the scheme as written, i.e. what is now method "rqmc_old"
        if "n_props" not in r:
            r["method"] = "rqmc_old"
        elif r["n_props"] > 1:
            r["method"] = f"rqmc×{r['n_props']}"
    _latest[(r["family"], r["k"], r["C"], r["p"], r.get("m", 5), r["method"],
             r.get("K", 4), r["gradient"])] = r
C = list(_latest.values())
full = {(r["family"], r["k"], r["C"], r["p"], r.get("m", 5)): r for r in C
        if r.get("method") == "full" and "error" not in r}


def cmp(r):
    f = full.get((r["family"], r["k"], r["C"], r["p"], r.get("m", 5)))
    if f is None or "error" in r:
        return None, None
    m, s, fm, fs = map(np.asarray, (r["mean"], r["sd"], f["mean"], f["sd"]))
    return float(np.max(np.abs(m - fm) / fs)), float(np.max(np.abs(np.log(s / fs))))


def glabel(r):
    if r["method"] == "full":
        return "–"
    return "adjoint" if r.get("gradient") == "adjoint" else f"unroll K={r.get('K', 4)}"


def ctable(rows, title):
    out.append(f"\n### {title}\n")
    out.append("| family | D | C | p | P | method | gradient | wall s | min ESS | min ESS/s | max R̂ | div | mean steps | max \\|Δmean\\|/sd | max \\|log sd ratio\\| |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if "error" in r:
            out.append(f"| {r['family']} | {r['C'] * r['k']} | {r['C']} | {r['p']} | – | {r['method']} | {glabel(r)} | {r['error']} |||||||| ")
            continue
        dm, ds = cmp(r)
        fam = r["family"] + (f" (m={r['m']})" if r.get("m", 5) != 5 else "")
        wall = g(r["wall"]) + ("" if r.get("wall_blocked") else " †")
        out.append("| " + " | ".join([fam, str(r["D"]), str(r["C"]), str(r["p"]), str(r["P"]), r["method"],
                                       glabel(r), wall, g(r["min_ess"]), g(r["min_ess_per_s"]),
                                       g(r["max_rhat"], 4), g(r.get("divergences")),
                                       g(r.get("mean_steps")), g(dm, 2), g(ds, 2)]) + " |")


C5 = [r for r in C if r.get("m", 5) != 5 or (r["C"] == 1 and r["k"] == 100)]
C = [r for r in C if r.get("m", 5) == 5 and not (r["C"] == 1 and r["k"] == 100)]
out.append("\n† wall time from before the async-dispatch fix (compile + dispatch only; ESS/s overstated). Rerun pending.")
ctable([r for r in C if r["C"] == 2 and r["p"] == 2], "C1. MCMC vs full NUTS: family × D (C = 2, p = 2)")
ctable([r for r in C if r["family"] == "bernoulli" and r["C"] == 2 and r["k"] == 100],
       "C2. Number of fixed effects p (bernoulli, D = 200)")
ctable([r for r in C if r["family"] == "bernoulli" and r["p"] == 2 and r["C"] * r["k"] == 200],
       "C3. Number of variance components C (bernoulli, D = 200)")
ctable([r for r in C if r["C"] == 1 and r["k"] >= 800],
       "C4. One grouping factor (C = 1, H diagonal), large D")
out.append("\n(C5 rows: nested, k = 100; m = observations per group)")
ctable(sorted(C5, key=lambda r: (r["family"], r.get("m", 5))),
       "C5. Observations per group m (C = 1, D = 100, K = 6)")

pairs = {}
for r in list(_latest.values()):
    if r["method"] == "full" or "error" in r:
        continue
    key = (r["family"], r["k"], r["C"], r["p"], r.get("m", 5), r["method"])
    pairs.setdefault(key, {})[r["gradient"]] = r
out.append("\n### C6. Adjoint vs unrolled gradient, same runs otherwise (min ESS/s; Δmean/sd vs full)\n")
out.append("| family | D | C | p | m | method | unroll K | ESS/s unroll | ESS/s adjoint | ratio | R̂ unroll | R̂ adjoint | Δmean unroll | Δmean adjoint | steps unroll | steps adjoint |")
out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for key, d in sorted(pairs.items()):
    if "adjoint" not in d or "unroll" not in d:
        continue
    u, a = d["unroll"], d["adjoint"]
    out.append("| " + " | ".join([key[0], str(u["D"]), str(key[2]), str(key[3]), str(key[4]), key[5],
               str(u.get("K", 4)), g(u["min_ess_per_s"]), g(a["min_ess_per_s"]),
               g(a["min_ess_per_s"] / u["min_ess_per_s"], 2), g(u["max_rhat"], 4), g(a["max_rhat"], 4),
               g(cmp(u)[0], 2), g(cmp(a)[0], 2), g(u.get("mean_steps")), g(a.get("mean_steps"))]) + " |")
unpaired = [(k, list(d)) for k, d in pairs.items() if len(d) == 1 and "adjoint" in d]
for key, _ in sorted(unpaired):
    a = pairs[key]["adjoint"]
    out.append(f"| {key[0]} | {a['D']} | {key[2]} | {key[3]} | {key[4]} | {key[5]} | (unroll failed / timed out) | – | "
               f"{g(a['min_ess_per_s'])} | – | – | {g(a['max_rhat'], 4)} | – | {g(cmp(a)[0], 2)} | – | {g(a.get('mean_steps'))} |")
errs = [r for r in _latest.values() if r.get("gradient") == "adjoint" and "error" in r]
for r in errs:
    out.append(f"| {r['family']} | {r['C'] * r['k']} | {r['C']} | {r['p']} | {r.get('m', 5)} | {r['method']} | – | – | {r['error']} ||||||||")

RQ = {}
for r in _latest.values():
    if r["method"].startswith("rqmc") and r["gradient"] == "adjoint" and "error" not in r \
            and "u_accept" in r:
        RQ.setdefault((r["family"], r["k"], r["C"], r["p"], r.get("m", 5)), {})[r["method"]] = r
if RQ:
    out.append("\n### C7. RQMC U-step: scheme as written (old) vs proposal built once per sweep "
               "(shared; ×4 = 4 MH proposals per sweep). Adjoint, n = 64, C = 2, m = 5\n")
    out.append("| family | D | variant | wall s | min ESS/s | ESS/s vs old | U accept | max R̂ | max \\|Δmean\\|/sd |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for key in sorted(RQ, key=lambda k: (k[1], k[0])):
        d = RQ[key]
        old = d.get("rqmc_old")
        for meth, lab in (("rqmc_old", "old"), ("rqmc", "shared"), ("rqmc×4", "shared ×4")):
            r = d.get(meth)
            if r is None:
                continue
            rel = g(r["min_ess_per_s"] / old["min_ess_per_s"], 2) if old else "–"
            out.append(f"| {key[0]} | {r['D']} | {lab} | {g(r['wall'])} | {g(r['min_ess_per_s'])} | {rel} | "
                       f"{g(r['u_accept'], 2)} | {g(r['max_rhat'], 4)} | {g(cmp(r)[0], 2)} |")

RC = {}
for r in _latest.values():
    if r["method"] in ("rqmc", "rqmc_coord", "rqmc_coord_naive") and r["gradient"] == "adjoint" \
            and "error" not in r and "u_accept" in r:
        RC.setdefault((r["family"], r["k"], r["C"], r["p"], r.get("m", 5)), {})[r["method"]] = r
RC = {k: d for k, d in RC.items() if "rqmc_coord" in d}
if RC:
    out.append("\n### C8. RQMC U-update: the paper's coordinate-wise random walk (Alg. 4), incremental and as written, vs a whole-U independence step "
               "coordinate-wise random walk (Alg. 4), incremental and as written. Adjoint, n = 64, C = 2, m = 5\n")
    out.append("| family | D | U update | wall s | min ESS/s | ESS/s vs independence | U accept (per coord.) | max R̂ | max \\|Δmean\\|/sd |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for key in sorted(RC, key=lambda k: (k[1], k[0])):
        d = RC[key]
        ind = d.get("rqmc")
        for meth, lab in (("rqmc", "whole-U independence"), ("rqmc_coord", "Alg. 4, incremental"),
                          ("rqmc_coord_naive", "Alg. 4, as written")):
            r = d.get(meth)
            if r is None:
                continue
            rel = g(r["min_ess_per_s"] / ind["min_ess_per_s"], 2) if ind else "–"
            acc = r.get("u_coord_accept") if meth != "rqmc" else r["u_accept"]
            out.append(f"| {key[0]} | {r['D']} | {lab} | {g(r['wall'])} | {g(r['min_ess_per_s'])} | {rel} | "
                       f"{g(acc, 2)} | {g(r['max_rhat'], 4)} | {g(cmp(r)[0], 2)} |")

E2 = load("results/exp_e2_coord_sweep.jsonl")
if E2:
    out.append("\n### E2. ms per U-update with the paper's coordinate sweep (n = 64, step 0.1)\n")
    out.append("| family | C | D | as written | incremental | speedup | accept per coord. |")
    out.append("|---|---|---|---|---|---|---|")
    for r in E2:
        out.append(f"| {r['family']} | {r['C']} | {r['D']} | {g(r['naive']*1e3)} | {g(r['inc']*1e3)} | "
                   f"{g(r['naive']/r['inc'], 2)} | {g(r['accept'], 2)} |")

G_ = load("results/exp_g_sparse_adla.jsonl")
if G_:
    out.append("\n### G. ms per value+gradient, both on the same sparse algebra: paper's hand-derived ADLA (Alg. 2-3) vs JAX-assembled adjoint\n")
    out.append("| family | C | D | P | Laplace: ADLA | adjoint | PM n=8: ADLA | adjoint | forward only | max \\|Δgrad\\| |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in G_:
        out.append(f"| {r['family']} | {r['C']} | {r['D']} | {r['P']} | {g(r['la_adla']*1e3)} | {g(r['la_adjoint']*1e3)} | "
                   f"{g(r['pm_adla']*1e3)} | {g(r['pm_adjoint']*1e3)} | {g(r['la_fwd_adla']*1e3)} | "
                   f"{max(r['la_grad_diff'], r['pm_grad_diff']):.0e} |")

E_ = load("results/exp_e_rqmc_step.jsonl")
if E_:
    out.append("\n### E. ms per RQMC U-step (n = 64, adjoint, θ = θ_true)\n")
    out.append("| family | C | D | old (2 builds) | shared, 1 proposal | shared, 4 | shared, 16 | proposal build alone | one value+grad (leapfrog) |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for r in E_:
        out.append("| " + " | ".join([r["family"], str(r["C"]), str(r["D"])] +
                   [g(r[x] * 1e3) for x in ("old", "new1", "new4", "new16", "build", "grad")]) + " |")

D_ = load("results/exp_d_adjoint.jsonl")
if D_:
    out.append("\n### D. ms per value-and-gradient: adjoint vs unrolled (n = 8 for PM)\n")
    out.append("| family | C | D | at | Newton iters to 1e-9 | LA adjoint | LA unroll K=4 | LA unroll K=12 | PM adjoint | PM unroll K=4 | PM unroll K=12 | LA forward only (adjoint) |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in D_:
        out.append("| " + " | ".join([r["family"], str(r["C"]), str(r["D"]), r["at"], str(r["iters"])] +
                   [g(r[x] * 1e3) for x in ("la_adj", "la_unr4", "la_unr12", "pm_adj", "pm_unr4", "pm_unr12", "la_fwd_adj")]) + " |")

try:
    out.append("\n### Fill-in of L\n\n```\n" + open("results/fill.txt").read() + "```")
except FileNotFoundError:
    pass
open("results/tables.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))

for label, path in (("adjoint (default)", "results/exp_b.jsonl"), ("unrolled K = 4", "results/exp_b_unroll.jsonl")):
  B = load(path)
  if B:
    t = [f"\n### B. Cost vs number of hyperparameters (bernoulli, D = 400), gradient: {label}\n",
         "| C | k | p | P | nnz(L) | ms PM v+g (n=8) | ms LA v+g | ms full-NUTS v+g | var log w |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in B:
        t.append(f"| {r['C']} | {r['k']} | {r['p']} | {r['P']} | {r['nnz_L']} | {g(r['t_pm']*1e3)} | "
                 f"{g(r['t_la']*1e3)} | {g(r['t_full']*1e3, 2)} | {g(r['logw_var'])} |")
    open("results/tables.md", "a").write("\n".join(t) + "\n")
    print("\n".join(t))
