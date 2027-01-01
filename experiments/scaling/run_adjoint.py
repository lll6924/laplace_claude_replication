"""Reruns with the adjoint gradient (converged mode). Sequential, nothing else
running, so wall times are comparable. full-NUTS rows are reused."""
import json, subprocess, sys
PY = sys.executable
NN = {"pm": 8, "qmc": 64, "rqmc": 64}
runs = []
# C5: observations per group (nested, D = 100)
for fam in ("poisson", "negbin", "bernoulli"):
    for m in (2, 20, 80):
        for meth in ("laplace", "pm", "qmc"):
            runs.append((fam, 100, 1, 2, meth, m, 2700))
# C1: crossed, D = 50 and 200
for k in (25, 100):
    for fam in ("bernoulli", "negbin", "poisson"):
        for meth in ("laplace", "pm", "qmc", "rqmc"):
            runs.append((fam, k, 2, 2, meth, 5, 2700))
for meth in ("laplace", "pm", "qmc", "rqmc"):
    runs.append(("gaussian", 100, 2, 2, meth, 5, 2700))
# C4: nested, large D
for fam in ("bernoulli", "poisson"):
    for meth in ("laplace", "pm", "qmc"):
        runs.append((fam, 800, 1, 2, meth, 5, 2700))
    for meth in ("laplace", "qmc"):
        runs.append((fam, 3200, 1, 2, meth, 5, 2700))
# C2: P = 66 (all K = 4 / 12 unrolled runs failed)
for meth in ("laplace", "pm", "qmc"):
    runs.append(("bernoulli", 100, 2, 64, meth, 5, 1800))
for fam, k, C, p, meth, m, T in runs:
    args = [PY, "exp_c_mcmc.py", fam, str(k), str(C), str(p), meth, str(NN.get(meth, 8)),
            "0", "0", str(m), "adjoint"]
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=T)
        print(r.stdout.strip() or r.stderr[-500:], flush=True)
    except subprocess.TimeoutExpired:
        with open("results/exp_c.jsonl", "a") as fh:
            fh.write(json.dumps(dict(family=fam, k=k, C=C, p=p, m=m, method=meth, K=0,
                                     gradient="adjoint", error=f"timeout {T}s")) + "\n")
        print("TIMEOUT", fam, k, C, p, meth, m, flush=True)
open("results/adjoint_done.txt", "w").write("done\n")
