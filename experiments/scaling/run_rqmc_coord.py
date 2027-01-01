"""Paper's RQMC update (Algorithm 4), incremental vs naive. Adjoint, n = 64,
crossed C = 2, m = 5; compare with the independence-step rows (method rqmc)."""
import subprocess, sys
PY = sys.executable
configs = [(f, k) for k in (25, 100) for f in ("bernoulli", "negbin", "poisson")]
configs += [("bernoulli", 400), ("negbin", 400)]
for fam, k in configs:
    for meth in ("rqmc_coord", "rqmc_coord_naive"):
        args = [PY, "exp_c_mcmc.py", fam, str(k), "2", "2", meth, "64", "0", "0", "5", "adjoint", "1"]
        try:
            r = subprocess.run(args, capture_output=True, text=True, timeout=5400)
            print(r.stdout.strip() or r.stderr[-500:], flush=True)
        except subprocess.TimeoutExpired:
            print("TIMEOUT", fam, k, meth, flush=True)
open("results/rqmc_coord_done.txt", "w").write("done\n")
