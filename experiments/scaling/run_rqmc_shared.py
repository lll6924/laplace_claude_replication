"""RQMC U-step: scheme as written (rqmc_old) vs proposal built once per sweep
(rqmc, n_props = 1 and 4). Adjoint, n = 64, crossed C = 2, m = 5. Sequential,
nothing else running; the three variants of a config run back to back."""
import json, subprocess, sys
PY = sys.executable
configs = [(f, k) for k in (25, 100) for f in ("bernoulli", "negbin", "poisson", "gaussian")]
configs += [("bernoulli", 400), ("negbin", 400)]
for fam, k in configs:
    for meth, npr in (("rqmc_old", 1), ("rqmc", 1), ("rqmc", 4)):
        args = [PY, "exp_c_mcmc.py", fam, str(k), "2", "2", meth, "64", "0", "0", "5",
                "adjoint", str(npr)]
        try:
            r = subprocess.run(args, capture_output=True, text=True, timeout=3600)
            print(r.stdout.strip() or r.stderr[-500:], flush=True)
        except subprocess.TimeoutExpired:
            print("TIMEOUT", fam, k, meth, npr, flush=True)
open("results/rqmc_shared_done.txt", "w").write("done\n")
