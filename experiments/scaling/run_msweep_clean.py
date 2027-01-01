"""Clean (uncontended) reruns of the m-sweep's full and unrolled (K = 6) runs,
after run_adjoint.py, so C5 / C6 compare like with like."""
import json, os, subprocess, sys, time
PY = sys.executable
while not os.path.exists("results/adjoint_done.txt"):
    time.sleep(30)
NN = {"pm": 8, "qmc": 64}
for fam in ("poisson", "negbin", "bernoulli"):
    for m in (2, 20, 80):
        for meth in ("full", "laplace", "pm", "qmc"):
            args = [PY, "exp_c_mcmc.py", fam, "100", "1", "2", meth, str(NN.get(meth, 8)),
                    "6", "0", str(m), "unroll"]
            try:
                r = subprocess.run(args, capture_output=True, text=True, timeout=2700)
                print(r.stdout.strip() or r.stderr[-500:], flush=True)
            except subprocess.TimeoutExpired:
                print("TIMEOUT", fam, m, meth, flush=True)
open("results/msweep_clean_done.txt", "w").write("done\n")
