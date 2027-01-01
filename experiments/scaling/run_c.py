"""Queue for experiment C: one subprocess per run, sequential, with a timeout."""
import json, subprocess, sys, time
PY = sys.executable
import os
runs = []
M = ["full", "laplace", "pm", "qmc", "rqmc"]
WAIT_PID = int(os.environ.get("WAIT_PID", "0"))
NN = {"pm": 8, "qmc": 64, "rqmc": 64}
# 1. D x family (D = 800 runs go last: they are slow)
for k in (25, 100):
    for fam in ("bernoulli", "negbin", "poisson"):
        for m in M:
            runs.append((fam, k, 2, 2, m))
for m in M:
    runs.append(("gaussian", 100, 2, 2, m))
# 2. hyperparameter count (bernoulli, D = 200)
for p in (1, 8, 32, 64):
    for m in ("full", "laplace", "pm", "qmc"):
        runs.append(("bernoulli", 100, 2, p, m))
for C in (1, 4, 8):
    for m in ("full", "laplace", "pm", "qmc"):
        runs.append(("bernoulli", 200 // C, C, 2, m))
late = [(fam, 400, 2, 2, m) for fam in ("bernoulli", "negbin", "poisson") for m in M]
done = set()
if os.path.exists("results/exp_c.jsonl"):
    for l in open("results/exp_c.jsonl"):
        r = json.loads(l)
        done.add((r["family"], r["k"], r["C"], r["p"], r["method"]))
runs = [r for r in runs + late if r not in done and r != ("bernoulli", 400, 2, 2, "laplace")]
while WAIT_PID:
    try:
        os.kill(WAIT_PID, 0); time.sleep(10)
    except ProcessLookupError:
        break
print(len(runs), "runs queued", flush=True)
TIMEOUT = 2700
for fam, k, C, p, m in runs:
    args = [PY, "exp_c_mcmc.py", fam, str(k), str(C), str(p), m, str(NN.get(m, 8)), "4"]
    t0 = time.time()
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=TIMEOUT)
        print(r.stdout.strip() or r.stderr[-500:], flush=True)
    except subprocess.TimeoutExpired:
        with open("results/exp_c.jsonl", "a") as fh:
            fh.write(json.dumps(dict(family=fam, k=k, C=C, p=p, method=m,
                                     error=f"timeout {TIMEOUT}s")) + "\n")
        print("TIMEOUT", fam, k, C, p, m, flush=True)
