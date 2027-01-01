"""Follow-up: observations per group m (nested, C = 1, k = 100, D = 100).
Strong data per group (m = 80) is where non-centered full NUTS has bad geometry."""
import json, os, subprocess, sys, time
PY = sys.executable
WAIT_PID = int(os.environ.get("WAIT_PID", "0"))
while WAIT_PID:
    try:
        os.kill(WAIT_PID, 0); time.sleep(20)
    except ProcessLookupError:
        break
NN = {"pm": 8, "qmc": 64}
for fam in ("poisson", "negbin", "bernoulli"):
    for m in (2, 20, 80):
        for meth in ("full", "laplace", "pm", "qmc"):
            args = [PY, "exp_c_mcmc.py", fam, "100", "1", "2", meth, str(NN.get(meth, 8)), "6", "0", str(m)]
            try:
                r = subprocess.run(args, capture_output=True, text=True, timeout=2700)
                print(r.stdout.strip() or r.stderr[-500:], flush=True)
            except subprocess.TimeoutExpired:
                with open("results/exp_c.jsonl", "a") as fh:
                    fh.write(json.dumps(dict(family=fam, k=100, C=1, p=2, m=m, method=meth, K=6,
                                             error="timeout 2700s (blocked)")) + "\n")
