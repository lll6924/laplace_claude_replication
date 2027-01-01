"""Follow-up queue: one grouping factor (C = 1, diagonal H), large D."""
import json, os, subprocess, sys, time
PY = sys.executable
WAIT_PID = int(os.environ.get("WAIT_PID", "0"))
while WAIT_PID:
    try:
        os.kill(WAIT_PID, 0); time.sleep(20)
    except ProcessLookupError:
        break
NN = {"pm": 8, "qmc": 64}
runs = [(fam, k, 1, 2, m) for fam in ("bernoulli", "poisson") for k in (800, 3200)
        for m in ("full", "laplace", "pm", "qmc")]
for fam, k, C, p, m in runs:
    args = [PY, "exp_c_mcmc.py", fam, str(k), str(C), str(p), m, str(NN.get(m, 8)), "4"]
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=2700)
        print(r.stdout.strip() or r.stderr[-500:], flush=True)
    except subprocess.TimeoutExpired:
        with open("results/exp_c.jsonl", "a") as fh:
            fh.write(json.dumps(dict(family=fam, k=k, C=C, p=p, method=m, error="timeout 2700s")) + "\n")
        print("TIMEOUT", fam, k, C, m, flush=True)
