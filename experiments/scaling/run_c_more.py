"""Follow-up: P = 66 (p = 64) with K = 12 Newton steps (K = 4 trapped chains).
Results are written with tag K12 so they do not replace the K = 4 records."""
import json, os, subprocess, sys, time
PY = sys.executable
WAIT_PID = int(os.environ.get("WAIT_PID", "0"))
while WAIT_PID:
    try:
        os.kill(WAIT_PID, 0); time.sleep(20)
    except ProcessLookupError:
        break
for m, n in (("laplace", 8), ("pm", 8), ("qmc", 64)):
    args = [PY, "exp_c_mcmc.py", "bernoulli", "100", "2", "64", m, str(n), "12"]
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=2700)
        print(r.stdout.strip() or r.stderr[-500:], flush=True)
    except subprocess.TimeoutExpired:
        with open("results/exp_c.jsonl", "a") as fh:
            fh.write(json.dumps(dict(family="bernoulli", k=100, C=2, p=64, method=m, K=12,
                                     error="timeout 2700s (blocked)")) + "\n")
