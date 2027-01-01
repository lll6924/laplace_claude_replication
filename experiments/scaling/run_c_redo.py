"""Rerun every experiment-C run whose latest record has no wall_blocked flag
(timed before the async-dispatch fix) or was cut by the old 45-min guard."""
import json, os, subprocess, sys, time
PY = sys.executable
WAIT_PID = int(os.environ.get("WAIT_PID", "0"))
while WAIT_PID:
    try:
        os.kill(WAIT_PID, 0); time.sleep(20)
    except ProcessLookupError:
        break
latest = {}
for l in open("results/exp_c.jsonl"):
    r = json.loads(l)
    latest[(r["family"], r["k"], r["C"], r["p"], r["method"])] = r
todo = [(key, r) for key, r in latest.items()
        if not r.get("wall_blocked") and not str(r.get("error", "")).startswith("timeout 2700s (blocked)")]
print(len(todo), "to redo", flush=True)
for (fam, k, C, p, m), r in todo:
    args = [PY, "exp_c_mcmc.py", fam, str(k), str(C), str(p), m, str(r.get("n", 8)), "4"]
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=2700)
        print(out.stdout.strip() or out.stderr[-500:], flush=True)
    except subprocess.TimeoutExpired:
        with open("results/exp_c.jsonl", "a") as fh:
            fh.write(json.dumps(dict(family=fam, k=k, C=C, p=p, method=m,
                                     error="timeout 2700s (blocked)")) + "\n")
        print("TIMEOUT", fam, k, C, p, m, flush=True)
