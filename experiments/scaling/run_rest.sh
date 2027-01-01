#!/bin/zsh
cd "$(dirname "$0")"
"/Users/jilai/Library/CloudStorage/OneDrive-CaliforniaStateUniversitySanMarcos/Desktop/claude_research/mixedjax/.venv/bin/python" run_c_extra.py   >> results/exp_c_extra.log 2>&1
"/Users/jilai/Library/CloudStorage/OneDrive-CaliforniaStateUniversitySanMarcos/Desktop/claude_research/mixedjax/.venv/bin/python" run_c_redo.py    >> results/exp_c_redo.log 2>&1
"/Users/jilai/Library/CloudStorage/OneDrive-CaliforniaStateUniversitySanMarcos/Desktop/claude_research/mixedjax/.venv/bin/python" run_c_more.py    >> results/exp_c_more.log 2>&1
WAIT_PID=51143 "/Users/jilai/Library/CloudStorage/OneDrive-CaliforniaStateUniversitySanMarcos/Desktop/claude_research/mixedjax/.venv/bin/python" exp_b_hyper_cost.py > results/exp_b.log 2>&1
echo done > results/rest_done.txt
