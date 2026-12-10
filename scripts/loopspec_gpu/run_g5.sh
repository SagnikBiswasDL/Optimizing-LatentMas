#!/bin/bash
# G5 chain on the pod: Stage 0b trace, alpha, then the six-arm run. The server must be up (serve.sh g5).
# Protocol: docs/looped_serving/DELTAEXIT_PIPELINE.md, "GPU stage G5".
cd /workspace/deltaexit
PY=/root/work/loopspec/.venv/bin/python
log=runs/g5_chain.log
say() { echo "$1 $(date -u +%FT%TZ)" >> $log; }
say CHAIN_START
# Stage 0b: every token runs 4 loops, nothing is pruned, every loop is logged. Calibration questions only.
$PY bench_arms.py --prompts calibration40_prompts.jsonl --out runs/g5_cal_trace.jsonl --tokens 2048 \
  --arms trace,loopspec --lanes > runs/g5_cal_trace.log 2>&1 || { say TRACE_FAILED; exit 1; }
say TRACE_DONE
# alpha is frozen here, before any validation request.
if [ ! -s runs/alpha.txt ]; then
  $PY calibrate_gap.py --rows runs/g5_cal_trace.jsonl --epsilon 0.1 --tau0 0.125 \
    --out runs/g5_stage0b.json --alpha-out runs/alpha.txt > runs/g5_stage0b.log 2>&1 || { say CALIBRATE_FAILED; exit 1; }
fi
say "ALPHA_FROZEN $(cat runs/alpha.txt)"
$PY bench_arms.py --prompts validation200_prompts.jsonl --out runs/g5_main.jsonl --tokens 2048 \
  --epsilon 0.1 --tau0 0.125 --alpha-file runs/alpha.txt \
  --arms loopspec,B9,gap,gap_settled,exit_gap_settled,exit_gap > runs/g5_main.log 2>&1
say "MAIN_EXIT $?"
pkill -f "sglang_recurrent.server"
say G5_DONE
