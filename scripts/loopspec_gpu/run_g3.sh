#!/bin/bash
# G3: accuracy and decode speed on the full validation split (200 questions, up to 2048 new tokens).
# usage: run_g3.sh <p>   p = halt probability of the random control, from the calibration run.
cd /workspace/deltaexit
PY=/root/work/loopspec/.venv/bin/python
P=$1
bash serve.sh g3 || exit 1
$PY bench_arms.py --prompts validation200_prompts.jsonl --out runs/g3_main.jsonl --tokens 2048 \
  --arms loopspec,B9,readout,random --random-halt $P > runs/g3_main.log 2>&1
echo "MAIN_DONE $(date -u +%FT%TZ)" >> runs/g3_main.log
for depth in 3 2; do
  bash serve.sh g3_fixed$depth --json-model-override-args "{\"total_ut_steps\": $depth}" || exit 1
  # Probe: token-major decoding must take exactly $depth steps per token on this server.
  $PY bench_arms.py --prompts validation_prompts.jsonl --out runs/g3_fixed${depth}_probe.jsonl --tokens 64 \
    --limit 1 --arms B1 > runs/g3_fixed${depth}_probe.log 2>&1
  $PY bench_arms.py --prompts validation200_prompts.jsonl --out runs/g3_fixed$depth.jsonl --tokens 2048 \
    --arms loopspec > runs/g3_fixed$depth.log 2>&1
  echo "FIXED${depth}_DONE $(date -u +%FT%TZ)" >> runs/g3_fixed$depth.log
done
pkill -f "sglang_recurrent.server"
echo "G3_DONE $(date -u +%FT%TZ)" >> runs/g3_main.log
