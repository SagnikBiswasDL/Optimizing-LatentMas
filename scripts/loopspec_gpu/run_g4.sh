#!/bin/bash
# G4: the 2 x 2 (exit on the target, delta rule on the draft) on 200 questions, up to 2048 new tokens.
# The server must already be up (serve.sh g4); the engine check runs on the same process before this.
cd /workspace/deltaexit
PY=/root/work/loopspec/.venv/bin/python
$PY bench_arms.py --prompts validation200_prompts.jsonl --out runs/g4_main.jsonl --tokens 2048 \
  --arms loopspec,B9,delta_noexit,B11 > runs/g4_main.log 2>&1
echo "MAIN_EXIT $? $(date -u +%FT%TZ)" >> runs/g4_main.log
pkill -f "sglang_recurrent.server"
echo "G4_DONE $(date -u +%FT%TZ)" >> runs/g4_main.log
