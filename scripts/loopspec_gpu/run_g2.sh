#!/bin/bash
# G2 (wall-clock, 20 validation questions x 160 tokens x 5 repeats), then the full-length calibration run for p.
cd /workspace/deltaexit
PY=/root/work/loopspec/.venv/bin/python
bash serve.sh g2 || exit 1
$PY bench_arms.py --prompts validation_prompts.jsonl --out runs/g2.jsonl --tokens 160 --repeats 5 \
  --arms loopspec,B4,B1,B5,B9,B10,B11,readout,delta_readout,readout_noexit > runs/g2.log 2>&1
echo "G2_DONE $(date -u +%FT%TZ)" >> runs/g2.log
$PY bench_arms.py --prompts calibration40_prompts.jsonl --out runs/cal_b9_full.jsonl --tokens 2048 \
  --arms B9,loopspec > runs/cal_b9_full.log 2>&1
echo "CAL_DONE $(date -u +%FT%TZ)" >> runs/cal_b9_full.log
