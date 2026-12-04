#!/bin/zsh
# Predeclared validation run of docs/looped_serving/DELTAEXIT_PIPELINE.md.
# One CPU float32 process, loaded the same way as calibration (Amendment 3). Resumable:
# rows already on disk are skipped. On battery it stops itself at BATTERY_FLOOR percent.
set -u
cd "$(dirname "$0")/.."
out=artifacts/looped_serving/deltaexit_pipeline/validation
floor=${BATTERY_FLOOR:-20}
mkdir -p $out
.venv/bin/python scripts/deltaexit_pipeline_study.py --split validation --per-level 4 --tokens 160 \
  --epsilon 0.1 --tau 0.939890 --arms B1,B5,B9,B11,readout,B4,B10,delta_readout \
  --device cpu --out $out >> $out/run.log 2>&1 &
job=$!
while kill -0 $job 2>/dev/null; do
  sleep 60
  batt=$(pmset -g batt)
  pct=$(echo "$batt" | sed -n 's/.*[^0-9]\([0-9]*\)%.*/\1/p' | head -1)
  if echo "$batt" | grep -q "Battery Power" && [ -n "$pct" ] && [ "$pct" -le "$floor" ]; then
    echo "BATTERY ${pct}% <= ${floor}%: stopping; rerun this script to resume"
    kill $job
    wait $job 2>/dev/null
    exit 3
  fi
done
wait $job
code=$?
echo "study exited with code $code; $(wc -l < $out/rows.jsonl | tr -d ' ') rows on disk"
exit $code
