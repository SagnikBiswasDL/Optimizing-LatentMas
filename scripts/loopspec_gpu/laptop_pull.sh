#!/bin/bash
# usage: laptop_pull.sh <ssh host> <local dir> [hours]
# Copy the pod's run files to the laptop every 3 minutes until the chain log says it is done.
host=$1; dest=$2; hours=${3:-7}
mkdir -p "$dest"
end=$(( $(date +%s) + hours * 3600 ))
while [ $(date +%s) -lt $end ]; do
  if rsync -az -e "ssh -o ConnectTimeout=15" "$host:/workspace/deltaexit/runs/" "$dest/" 2>/dev/null; then
    echo "$(date +%H:%M:%S) copied; main rows $(wc -l < "$dest/g5_main.jsonl" 2>/dev/null || echo 0)"
    if grep -q -E "G5_DONE|_FAILED" "$dest/g5_chain.log" 2>/dev/null; then echo "CHAIN_ENDED $(tail -n 1 "$dest/g5_chain.log")"; exit 0; fi
  else
    echo "$(date +%H:%M:%S) copy failed"
  fi
  sleep 180
done
echo "watcher timed out"
