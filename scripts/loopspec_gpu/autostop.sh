#!/bin/bash
# Stop this pod shortly after the experiment chain ends, or at 17:10 UTC (9:10 AM PT), whichever is first.
# Uses the pod-scoped key from the container environment (never printed). Tries the REST API, then the CLI,
# and keeps retrying every 3 minutes for as long as the pod is still up. /workspace survives the stop.
log=/workspace/deltaexit/runs/autostop.log
deadline=$(date -u -d "2026-12-04 17:10:00" +%s)
echo "armed $(date -u +%FT%TZ)" >> $log
while pgrep -f "run_chain.sh" >/dev/null && [ $(date -u +%s) -lt $deadline ]; do sleep 20; done
echo "chain ended or deadline reached $(date -u +%FT%TZ)" >> $log
pkill -f "sglang_recurrent.server" 2>/dev/null
# Clean finish: 3 minutes of grace. Abnormal finish (no G3_DONE marker): 10 minutes, so a repair is possible.
grace=600; grep -q "G3_DONE" /workspace/deltaexit/runs/g3_main.log 2>/dev/null && grace=180
echo "grace $grace s" >> $log
end=$(( $(date -u +%s) + grace ))
while [ $(date -u +%s) -lt $end ] && [ $(date -u +%s) -lt $deadline ]; do sleep 10; done
# One archive of everything needed tomorrow, on the persistent volume.
cd /workspace/deltaexit && tar czf results_final.tgz --exclude='*.tgz' runs patch *.py *.sh 2>> $log
echo "archived $(ls -la results_final.tgz 2>/dev/null | awk '{print $5}') bytes" >> $log
sync
export RUNPOD_API_KEY=$(tr "\0" "\n" < /proc/1/environ | sed -n "s/^RUNPOD_API_KEY=//p")
while true; do
  echo "stopping via REST $(date -u +%FT%TZ)" >> $log
  curl -s -m 30 -o /dev/null -w "rest http %{http_code}\n" --request POST \
    --url "https://api.runpod.io/v2/pods/74fpodtle9gly3/action" \
    --header "Authorization: Bearer $RUNPOD_API_KEY" --header "Content-Type: application/json" \
    --data '{"action":"stop"}' >> $log 2>&1
  sleep 45
  echo "stopping via CLI $(date -u +%FT%TZ)" >> $log
  runpodctl stop pod 74fpodtle9gly3 >> $log 2>&1
  echo "cli exit $?" >> $log
  sleep 135
done
