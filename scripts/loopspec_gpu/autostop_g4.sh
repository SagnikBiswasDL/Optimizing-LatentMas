#!/bin/bash
# usage: autostop.sh <pod id> <deadline, UTC, "YYYY-MM-DD HH:MM:SS">
# Stops this pod at the deadline, or 10 minutes after run_g4.sh has started and ended, whichever is first.
# Uses the pod-scoped key from the container environment (never printed); retries until the pod is down.
pod=$1
log=/workspace/deltaexit/runs/autostop.log
deadline=$(date -u -d "$2" +%s)
echo "armed $(date -u +%FT%TZ) pod $pod deadline $2" >> $log
seen=0
while [ $(date -u +%s) -lt $deadline ]; do
  if pgrep -f "[r]un_g4.sh" >/dev/null; then seen=1; elif [ $seen = 1 ]; then break; fi
  sleep 20
done
echo "run ended or deadline reached $(date -u +%FT%TZ)" >> $log
end=$(( $(date -u +%s) + 600 ))
while [ $(date -u +%s) -lt $end ] && [ $(date -u +%s) -lt $deadline ]; do sleep 10; done
pkill -f "sglang_recurrent.server" 2>/dev/null
sync
export RUNPOD_API_KEY=$(tr "\0" "\n" < /proc/1/environ | sed -n "s/^RUNPOD_API_KEY=//p")
while true; do
  echo "stopping via REST $(date -u +%FT%TZ)" >> $log
  curl -s -m 30 -o /dev/null -w "rest http %{http_code}\n" --request POST \
    --url "https://api.runpod.io/v2/pods/$pod/action" \
    --header "Authorization: Bearer $RUNPOD_API_KEY" --header "Content-Type: application/json" \
    --data '{"action":"stop"}' >> $log 2>&1
  sleep 180
done
