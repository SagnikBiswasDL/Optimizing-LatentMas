#!/bin/zsh
# Laptop-side: copy results from the pod every 3 minutes while the experiment chain runs; when it ends,
# copy everything once more and stop the pod. Exits cleanly if the pod is already stopped (it stops itself).
repo="/Users/sagnikbiswas/Desktop/LLM Research/SEAL + LatentMAS/Steering-Vector-for-Latent-Space-Communication-for-Agents"
dest="$repo/artifacts/looped_serving/deltaexit_pipeline/gpu"
log=/tmp/pod_watch.log
pod=74fpodtle9gly3
mkdir -p "$dest/runs" "$dest/patch"
echo "watch v2 started $(date)" >> $log
copy() {
  rsync -rz --timeout=60 -e "ssh -o ConnectTimeout=15" --exclude '*.server.log' --exclude '*.tgz' deltaexit-pod:/workspace/deltaexit/runs/ "$dest/runs/" >> $log 2>&1
}
fails=0
while true; do
  state=$(ssh -o ConnectTimeout=15 deltaexit-pod 'pgrep -f "[r]un_chain.sh" >/dev/null && echo running || echo ended' 2>/dev/null)
  if [ "$state" = "ended" ]; then break; fi
  if [ "$state" = "running" ]; then
    fails=0; copy
  else
    fails=$((fails + 1))
    echo "ssh failed ($fails) $(date)" >> $log
    if [ $fails -ge 5 ]; then echo "WATCH_DONE ssh_unreachable (pod stopped itself, or no network)" >> $log; exit 0; fi
  fi
  sleep 180
done
echo "chain ended $(date)" >> $log
for try in 1 2 3; do copy && break; sleep 10; done
rsync -rz -e "ssh -o ConnectTimeout=15" deltaexit-pod:/workspace/deltaexit/runs/g3.server.log deltaexit-pod:/workspace/deltaexit/runs/g2.server.log "$dest/runs/" >> $log 2>&1
rsync -rz -e "ssh -o ConnectTimeout=15" deltaexit-pod:/workspace/deltaexit/patch/ "$dest/patch/" >> $log 2>&1
echo "copied $(ls "$dest/runs" | wc -l) files $(date)" >> $log
if ! grep -q "G3_DONE" "$dest/runs/g3_main.log" 2>/dev/null; then
  echo "chain ended WITHOUT G3_DONE; leaving the stop to the pod's own guard (10 min grace) $(date)" >> $log
  echo "WATCH_DONE abnormal" >> $log; exit 0
fi
# The laptop's runpodctl cannot resolve its API host, so ask the pod to stop itself (same call as autostop.sh).
ssh -o ConnectTimeout=15 deltaexit-pod 'export RUNPOD_API_KEY=$(tr "\0" "\n" < /proc/1/environ | sed -n "s/^RUNPOD_API_KEY=//p"); curl -s -m 30 -o /dev/null -w "rest http %{http_code}\n" --request POST --url https://api.runpod.io/v2/pods/74fpodtle9gly3/action --header "Authorization: Bearer $RUNPOD_API_KEY" --header "Content-Type: application/json" --data "{\"action\":\"stop\"}"' >> $log 2>&1
echo "stop requested, ssh exit $? $(date)" >> $log
sleep 45
if ssh -o ConnectTimeout=15 deltaexit-pod true 2>/dev/null; then echo "pod still reachable after stop request" >> $log; else echo "pod unreachable after stop request (stopped)" >> $log; fi
echo "WATCH_DONE" >> $log
