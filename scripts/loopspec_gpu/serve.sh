#!/bin/bash
# usage: serve.sh <name> [extra server flags...]   (starts the DeltaExit-enabled LoopSpec server)
# Stops any server already on port 30000, then waits until the new one is healthy.
name=$1; shift
out=/workspace/deltaexit/runs; mkdir -p $out
pkill -f "sglang_recurrent.server" 2>/dev/null
while pgrep -f "sglang_recurrent.server" >/dev/null || curl -s -m 2 http://127.0.0.1:30000/health >/dev/null 2>&1; do sleep 1; done
sleep 2
cd /root/work/loopspec
export DELTAEXIT_CONTROL=/workspace/deltaexit/control.json
export DELTAEXIT_STATS=/workspace/deltaexit/stats.jsonl
echo '{"arm": "loopspec"}' > $DELTAEXIT_CONTROL
: > $DELTAEXIT_STATS
CUDA_VISIBLE_DEVICES=0 nohup uv run --locked --no-dev python -m sglang_recurrent.server \
  --model models/Ouro-1.4B --host 127.0.0.1 --port 30000 --loopspec --first 1 "$@" \
  > $out/$name.server.log 2>&1 &
srv=$!
for i in $(seq 1 240); do
  curl -s -m 2 http://127.0.0.1:30000/health >/dev/null 2>&1 && { echo "server up after ~$((i * 2))s (pid $srv)"; exit 0; }
  kill -0 $srv 2>/dev/null || { echo "SERVER DIED"; tail -n 40 $out/$name.server.log; exit 1; }
  sleep 2
done
echo "server did not come up"; tail -n 40 $out/$name.server.log; exit 1
