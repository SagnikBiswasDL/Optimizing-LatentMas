#!/usr/bin/env python3
"""Run several decode arms against one LoopSpec server, interleaved per question.

The server re-reads DELTAEXIT_CONTROL before every request and appends one line
to DELTAEXIT_STATS after it, so every arm shares one process, one set of weights
and one set of CUDA graphs. Arms are rotated per question so no arm always runs
first. Rows are appended as they finish; a restarted run skips rows on disk.
"""
import argparse
import json
import os
import time
import urllib.request

p = argparse.ArgumentParser()
p.add_argument("--prompts", required=True)
p.add_argument("--out", required=True)
p.add_argument("--tokens", type=int, default=160)
p.add_argument("--arms", required=True)
p.add_argument("--epsilon", type=float, default=0.1)
p.add_argument("--tau", type=float, default=0.939890)
p.add_argument("--tau0", type=float, default=0.125, help="logit-gap threshold of the gap prune rules")
p.add_argument("--alpha", type=float, default=0.0, help="KV-delta weight of the gap_settled rule")
p.add_argument("--alpha-file", default=None, help="read alpha from this file (written by calibrate_gap.py)")
p.add_argument("--repeats", type=int, default=1)
p.add_argument("--random-halt", type=float, default=0.0)
p.add_argument("--limit", type=int, default=None)
p.add_argument("--lanes", action="store_true")
p.add_argument("--check", action="store_true")
p.add_argument("--port", type=int, default=30000)
p.add_argument("--control", default=os.environ.get("DELTAEXIT_CONTROL", "/workspace/deltaexit/control.json"))
p.add_argument("--stats", default=os.environ.get("DELTAEXIT_STATS", "/workspace/deltaexit/stats.jsonl"))
args = p.parse_args()
if args.alpha_file:
    args.alpha = float(open(args.alpha_file).read().strip())

arms = args.arms.split(",")
rows = [json.loads(line) for line in open(args.prompts)][: args.limit]
url = f"http://127.0.0.1:{args.port}/generate"


def last_stats():
    with open(args.stats, "rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(0, size - 4_000_000))
        lines = handle.read().decode().strip().split("\n")
        try:
            return json.loads(lines[-1])
        except ValueError:  # a line caught half-written, or an empty file
            return {}


def run(arm, ids, tokens, tag):
    control = {"arm": arm, "epsilon": args.epsilon, "tau": args.tau, "tag": tag,
               "lanes": args.lanes, "check": args.check, "random_halt": args.random_halt,
               "tau0": args.tau0, "alpha": args.alpha}
    tmp = args.control + ".tmp"
    with open(tmp, "w") as handle:
        json.dump(control, handle)
    os.replace(tmp, args.control)
    body = json.dumps({"input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": tokens}}).encode()
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    response = json.loads(urllib.request.urlopen(request, timeout=1800).read())
    wall = time.perf_counter() - start
    # The server answers the client before it appends the stats line, so wait for it.
    deadline = time.time() + 30
    stats = last_stats()
    while stats.get("tag") != tag:
        if time.time() > deadline:
            raise RuntimeError(f"stats line does not belong to request {tag}: {stats.get('tag')}")
        time.sleep(0.01)
        stats = last_stats()
    meta = response["meta_info"]
    return {
        "arm": arm, "output_ids": response["output_ids"], "text": response["text"], "wall_s": wall,
        "finish_reason": meta.get("finish_reason"), "completion_tokens": meta.get("completion_tokens"),
        "decode_seconds": stats["decode_seconds"], "decode_tokens": stats["decode_tokens"], "stats": stats["stats"],
    }


done = set()
if os.path.exists(args.out):
    for line in open(args.out):
        row = json.loads(line)
        done.add((row["question_id"], row["arm"], row["repeat"]))

# Warm every arm once (kernel compilation, staging buffers) without recording it.
for arm in arms:
    run(arm, rows[0]["input_ids"], 24, f"warm-{arm}-{time.time()}")

with open(args.out, "a") as out:
    for repeat in range(args.repeats):
        for index, row in enumerate(rows):
            shift = (index + repeat) % len(arms)
            for arm in arms[shift:] + arms[:shift]:
                if (row["question_id"], arm, repeat) in done:
                    continue
                tag = f"{row['question_id']}-{arm}-{repeat}-{time.time()}"
                result = run(arm, row["input_ids"], args.tokens, tag)
                result.update(question_id=row["question_id"], level=row.get("level"), repeat=repeat,
                              gold=row.get("gold"), prompt_tokens=len(row["input_ids"]),
                              epsilon=args.epsilon, tau0=args.tau0, alpha=args.alpha)
                out.write(json.dumps(result) + "\n")
                out.flush()
                rate = result["decode_tokens"] / result["decode_seconds"] if result["decode_seconds"] else float("nan")
                stats = result["stats"]
                print(f"{row['question_id'][:10]} r{repeat} {arm:14s} {result['completion_tokens']:5d} tok "
                      f"{rate:7.1f} tok/s steps={stats.get('steps', stats.get('pipeline_cycles'))} "
                      f"cells={stats.get('cells', stats.get('recurrent_rows'))}", flush=True)
print("DONE")
