#!/usr/bin/env python3
"""Run the DeltaExit pipeline arms on a frozen split and save one row per question and arm.

Protocol: docs/looped_serving/DELTAEXIT_PIPELINE.md. Questions come from the frozen
MATH-train splits (calibration for fitting tau, validation for the comparison).
The confirmation reserve and the final benchmarks are not read.

Each row holds the committed tokens, the per-token halt depths, the per-loop
readouts and KV deltas of every committed token, and the step and cell ledger.
Rows are appended as they finish, and a restarted process skips rows on disk.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SPLITS = os.path.join("artifacts", "looped_serving", "splits")
LEDGER = (
    "steps", "cells", "committed_cells", "wasted_cells", "waste_pruned", "waste_rejected", "waste_tail",
    "drafts", "draft_accepted", "draft_rejected", "draft_pruned", "redrafts", "redraft_accepted",
    "redraft_rejected", "redraft_pruned", "restarts", "prunes", "prune_right", "prune_wrong",
)


def load_split(name: str, per_level: int):
    """The first ``per_level`` questions of each MATH level, in the split file's order."""
    gold = {}
    with open(os.path.join(SPLITS, f"math_train_{name}.gold.jsonl")) as f:
        for line in f:
            row = json.loads(line)
            gold[row["question_id"]] = row
    taken = {level: 0 for level in range(1, 6)}
    out = []
    with open(os.path.join(SPLITS, f"math_train_{name}.items.jsonl")) as f:
        for line in f:
            row = json.loads(line)
            level = int(gold[row["question_id"]]["level"])
            if level in taken and taken[level] < per_level:
                taken[level] += 1
                out.append({"question_id": row["question_id"], "level": level, "text": row["text"]})
    out.sort(key=lambda item: item["level"])
    return out


def read_rows(path: str):
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def read_all_rows(out_dir: str):
    rows = []
    for name in sorted(glob.glob(os.path.join(out_dir, "rows*.jsonl"))):
        rows.extend(read_rows(name))
    return rows


def load_shared_model(path: str, model_id: str, revision: str):
    """Float32 weights memory-mapped from one file, so several processes share the pages.

    The file is written once from the pinned checkpoint loaded the ordinary way. A
    later process builds the module without initialising it and maps the file in.
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.modeling_utils import no_init_weights

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=True)
    if not os.path.exists(path):
        model = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, trust_remote_code=True,
            torch_dtype=torch.float32, attn_implementation="sdpa",
        )
        tmp = path + ".tmp"
        torch.save(model.state_dict(), tmp)
        os.replace(tmp, path)
        del model
    config = AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=True)
    with no_init_weights():
        model = AutoModelForCausalLM.from_config(
            config, trust_remote_code=True, code_revision=revision,
            torch_dtype=torch.float32, attn_implementation="sdpa",
        )
    state = torch.load(path, mmap=True, weights_only=True)
    missing, unexpected = model.load_state_dict(state, assign=True, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"shared weights do not match the model: missing {missing}, unexpected {unexpected}")
    return model, tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["calibration", "validation"])
    ap.add_argument("--per-level", type=int, required=True)
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--epsilon", type=float, required=True)
    ap.add_argument("--tau", type=float, default=float("inf"))
    ap.add_argument("--arms", required=True, help="comma-separated arm names")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--batched", action="store_true", help="batch the MLP across lanes (not bit-exact)")
    ap.add_argument("--shard", default="0/1", help="i/n: run questions i, i+n, i+2n, ...")
    ap.add_argument("--shared-weights", default=None, help="float32 state-dict file to memory-map")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--only", default=None, help="comma-separated question ids")
    args = ap.parse_args()

    import torch

    if args.threads:
        torch.set_num_threads(args.threads)
    shard, shards = (int(x) for x in args.shard.split("/"))

    from looped import prompts as P
    from looped.deltaexit_pipeline import ARMS, arm_config, generate_deltaexit
    from looped.ouro_adapter import OURO_BASE_ID, OURO_BASE_REVISION, OuroRunner

    arms = [a for a in args.arms.split(",") if a]
    for arm in arms:
        if arm not in ARMS:
            raise SystemExit(f"unknown arm {arm}")
    items = load_split(args.split, args.per_level)
    all_ids = [item["question_id"] for item in items]
    items = items[shard::shards]
    if args.only:
        keep = set(args.only.split(","))
        items = [item for item in items if item["question_id"] in keep]
    os.makedirs(args.out, exist_ok=True)
    tag = "" if shards == 1 else f".{shard}of{shards}"
    path = os.path.join(args.out, f"rows{tag}.jsonl")
    done = {(row["question_id"], row["arm"]) for row in read_all_rows(args.out)}

    if args.shared_weights:
        if args.dtype != "float32" or args.device != "cpu":
            raise SystemExit("--shared-weights is float32 on cpu only")
        model, tokenizer = load_shared_model(args.shared_weights, OURO_BASE_ID, OURO_BASE_REVISION)
        runner = OuroRunner(
            model_id=OURO_BASE_ID, revision=OURO_BASE_REVISION, think=False,
            device="cpu", model=model, tokenizer=tokenizer,
        )
    else:
        runner = OuroRunner(
            model_id=OURO_BASE_ID, revision=OURO_BASE_REVISION, think=False,
            attn_implementation="sdpa", dtype=args.dtype, device=args.device,
        )
    protocol = {
        "model": OURO_BASE_ID, "revision": OURO_BASE_REVISION, "dtype": args.dtype,
        "device": str(runner.device), "torch": torch.__version__, "machine": platform.platform(),
        "split": args.split, "per_level": args.per_level, "tokens": args.tokens,
        "epsilon": args.epsilon, "tau": args.tau, "depth": 4, "draft_depth": 1,
        "batched": args.batched, "prompt": "looped.prompts.solver, non-thinking chat template",
        "shard": args.shard, "shared_weights": bool(args.shared_weights), "threads": torch.get_num_threads(),
        "split_question_ids": all_ids, "question_ids": [item["question_id"] for item in items],
    }
    stamp = os.path.join(args.out, f"protocol{tag}.json")
    runs = []
    if os.path.exists(stamp):
        with open(stamp) as f:
            runs = json.load(f).get("runs", [])
    runs.append({"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "arms": arms, **protocol})
    with open(stamp, "w") as f:
        json.dump({"runs": runs}, f, indent=2)
    print(f"{args.split}: {len(items)} questions, arms {arms}, {len(done)} rows on disk", flush=True)

    with open(path, "a") as f:
        for n, item in enumerate(items):
            prompt = runner.chat_ids(P.msgs(P.solver(item["text"])), think=False)
            for arm in arms:
                if (item["question_id"], arm) in done:
                    continue
                cfg = arm_config(arm, epsilon=args.epsilon, tau=args.tau)
                out = generate_deltaexit(
                    runner, prompt, max_new_tokens=args.tokens, cfg=cfg, batched=args.batched,
                )
                row = {
                    "question_id": item["question_id"], "level": item["level"], "arm": arm,
                    "epsilon": cfg.epsilon, "tau": None if cfg.tau == float("inf") else cfg.tau,
                    "prune": cfg.prune, "redraft": cfg.redraft, "pipeline": cfg.pipeline,
                    "tokens": out["tokens"], "halts": out["halts"], "hit_eos": out["hit_eos"],
                    "lanes": out["lanes"], "prune_log": out["prune_log"], "widths": out["widths"],
                    "prompt_tokens": out["prompt_tokens"], "wall_s": out["wall_s"], "text": out["text"],
                }
                for key in LEDGER:
                    row[key] = out.get(key, 0)
                f.write(json.dumps(row) + "\n")
                f.flush()
                os.fsync(f.fileno())
                handoffs = max(len(out["lanes"]), 1)
                print(
                    f"[{n + 1}/{len(items)}] {item['question_id']} L{item['level']} {arm}: "
                    f"{len(out['tokens'])} tokens, {out['steps'] / handoffs:.3f} steps/token, "
                    f"{out['cells'] / handoffs:.3f} cells/token, {out['wall_s']:.0f}s, "
                    f"{1000 * out['wall_s'] / max(out['cells'], 1):.0f} ms/cell, "
                    f"peak rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30:.1f} GB",
                    flush=True,
                )
                del out
                if runner.device.type == "mps":
                    torch.mps.empty_cache()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
