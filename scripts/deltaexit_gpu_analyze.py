#!/usr/bin/env python3
"""Analyse the GPU stage of the DeltaExit study (rows written by the LoopSpec-engine port).

Protocol: docs/looped_serving/DELTAEXIT_PIPELINE.md, "GPU stage on the LoopSpec code".

  g2  wall-clock on 20 validation questions x 160 tokens x repeats
  g3  answer accuracy and decode speed on the full validation split

Intervals are paired bootstraps over questions (10,000 draws, seed 0).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DRAWS = 10_000


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def steps_cells(row):
    stats = row["stats"]
    return stats.get("steps", stats.get("pipeline_cycles", 0)), stats.get("cells", stats.get("recurrent_rows", 0))


def boot(question_ids, fn, draws=DRAWS, seed=0):
    """95% interval of fn(list of question ids) under resampling of questions."""
    rng = random.Random(seed)
    n = len(question_ids)
    vals = []
    for _ in range(draws):
        vals.append(fn([question_ids[rng.randrange(n)] for _ in range(n)]))
    vals.sort()
    return vals[int(0.025 * draws)], vals[int(0.975 * draws) - 1]


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def g2(args):
    rows = read(args.rows)
    arms = list(dict.fromkeys(row["arm"] for row in rows))
    qids = list(dict.fromkeys(row["question_id"] for row in rows))
    by = defaultdict(list)
    for row in rows:
        by[(row["arm"], row["question_id"])].append(row)
    tot = {}
    for (arm, qid), items in by.items():
        steps, cells = zip(*(steps_cells(r) for r in items))
        tot[(arm, qid)] = {
            "tokens": sum(r["decode_tokens"] for r in items), "seconds": sum(r["decode_seconds"] for r in items),
            "steps": sum(steps), "cells": sum(cells),
        }

    def rate(arm, ids):
        return sum(tot[(arm, q)]["tokens"] for q in ids) / sum(tot[(arm, q)]["seconds"] for q in ids)

    def per_token(arm, key, ids):
        return sum(tot[(arm, q)][key] for q in ids) / sum(tot[(arm, q)]["tokens"] for q in ids)

    out = {"questions": len(qids), "repeats": max(r["repeat"] for r in rows) + 1, "tokens": args.tokens, "arms": {}}
    for arm in arms:
        lo, hi = boot(qids, lambda ids: rate(arm, ids))
        entry = {
            "tok_s": rate(arm, qids), "tok_s_ci": [lo, hi],
            "steps_per_token": per_token(arm, "steps", qids), "cells_per_token": per_token(arm, "cells", qids),
        }
        if arm != "loopspec":
            lo, hi = boot(qids, lambda ids: rate(arm, ids) / rate("loopspec", ids))
            entry["speed_vs_loopspec"] = rate(arm, qids) / rate("loopspec", qids)
            entry["speed_vs_loopspec_ci"] = [lo, hi]
        first = [by[(arm, q)][0] for q in qids]
        halts = Counter(h for r in first for h in r["stats"].get("halts", []))
        if halts:
            entry["halt_depths"] = dict(sorted(halts.items()))
            entry["mean_halt_depth"] = sum(k * v for k, v in halts.items()) / sum(halts.values())
        for key in ("prunes", "prune_right", "prune_wrong", "restarts", "drafts", "draft_accepted", "redrafts",
                    "redraft_accepted", "aliases"):
            if any(key in r["stats"] for r in first):
                entry[key] = sum(r["stats"].get(key, 0) for r in first)
        # Is one arm deterministic across its own repeats?
        entry["questions_identical_across_repeats"] = sum(
            all(r["output_ids"] == by[(arm, q)][0]["output_ids"] for r in by[(arm, q)]) for q in qids
        )
        out["arms"][arm] = entry

    def ratio(a, b):
        lo, hi = boot(qids, lambda ids: rate(a, ids) / rate(b, ids))
        return {"ratio": rate(a, qids) / rate(b, qids), "ci": [lo, hi]}

    out["comparisons"] = {}
    for a, b in (("B9", "loopspec"), ("B11", "B9"), ("B10", "B9"), ("readout", "B9"), ("readout", "loopspec"),
                 ("readout_noexit", "loopspec"), ("delta_readout", "B9"), ("B5", "B1"), ("loopspec", "B1"),
                 ("B4", "loopspec")):
        if a in arms and b in arms:
            out["comparisons"][f"{a}/{b}"] = ratio(a, b)

    # G1a and token agreement between arms (repeat 0).
    agree = {}
    for a, b in (("B4", "loopspec"), ("B1", "loopspec"), ("B9", "B5"), ("B10", "B5"), ("B11", "B5"),
                 ("readout", "B5"), ("delta_readout", "B5"), ("B5", "B1")):
        if a in arms and b in arms:
            same = sum(by[(a, q)][0]["output_ids"] == by[(b, q)][0]["output_ids"] for q in qids)
            agree[f"{a}=={b}"] = same
    out["token_agreement_of_20"] = agree
    if "B4" in arms and "loopspec" in arms:
        out["B4_equals_loopspec_steps_and_cells"] = sum(
            steps_cells(by[("B4", q)][0]) == steps_cells(by[("loopspec", q)][0]) for q in qids
        )

    # G1c: against the laptop float32 rows.
    if args.laptop:
        ref = {(r["question_id"], r["arm"]): r for r in read(args.laptop)}
        cmp = {}
        for arm in arms:
            prefix, lanes, mism = [], 0, 0
            for q in qids:
                if (q, arm) not in ref:
                    continue
                mine, theirs = by[(arm, q)][0], ref[(q, arm)]
                d = first_diff(mine["output_ids"], theirs["tokens"])
                n = len(theirs["tokens"]) if d is None else d
                prefix.append(n)
                # Halt k belongs to the lane that reads token k and predicts token k + 1.
                mh, th = mine["stats"].get("halts", []), theirs["halts"]
                usable = max(min(n - 1, len(mh), len(th)), 0)
                lanes += usable
                mism += sum(mh[i] != th[i] for i in range(usable))
            if prefix:
                cmp[arm] = {
                    "questions_identical_to_laptop": sum(p >= args.tokens for p in prefix),
                    "median_common_prefix": sorted(prefix)[len(prefix) // 2], "min_common_prefix": min(prefix),
                    "halts_compared": lanes, "halt_mismatches": mism,
                }
        out["against_laptop_float32"] = cmp

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "g2.json"), "w") as f:
        json.dump(out, f, indent=2)
    lines = ["| Arm | Tokens/s | Speed vs LoopSpec | Steps/token | Cells/token | Mean halt depth |", "|---|---|---|---|---|---|"]
    for arm, e in out["arms"].items():
        rel = "1" if arm == "loopspec" else "%.3f (%.3f to %.3f)" % (e["speed_vs_loopspec"], *e["speed_vs_loopspec_ci"])
        lines.append("| %s | %.1f | %s | %.3f | %.3f | %s |" % (
            arm, e["tok_s"], rel, e["steps_per_token"], e["cells_per_token"],
            "%.3f" % e["mean_halt_depth"] if "mean_halt_depth" in e else "",
        ))
    with open(os.path.join(args.out, "g2.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps({k: out[k] for k in out if k != "arms"}, indent=1))


def g3(args):
    from looped.loopdelta import grade_math

    groups = {}
    for spec in args.rows:
        name, path = spec.split("=", 1)
        for row in read(path):
            label = row["arm"] if name == "main" else name
            groups.setdefault(label, {})[row["question_id"]] = row
    common = None
    for rows in groups.values():
        common = set(rows) if common is None else common & set(rows)
    qids = sorted(common)
    grade = {}
    for label, rows in groups.items():
        for q in qids:
            row = rows[q]
            g = grade_math(row["text"], row["gold"])
            grade[(label, q)] = int(bool(g["correct"]))
    out = {"questions": len(qids), "arms": {}, "grader": "looped.loopdelta.grade_math"}
    for label, rows in groups.items():
        acc = lambda ids, label=label: sum(grade[(label, q)] for q in ids) / len(ids)
        lo, hi = boot(qids, acc)
        rate = lambda ids, rows=rows: (
            sum(rows[q]["decode_tokens"] for q in ids) / sum(rows[q]["decode_seconds"] for q in ids)
        )
        rlo, rhi = boot(qids, rate)
        halts = Counter(h for q in qids for h in rows[q]["stats"].get("halts", []))
        tokens = sum(rows[q]["decode_tokens"] for q in qids)
        steps = sum(steps_cells(rows[q])[0] for q in qids)
        cells = sum(steps_cells(rows[q])[1] for q in qids)
        out["arms"][label] = {
            "correct": sum(grade[(label, q)] for q in qids), "accuracy": acc(qids), "accuracy_ci": [lo, hi],
            "tok_s": rate(qids), "tok_s_ci": [rlo, rhi],
            "mean_new_tokens": sum(rows[q]["completion_tokens"] for q in qids) / len(qids),
            "hit_token_limit": sum(rows[q]["completion_tokens"] >= args.tokens for q in qids),
            "boxed_answer": sum("\\boxed" in rows[q]["text"] for q in qids),
            "steps_per_token": steps / tokens, "cells_per_token": cells / tokens,
            "mean_halt_depth": (sum(k * v for k, v in halts.items()) / sum(halts.values())) if halts else None,
            "seconds_per_question": sum(rows[q]["decode_seconds"] for q in qids) / len(qids),
        }
        for key in ("prunes", "prune_right", "prune_wrong", "restarts", "drafts", "draft_accepted", "redrafts",
                    "redraft_accepted", "switches", "harmful_switches", "blocked_switches"):
            if any(key in rows[q]["stats"] for q in qids):
                out["arms"][label][key] = sum(rows[q]["stats"].get(key, 0) for q in qids)
        entry = out["arms"][label]
        if entry.get("switches"):
            # A switch is harmful when the replaced draft is the parent's argmax again at a later loop.
            per_1000 = lambda ids, rows=rows, key="harmful_switches": (
                1000 * sum(rows[q]["stats"].get(key, 0) for q in ids) / sum(rows[q]["decode_tokens"] for q in ids)
            )
            entry["harmful_switches_per_1000_tokens"] = per_1000(qids)
            entry["harmful_switches_per_1000_tokens_ci"] = list(boot(qids, per_1000))
            entry["switches_per_1000_tokens"] = 1000 * entry["switches"] / tokens
            entry["harmful_share_of_switches"] = entry["harmful_switches"] / entry["switches"]
        judged = entry.get("prune_right", 0) + entry.get("prune_wrong", 0)
        if judged:
            # Of the pruned children on the committed path, the share whose token was not the one emitted.
            entry["prune_precision"] = entry.get("prune_right", 0) / judged
        if entry.get("drafts"):
            entry["first_draft_acceptance"] = entry.get("draft_accepted", 0) / entry["drafts"]
        if entry.get("redrafts"):
            entry["redraft_acceptance"] = entry.get("redraft_accepted", 0) / entry["redrafts"]

    def diff(a, b):
        fn = lambda ids: sum(grade[(a, q)] - grade[(b, q)] for q in ids) / len(ids)
        lo, hi = boot(qids, fn)
        return {
            "difference": fn(qids), "ci": [lo, hi],
            "a_only": sum(grade[(a, q)] > grade[(b, q)] for q in qids),
            "b_only": sum(grade[(a, q)] < grade[(b, q)] for q in qids),
        }

    def speed(a, b):
        ra = lambda ids, r=groups[a]: sum(r[q]["decode_tokens"] for q in ids) / sum(r[q]["decode_seconds"] for q in ids)
        rb = lambda ids, r=groups[b]: sum(r[q]["decode_tokens"] for q in ids) / sum(r[q]["decode_seconds"] for q in ids)
        lo, hi = boot(qids, lambda ids: ra(ids) / rb(ids))
        # Time to finish the same questions also counts answers that got longer or shorter.
        ta = sum(groups[a][q]["decode_seconds"] for q in qids)
        tb = sum(groups[b][q]["decode_seconds"] for q in qids)
        return {"tok_s_ratio": ra(qids) / rb(qids), "ci": [lo, hi], "total_decode_seconds_ratio": ta / tb}

    out["accuracy_differences"] = {}
    out["speed_ratios"] = {}
    for a, b in (("B9", "loopspec"), ("B9", "random"), ("random", "loopspec"), ("readout", "B9"),
                 ("readout", "loopspec"), ("fixed3", "loopspec"), ("fixed2", "loopspec"), ("B9", "fixed3"),
                 ("B11", "loopspec"), ("B11", "B9"), ("delta_noexit", "loopspec"), ("B11", "delta_noexit"),
                 # G5: E1, E2, E3, E4, then the full design against exit alone and against LoopSpec.
                 ("gap", "loopspec"), ("gap_settled", "gap"), ("exit_gap_settled", "gap_settled"),
                 ("exit_gap_settled", "exit_gap"), ("exit_gap_settled", "B9"), ("exit_gap", "B9"),
                 ("exit_gap_settled", "loopspec"), ("exit_gap", "loopspec"), ("gap_settled", "loopspec")):
        if a in groups and b in groups:
            out["accuracy_differences"][f"{a}-{b}"] = diff(a, b)
            out["speed_ratios"][f"{a}/{b}"] = speed(a, b)
    out["identical_tokens"] = {
        f"{a}=={b}": sum(groups[a][q]["output_ids"] == groups[b][q]["output_ids"] for q in qids)
        for a, b in (("delta_noexit", "loopspec"), ("B11", "B9"), ("gap", "loopspec"), ("gap_settled", "loopspec"),
                     ("gap_settled", "gap"), ("exit_gap", "B9"), ("exit_gap_settled", "B9"),
                     ("exit_gap_settled", "exit_gap"))
        if a in groups and b in groups
    }
    out["harmful_switch_differences_per_1000_tokens"] = {}
    for a, b in (("gap_settled", "gap"), ("exit_gap_settled", "exit_gap")):
        if a in groups and b in groups:
            fn = lambda ids, a=a, b=b: 1000 * (
                sum(groups[a][q]["stats"].get("harmful_switches", 0) for q in ids)
                / sum(groups[a][q]["decode_tokens"] for q in ids)
                - sum(groups[b][q]["stats"].get("harmful_switches", 0) for q in ids)
                / sum(groups[b][q]["decode_tokens"] for q in ids)
            )
            out["harmful_switch_differences_per_1000_tokens"][f"{a}-{b}"] = {"difference": fn(qids), "ci": list(boot(qids, fn))}
    levels = sorted({groups[next(iter(groups))][q].get("level") for q in qids})
    out["accuracy_by_level"] = {
        label: {str(lv): sum(grade[(label, q)] for q in qids if rows[q].get("level") == lv) for lv in levels}
        for label, rows in groups.items()
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, args.name + ".json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(args.out, args.name + "_grades.jsonl"), "w") as f:
        for (label, q), ok in sorted(grade.items()):
            f.write(json.dumps({"arm": label, "question_id": q, "correct": ok}) + "\n")
    lines = ["| Arm | Correct of %d | Accuracy | Tokens/s | Mean halt depth | Mean new tokens | Hit token limit |" % len(qids),
             "|---|---|---|---|---|---|---|"]
    for label, e in out["arms"].items():
        lines.append("| %s | %d | %.3f (%.3f to %.3f) | %.1f | %s | %.0f | %d |" % (
            label, e["correct"], e["accuracy"], *e["accuracy_ci"], e["tok_s"],
            "%.3f" % e["mean_halt_depth"] if e["mean_halt_depth"] else "", e["mean_new_tokens"], e["hit_token_limit"],
        ))
    with open(os.path.join(args.out, args.name + ".md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps({k: out[k] for k in ("accuracy_differences", "speed_ratios", "identical_tokens",
                                          "harmful_switch_differences_per_1000_tokens", "accuracy_by_level")}, indent=1))
    extra = ("steps_per_token", "cells_per_token", "prunes", "prune_right", "prune_wrong", "prune_precision", "first_draft_acceptance",
             "redraft_acceptance", "restarts", "switches", "harmful_switches", "blocked_switches",
             "harmful_switches_per_1000_tokens", "harmful_switches_per_1000_tokens_ci")
    print(json.dumps({label: {k: e[k] for k in extra if k in e} for label, e in out["arms"].items()}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("g2")
    a.add_argument("--rows", required=True)
    a.add_argument("--laptop", default=None)
    a.add_argument("--tokens", type=int, default=160)
    a.add_argument("--out", required=True)
    a.set_defaults(fn=g2)
    b = sub.add_parser("g3")
    b.add_argument("--rows", nargs="+", required=True, help="main=path fixed3=path fixed2=path")
    b.add_argument("--tokens", type=int, default=2048)
    b.add_argument("--name", default="g3", help="file stem of the report (g4 for the 2 x 2)")
    b.add_argument("--out", required=True)
    b.set_defaults(fn=g3)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
