#!/usr/bin/env python3
"""Stage 0 fit and validation report for the DeltaExit pipeline study.

``fit`` reads the calibration traces (B1 and B5), measures whether the KV delta
predicts a rejected draft, and freezes tau by replaying B11 over the B5 traces.

``report`` reads the validation rows, checks order agreement, compares the arms
with question-level bootstrap intervals, and checks each executed pipeline arm
against a replay of the token-major trace.

Protocol: docs/looped_serving/DELTAEXIT_PIPELINE.md.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from looped.deltaexit_pipeline import arm_config, replay  # noqa: E402

DRAWS = 10_000
SEED = 0
GRID_PCTS = (10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 99)
PIPELINE_ARMS = ("B4", "B9", "B10", "B11", "readout", "delta_readout")


def load(run_dir: str):
    by = defaultdict(dict)
    for name in sorted(glob.glob(os.path.join(run_dir, "rows*.jsonl"))):
        with open(name) as f:
            for line in f:
                line = line.strip()
                if line:
                    row = json.loads(line)
                    by[row["question_id"]][row["arm"]] = row
    return by


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    """Probability that a positive outranks a negative; ties count half."""
    pos = int(label.sum())
    neg = int(len(label) - pos)
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    sorted_score = score[order]
    i = 0
    while i < len(score):
        j = i
        while j + 1 < len(score) and sorted_score[j + 1] == sorted_score[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[label].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def interval(values) -> list:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return [float("nan"), float("nan")]
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def question_draws(n: int) -> np.ndarray:
    return np.random.default_rng(SEED).integers(0, n, size=(DRAWS, n))


def ratio(num, den, draws) -> dict:
    """Ratio of sums over questions with a question-bootstrap interval."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    boot = num[draws].sum(1) / np.maximum(den[draws].sum(1), 1e-12)
    return {"value": float(num.sum() / max(den.sum(), 1e-12)), "ci": interval(boot)}


def ratio_diff(num_a, den_a, num_b, den_b, draws) -> dict:
    num_a, den_a = np.asarray(num_a, dtype=float), np.asarray(den_a, dtype=float)
    num_b, den_b = np.asarray(num_b, dtype=float), np.asarray(den_b, dtype=float)
    boot = (num_a[draws].sum(1) / np.maximum(den_a[draws].sum(1), 1e-12)
            - num_b[draws].sum(1) / np.maximum(den_b[draws].sum(1), 1e-12))
    return {
        "value": float(num_a.sum() / max(den_a.sum(), 1e-12) - num_b.sum() / max(den_b.sum(), 1e-12)),
        "ci": interval(boot),
    }


def draft_table(by, arm="B5"):
    """One record per committed token of the token-major exit trace."""
    out = []
    for qi, qid in enumerate(sorted(by)):
        for lane in by[qid][arm]["lanes"]:
            halt = lane["halt"]
            out.append({
                "q": qi, "halt": halt, "delta2": lane["deltas"][0],
                "rejected": lane["readouts"][0] != lane["readouts"][-1],
                "open": [d for d in lane["deltas"][:max(halt - 2, 0)]],
                "halts_at_2": halt == 2,
            })
    return out


def auroc_with_ci(records, n_questions, draws, keep=lambda r: True):
    recs = [r for r in records if keep(r)]
    if not recs:
        return {"value": float("nan"), "ci": [float("nan"), float("nan")], "n": 0, "positives": 0}
    score = np.array([r["delta2"] for r in recs])
    label = np.array([r["rejected"] for r in recs], dtype=bool)
    q = np.array([r["q"] for r in recs])
    idx_by_q = [np.flatnonzero(q == i) for i in range(n_questions)]
    boots = []
    for row in draws[:2000]:
        take = np.concatenate([idx_by_q[i] for i in row]) if len(row) else np.array([], dtype=int)
        if len(take):
            boots.append(auroc(score[take], label[take]))
    return {
        "value": auroc(score, label), "ci": interval(boots), "n": len(recs),
        "positives": int(label.sum()), "bootstrap_draws": 2000,
    }


def replay_arm(by, arm, epsilon, tau=float("inf"), off_path="never_halt"):
    """Per-question replay ledgers. B4 replays the depth-4 trace, the rest the exit trace."""
    cfg = arm_config(arm, epsilon=epsilon, tau=tau)
    source = "B1" if arm in ("B1", "B4") else "B5"
    out = []
    for qid in sorted(by):
        out.append(replay(by[qid][source], cfg, off_path=off_path))
    return out


def sums(ledgers, key):
    return [float(led[key]) for led in ledgers]


def handoffs(ledgers):
    return [float(len(led["lanes"])) for led in ledgers]


def cmd_fit(args) -> None:
    by = load(args.calibration)
    qids = sorted(by)
    missing = [q for q in qids if "B1" not in by[q] or "B5" not in by[q]]
    if missing:
        raise SystemExit(f"calibration is missing B1 or B5 for {len(missing)} questions")
    eps = by[qids[0]]["B5"]["epsilon"]
    draws = question_draws(len(qids))
    recs = draft_table(by)
    halts = Counter(r["halt"] for r in recs)
    rejected = sum(r["rejected"] for r in recs)
    open_deltas = np.array([d for r in recs for d in r["open"]])
    grid = sorted({float(np.percentile(open_deltas, p)) for p in GRID_PCTS})

    # Stage 0a on the depth-4 trace: does a small delta mean the readout has stopped moving?
    stable = {"below": [0, 0], "above": [0, 0]}
    for qid in qids:
        for lane in by[qid]["B1"]["lanes"]:
            final = lane["readouts"][-1]
            for t, delta in enumerate(lane["deltas"][:-1], start=2):
                side = "below" if delta < eps else "above"
                stable[side][0] += int(lane["readouts"][t - 1] == final)
                stable[side][1] += 1

    base = {}
    for arm in ("B5", "B9", "readout"):
        led = replay_arm(by, arm, eps)
        base[arm] = {
            "steps_per_token": ratio(sums(led, "steps"), handoffs(led), draws),
            "cells_per_token_upper": ratio(sums(led, "cells"), handoffs(led), draws),
        }
    led4 = replay_arm(by, "B4", eps)
    base["B4"] = {
        "steps_per_token": ratio(sums(led4, "steps"), handoffs(led4), draws),
        "cells_per_token_upper": ratio(sums(led4, "cells"), handoffs(led4), draws),
    }
    b9 = replay_arm(by, "B9", eps)

    sweep = []
    for tau in grid:
        entry = {"tau": tau}
        for arm in ("B10", "B11", "delta_readout"):
            led = replay_arm(by, arm, eps, tau)
            entry[arm] = {
                "steps_per_token": float(sum(sums(led, "steps")) / sum(handoffs(led))),
                "cells_per_token_upper": float(sum(sums(led, "cells")) / sum(handoffs(led))),
                "prunes": int(sum(sums(led, "prunes"))),
                "prune_right": int(sum(sums(led, "prune_right"))),
                "prune_wrong": int(sum(sums(led, "prune_wrong"))),
            }
        sweep.append(entry)
    best = min(sweep, key=lambda e: (round(e["B11"]["steps_per_token"], 9), -e["tau"]))
    tau = best["tau"]
    b11 = replay_arm(by, "B11", eps, tau)
    gap = ratio_diff(sums(b11, "steps"), handoffs(b11), sums(b9, "steps"), handoffs(b9), draws)
    auc_all = auroc_with_ci(recs, len(qids), draws)
    auc_open = auroc_with_ci(recs, len(qids), draws, keep=lambda r: not r["halts_at_2"])
    passed = bool(auc_all["ci"][0] > 0.5 and gap["value"] < 0)

    fit = {
        "questions": qids, "epsilon": eps, "tokens_traced": len(recs),
        "halt_depths": {str(k): halts[k] for k in sorted(halts)},
        "mean_halt_depth": float(np.mean([r["halt"] for r in recs])),
        "draft_rejected": {"count": int(rejected), "share": rejected / len(recs)},
        "auroc_delta2_predicts_rejection": auc_all,
        "auroc_among_tokens_that_do_not_halt_at_2": auc_open,
        "readout_already_final": {
            side: {"share": (a / b if b else float("nan")), "n": b} for side, (a, b) in stable.items()
        },
        "tau_grid_percentiles": list(GRID_PCTS), "tau_grid": grid, "sweep": sweep,
        "tau": tau, "replayed_B11_minus_B9_steps_per_token": gap,
        "baselines": base, "pruning_passes_stage0": passed,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(fit, f, indent=2)

    print(f"calibration: {len(qids)} questions, {len(recs)} tokens, epsilon {eps}")
    print(f"halt depths {dict(sorted(halts.items()))}, mean {fit['mean_halt_depth']:.3f}")
    print(f"d1 drafts that differ from the halt-depth readout: {rejected}/{len(recs)} ({rejected / len(recs):.1%})")
    print(f"AUROC, loop-2 delta predicts a rejected draft: {auc_all['value']:.3f} "
          f"[{auc_all['ci'][0]:.3f}, {auc_all['ci'][1]:.3f}]")
    print(f"  among tokens that do not halt at loop 2: {auc_open['value']:.3f} "
          f"[{auc_open['ci'][0]:.3f}, {auc_open['ci'][1]:.3f}] (n={auc_open['n']}, rejected={auc_open['positives']})")
    for side in ("below", "above"):
        s = fit["readout_already_final"][side]
        print(f"depth-4 trace, delta {side} epsilon: readout already equals the depth-4 token {s['share']:.1%} of {s['n']}")
    print("replay on calibration (steps/token, cells/token upper bound):")
    for arm in ("B4", "B5", "B9", "readout"):
        b = base[arm]
        print(f"  {arm:14s} {b['steps_per_token']['value']:.3f}  {b['cells_per_token_upper']['value']:.3f}")
    print("  tau       B10 steps  B11 steps  B11 cells  prunes right wrong   delta_readout steps")
    for e in sweep:
        print(f"  {e['tau']:<9.4f} {e['B10']['steps_per_token']:<10.3f} {e['B11']['steps_per_token']:<10.3f} "
              f"{e['B11']['cells_per_token_upper']:<10.3f} {e['B11']['prunes']:<6d} {e['B11']['prune_right']:<5d} "
              f"{e['B11']['prune_wrong']:<7d} {e['delta_readout']['steps_per_token']:.3f}")
    print(f"frozen tau = {tau:.6f}")
    print(f"replayed B11 minus B9, steps/token: {gap['value']:+.3f} [{gap['ci'][0]:+.3f}, {gap['ci'][1]:+.3f}]")
    print(f"pruning rule passes Stage 0: {passed}")


def cmd_report(args) -> None:
    by = load(args.validation)
    with open(args.fit) as f:
        fit = json.load(f)
    eps, tau = fit["epsilon"], fit["tau"]
    qids = sorted(q for q in by if "B5" in by[q] and "B1" in by[q])
    arms = [a for a in ("B1", "B4", "B5", "B9", "B10", "B11", "readout", "delta_readout")
            if all(a in by[q] for q in qids)]
    draws = question_draws(len(qids))
    out = {"questions": qids, "epsilon": eps, "tau": tau, "arms": arms}

    # E1: order agreement.
    agreement = {}
    for arm in arms:
        if arm in ("B1", "B5"):
            continue
        ref = "B1" if arm == "B4" else "B5"
        bad = []
        for qid in qids:
            a, b = by[qid][arm], by[qid][ref]
            if a["tokens"] != b["tokens"] or a["halts"] != b["halts"]:
                at = next((i for i, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y), None)
                bad.append({"question_id": qid, "first_token_mismatch": at})
        agreement[arm] = {"reference": ref, "identical": len(qids) - len(bad), "of": len(qids), "mismatches": bad}
    out["order_agreement"] = agreement

    def col(arm, key):
        return [float(by[q][arm][key]) for q in qids]

    def tok(arm):
        return [float(len(by[q][arm]["lanes"])) for q in qids]

    metrics = {}
    for arm in arms:
        n = tok(arm)
        row = {
            "tokens": int(sum(n)),
            "steps_per_token": ratio(col(arm, "steps"), n, draws),
            "cells_per_token": ratio(col(arm, "cells"), n, draws),
            "wasted_cells_per_token": ratio(col(arm, "wasted_cells"), n, draws),
            "mean_halt_depth": ratio(col(arm, "committed_cells"), n, draws),
            "mean_width": ratio(col(arm, "cells"), col(arm, "steps"), draws),
            "max_width": int(max(max(int(w) for w in by[q][arm]["widths"]) for q in qids)),
        }
        drafts = col(arm, "drafts")
        if sum(drafts):
            row["draft_acceptance"] = ratio(col(arm, "draft_accepted"), drafts, draws)
        prunes = [a + b for a, b in zip(col(arm, "prune_right"), col(arm, "prune_wrong"))]
        if sum(prunes):
            row["prunes_per_token"] = ratio(prunes, n, draws)
            row["prune_precision"] = ratio(col(arm, "prune_right"), prunes, draws)
        redrafts = col(arm, "redrafts")
        if sum(redrafts):
            row["redraft_acceptance"] = ratio(col(arm, "redraft_accepted"), redrafts, draws)
        metrics[arm] = row
    out["metrics"] = metrics

    pairs = [("B9", "B5"), ("B9", "B4"), ("B11", "B9"), ("B11", "B10"), ("B10", "B9"),
             ("B11", "readout"), ("readout", "B9"), ("delta_readout", "B9"), ("delta_readout", "readout"),
             ("B4", "B1"), ("B5", "B1")]
    diffs = {}
    for a, b in pairs:
        if a in arms and b in arms:
            diffs[f"{a} - {b}"] = {
                key: ratio_diff(col(a, src), tok(a), col(b, src), tok(b), draws)
                for key, src in (("steps_per_token", "steps"), ("cells_per_token", "cells"),
                                 ("wasted_cells_per_token", "wasted_cells"))
            }
    out["paired_differences"] = diffs

    # Replay check against execution.
    check = {}
    for arm in arms:
        if arm not in PIPELINE_ARMS:
            continue
        upper = replay_arm({q: by[q] for q in qids}, arm, eps, tau, "never_halt")
        exact = {key: 0 for key in ("steps", "prunes", "restarts", "tokens", "halts")}
        within = 0
        for qid, led in zip(qids, upper):
            row = by[qid][arm]
            for key in ("steps", "restarts", "tokens", "halts"):
                exact[key] += int(led[key] == row[key])
            # Prunes on the committed path only. Execution also prunes on wrong branches.
            exact["prunes"] += int(
                led["prune_right"] + led["prune_wrong"] == row["prune_right"] + row["prune_wrong"]
            )
            within += int(row["cells"] <= led["cells"])
        check[arm] = {
            **{f"{key}_equal": f"{val}/{len(qids)}" for key, val in exact.items()},
            "cells_within_replay_upper_bound": f"{within}/{len(qids)}",
            "replay_upper_cells_per_token": float(sum(sums(upper, "cells")) / sum(handoffs(upper))),
        }
    out["replay_check"] = check

    # Stage 0 again, on held-out questions.
    recs = draft_table({q: by[q] for q in qids})
    out["validation_stage0"] = {
        "tokens": len(recs),
        "draft_rejected_share": float(np.mean([r["rejected"] for r in recs])),
        "auroc_delta2_predicts_rejection": auroc_with_ci(recs, len(qids), draws),
        "auroc_among_tokens_that_do_not_halt_at_2": auroc_with_ci(
            recs, len(qids), draws, keep=lambda r: not r["halts_at_2"]),
        "halt_depths": dict(sorted(Counter(str(r["halt"]) for r in recs).items())),
    }

    # Post hoc: what any tau would have done on validation. Not used to choose anything.
    sub = {q: by[q] for q in qids}
    open_deltas = np.array([d for r in recs for d in r["open"]])
    post = []
    for p in GRID_PCTS:
        t = float(np.percentile(open_deltas, p))
        entry = {"percentile": p, "tau": t}
        for arm in ("B10", "B11", "delta_readout"):
            led = replay_arm(sub, arm, eps, t)
            entry[arm] = {
                "steps_per_token": float(sum(sums(led, "steps")) / sum(handoffs(led))),
                "cells_per_token_upper": float(sum(sums(led, "cells")) / sum(handoffs(led))),
                "prune_right": int(sum(sums(led, "prune_right"))),
                "prune_wrong": int(sum(sums(led, "prune_wrong"))),
            }
        post.append(entry)
    out["post_hoc_tau_sweep_on_validation"] = post

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(out, f, indent=2)

    def fmt(m, digits=3):
        return f"{m['value']:.{digits}f} ({m['ci'][0]:.{digits}f} to {m['ci'][1]:.{digits}f})"

    lines = [
        f"Validation: {len(qids)} questions, epsilon {eps}, tau {tau:.4f}. 95% intervals from "
        f"{DRAWS:,} question-level bootstrap draws.", "",
        "| Arm | Tokens | Steps per token | Cells per token | Wasted cells per token | Mean halt depth | Draft acceptance | Prune precision |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm in arms:
        m = metrics[arm]
        lines.append(
            f"| {arm} | {m['tokens']} | {fmt(m['steps_per_token'])} | {fmt(m['cells_per_token'])} | "
            f"{fmt(m['wasted_cells_per_token'])} | {m['mean_halt_depth']['value']:.3f} | "
            f"{fmt(m['draft_acceptance']) if 'draft_acceptance' in m else '—'} | "
            f"{fmt(m['prune_precision']) if 'prune_precision' in m else '—'} |"
        )
    lines += ["", "| Difference | Steps per token | Cells per token | Wasted cells per token |", "|---|---|---|---|"]
    for name, d in diffs.items():
        lines.append("| " + name + " | " + " | ".join(
            f"{d[k]['value']:+.3f} ({d[k]['ci'][0]:+.3f} to {d[k]['ci'][1]:+.3f})"
            for k in ("steps_per_token", "cells_per_token", "wasted_cells_per_token")) + " |")
    lines += ["", "Order agreement:"]
    for arm, a in agreement.items():
        lines.append(f"- {arm} against {a['reference']}: {a['identical']}/{a['of']} questions identical in tokens and halt depths")
    lines += ["", "Replay against execution:"]
    for arm, c in check.items():
        lines.append(
            f"- {arm}: steps {c['steps_equal']}, prunes {c['prunes_equal']}, restarts {c['restarts_equal']}, "
            f"cells within the replay bound {c['cells_within_replay_upper_bound']}")
    v = out["validation_stage0"]
    a = v["auroc_delta2_predicts_rejection"]
    b = v["auroc_among_tokens_that_do_not_halt_at_2"]
    lines += ["", f"Held-out Stage 0: {v['draft_rejected_share']:.1%} of {v['tokens']} d1 drafts differ from the "
              f"halt-depth readout. AUROC of the loop-2 delta: {a['value']:.3f} ({a['ci'][0]:.3f} to {a['ci'][1]:.3f}); "
              f"among tokens that do not halt at loop 2: {b['value']:.3f} ({b['ci'][0]:.3f} to {b['ci'][1]:.3f})."]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "table.md"), "w") as f:
        f.write(text)
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("--calibration", required=True)
    fit.add_argument("--out", required=True)
    fit.set_defaults(fn=cmd_fit)
    rep = sub.add_parser("report")
    rep.add_argument("--validation", required=True)
    rep.add_argument("--fit", required=True)
    rep.add_argument("--out", required=True)
    rep.set_defaults(fn=cmd_report)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
