#!/usr/bin/env python3
"""Stage 0b of G5: study the logit-gap prune rules offline and choose alpha.

Input: rows written by bench_arms.py for the `trace` arm with --lanes. Every
committed token carries its argmax at each loop, its KV delta at loops 2..R and,
at each loop, the logit gap from that loop's argmax to each earlier loop's argmax.

Each rule is simulated on each token's own trajectory. A token drafts its child
from loop 1. At every later loop before its halt loop, if the argmax differs
from the current draft and the rule fires, the draft is replaced by the argmax.
Head start is the number of loops the surviving child has run when the parent
commits (0 when the child is rejected).

Protocol: docs/looped_serving/DELTAEXIT_PIPELINE.md, "GPU stage G5". Standard library only.
"""
import argparse
import json

ALPHAS = [0, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256]
TAU0S = [0, 0.125, 0.25, 0.5, 1, 2, 4]
GAP_BINS = [0, 0.125, 0.25, 0.5, 1, 2, 4, float("inf")]


def trajectories(path, depth=4):
    """Yield (y, delta, gap): y[t] argmax at loop t, delta[t], gap[t][k] = z_t(y_t) - z_t(y_k)."""
    for line in open(path):
        row = json.loads(line)
        if row.get("arm") != "trace":
            continue
        for lane in row["stats"]["lanes"]:
            if lane["halt"] != depth or len(lane["gaps"]) != depth:
                continue
            y = [None] + [int(v) for v in lane["readouts"]]
            delta = [None, None] + [float(v) for v in lane["deltas"]]
            gap = [None] + [[None] + [float(v) for v in loop] for loop in lane["gaps"]]
            yield y, delta, gap


def simulate(traj, fires, halt=4, consecutive=1):
    """Return (switches, harmful, helpful, head start) of one token under a rule.

    fires(gap, delta) decides a switch; consecutive = 2 is the robust variant.
    A switch is harmful when the replaced draft is the argmax again at a later
    loop up to the halt loop, and helpful when the new draft is the token that
    is finally emitted.
    """
    y, delta, gap = traj
    k, spawn, switches, harmful, helpful, streak = 1, 1, 0, 0, 0, 0
    for t in range(2, halt):
        if y[t] != y[k] and fires(gap[t][k], delta[t]):
            streak += 1
            if streak >= consecutive:
                switches += 1
                harmful += y[k] in y[t + 1:halt + 1]
                helpful += y[t] == y[halt]
                k, spawn, streak = t, t, 0
        else:
            streak = 0
    return switches, harmful, helpful, (halt - spawn) if y[k] == y[halt] else 0


def halt_loop(traj, epsilon, depth=4):
    """The exit rule's halt loop for this token (approximate: the trace ran every loop)."""
    for t in range(2, depth):
        if traj[1][t] < epsilon:
            return t
    return depth


def summarise(trajs, fires, halts=None, consecutive=1):
    total = [0, 0, 0, 0]
    for index, traj in enumerate(trajs):
        result = simulate(traj, fires, halts[index] if halts else 4, consecutive)
        for i in range(4):
            total[i] += result[i]
    n = len(trajs)
    return {
        "switches": total[0], "harmful": total[1], "helpful": total[2],
        "harmful_share": total[1] / total[0] if total[0] else None,
        "switches_per_1000_tokens": 1000 * total[0] / n, "harmful_per_1000_tokens": 1000 * total[1] / n,
        "mean_head_start": total[3] / n,
    }


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra)
    vb = sum((y - mb) ** 2 for y in rb)
    return cov / (va * vb) ** 0.5 if va and vb else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--epsilon", type=float, default=0.1)
    ap.add_argument("--tau0", type=float, default=0.125)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha-out", default=None)
    args = ap.parse_args()

    trajs = list(trajectories(args.rows))
    if not trajs:
        raise SystemExit("no trace trajectories found")
    n = len(trajs)
    halts = [halt_loop(traj, args.epsilon) for traj in trajs]
    out = {
        "tokens": n, "tau0": args.tau0, "epsilon": args.epsilon,
        "first_draft_right": sum(t[0][1] == t[0][4] for t in trajs) / n,
        "argmax_right_by_loop": {str(k): sum(t[0][k] == t[0][4] for t in trajs) / n for k in (1, 2, 3)},
        "exit_halt_loops": {str(k): halts.count(k) / n for k in (2, 3, 4)},
        "loopspec_mean_head_start": sum(3 for t in trajs if t[0][1] == t[0][4]) / n,
    }

    # Every argmax change against the draft that unconditional updating would hold at that loop.
    events = []  # (gap, delta, harmful, helpful, loop)
    for y, delta, gap in trajs:
        k = 1
        for t in (2, 3):
            if y[t] != y[k]:
                events.append((gap[t][k], delta[t], y[k] in y[t + 1:5], y[t] == y[4], t))
                k = t
    gaps = sorted(e[0] for e in events)
    out["argmax_changes"] = len(events)
    out["argmax_changes_per_1000_tokens"] = 1000 * len(events) / n
    out["argmax_changes_by_loop"] = {str(t): sum(e[4] == t for e in events) for t in (2, 3)}
    out["share_of_changes_below_tau0"] = sum(g < args.tau0 for g in gaps) / len(gaps) if gaps else None
    out["gap_quantiles"] = (
        {str(q): gaps[min(int(q * len(gaps)), len(gaps) - 1)] for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if gaps else None
    )
    out["harmful_share_unconditional"] = sum(e[2] for e in events) / len(events) if events else None
    out["harmful_by_gap"] = []
    for lo, hi in zip(GAP_BINS, GAP_BINS[1:]):
        chosen = [e for e in events if lo <= e[0] < hi]
        out["harmful_by_gap"].append({
            "gap_from": lo, "gap_to": hi if hi != float("inf") else None, "changes": len(chosen),
            "harmful_share": sum(e[2] for e in chosen) / len(chosen) if chosen else None,
            "helpful_share": sum(e[3] for e in chosen) / len(chosen) if chosen else None,
        })
    by_delta = sorted(events, key=lambda e: e[1])
    out["harmful_by_delta_third"] = []
    for i in range(3):
        chosen = by_delta[i * len(by_delta) // 3:(i + 1) * len(by_delta) // 3]
        out["harmful_by_delta_third"].append({
            "delta_from": chosen[0][1] if chosen else None, "delta_to": chosen[-1][1] if chosen else None,
            "changes": len(chosen),
            "harmful_share": sum(e[2] for e in chosen) / len(chosen) if chosen else None,
            "helpful_share": sum(e[3] for e in chosen) / len(chosen) if chosen else None,
        })
    out["spearman_gap_delta"] = spearman([e[0] for e in events], [e[1] for e in events])
    out["spearman_gap_harmful"] = spearman([e[0] for e in events], [float(e[2]) for e in events])
    out["spearman_delta_harmful"] = spearman([e[1] for e in events], [float(e[2]) for e in events])

    def fixed(tau0):
        return lambda gap, delta: gap >= tau0

    def gated(alpha):
        return lambda gap, delta: gap >= args.tau0 * (1 + alpha * delta)

    out["fixed"] = {str(t): summarise(trajs, fixed(t)) for t in TAU0S}
    out["gated"] = {str(a): summarise(trajs, gated(a)) for a in ALPHAS}
    out["fixed_with_exit"] = {str(t): summarise(trajs, fixed(t), halts) for t in TAU0S}
    out["gated_with_exit"] = {str(a): summarise(trajs, gated(a), halts) for a in ALPHAS}
    out["fixed_two_consecutive"] = {str(t): summarise(trajs, fixed(t), consecutive=2) for t in TAU0S}
    out["gated_two_consecutive"] = {str(a): summarise(trajs, gated(a), consecutive=2) for a in ALPHAS}

    # alpha: the largest mean head start without the exit; ties go to the smaller alpha.
    best = max(ALPHAS, key=lambda a: (out["gated"][str(a)]["mean_head_start"], -a))
    out["alpha_by_head_start"] = best
    out["gate_passes_stage0b"] = best > 0
    alpha = best
    if best == 0:
        # The gate failed its kill rule. Still give the engine run a real gate to measure:
        # the smallest alpha that at least halves the fixed rule's harmful switches.
        base = out["gated"]["0"]["harmful"]
        halving = [a for a in ALPHAS if a > 0 and out["gated"][str(a)]["harmful"] * 2 <= base]
        alpha = min(halving) if halving else max(ALPHAS)
        out["alpha_fallback_rule"] = "smallest alpha that halves the fixed rule's harmful switches"
    out["alpha"] = alpha
    with open(args.out, "w") as handle:
        json.dump(out, handle, indent=2)
    if args.alpha_out:
        with open(args.alpha_out, "w") as handle:
            handle.write(f"{alpha}\n")

    print(f"tokens {n}; first draft right {out['first_draft_right']:.4f}; LoopSpec head start "
          f"{out['loopspec_mean_head_start']:.4f}")
    print(f"argmax changes {len(events)} ({out['argmax_changes_per_1000_tokens']:.1f} per 1000 tokens); "
          f"below tau0: {out['share_of_changes_below_tau0']}; harmful if always switching: "
          f"{out['harmful_share_unconditional']}")
    print("rule            switches  harmful  helpful  head start")
    for name, table in (("fixed tau0", out["fixed"]), ("gated alpha", out["gated"])):
        for key, e in table.items():
            print(f"{name:12s}{key:>6s} {e['switches']:8d} {e['harmful']:8d} {e['helpful']:8d}   {e['mean_head_start']:.4f}")
    print(f"alpha by head start {best}; gate passes Stage 0b: {out['gate_passes_stage0b']}; alpha used {alpha}")


if __name__ == "__main__":
    main()
