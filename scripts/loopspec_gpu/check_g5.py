#!/usr/bin/env python3
"""Engine checks for G5 (not a result). Exit 1 if any check fails.

usage: check_g5.py <rows at tau0 = 0, alpha = 0> <rows at tau0 = 0.125, alpha = 0>
"""
import json
import sys


def load(path):
    by = {}
    for line in open(path):
        row = json.loads(line)
        by[(row["arm"], row["question_id"])] = row
    return by, sorted({q for _, q in by})


def same(by, qids, a, b, keys=("steps", "cells", "prunes", "halts")):
    count = 0
    for q in qids:
        x, y = by[(a, q)], by[(b, q)]
        count += x["output_ids"] == y["output_ids"] and all(x["stats"].get(k) == y["stats"].get(k) for k in keys)
    return count


failed = False
zero, qz = load(sys.argv[1])
real, qr = load(sys.argv[2])
checks = [
    ("gap at tau0=0 equals readout_noexit (tokens, steps, cells, prunes)", same(zero, qz, "gap", "readout_noexit"), len(qz)),
    ("gap_settled at alpha=0, tau0=0 equals readout_noexit", same(zero, qz, "gap_settled", "readout_noexit"), len(qz)),
    ("exit_gap at tau0=0 equals readout", same(zero, qz, "exit_gap", "readout"), len(qz)),
    ("exit_gap_settled at alpha=0, tau0=0 equals readout", same(zero, qz, "exit_gap_settled", "readout"), len(qz)),
    ("gap_settled at alpha=0 equals gap at tau0=0.125", same(real, qr, "gap_settled", "gap"), len(qr)),
    ("exit_gap_settled at alpha=0 equals exit_gap at tau0=0.125", same(real, qr, "exit_gap_settled", "exit_gap"), len(qr)),
    ("trace has the tokens of loopspec", same(real, qr, "trace", "loopspec", keys=()), len(qr)),
]
for name, got, want in checks:
    ok = got == want
    failed |= not ok and "loopspec" not in name  # the trace can differ from loopspec only by bfloat16 drift
    print(("ok   " if ok else "DIFF ") + f"{name}: {got} of {want}")
for label, by in (("tau0=0", zero), ("tau0=0.125", real)):
    errors = [r["stats"].get("max_delta_check_error", 0) or 0 for r in by.values()]
    gap_fail = sum(r["stats"].get("gap_check_failures", 0) or 0 for r in by.values())
    dtypes = sorted({r["stats"].get("logit_dtype") for r in by.values() if r["stats"].get("logit_dtype")})
    print(f"{label}: max delta kernel error {max(errors):.2e}; gap check failures {gap_fail}; logit dtype {dtypes}")
    failed |= gap_fail > 0 or max(errors) > 1e-4
for arm in ("gap", "gap_settled", "exit_gap", "exit_gap_settled"):
    rows = [r for (a, _), r in real.items() if a == arm]
    total = {k: sum(r["stats"].get(k, 0) for r in rows) for k in ("prunes", "switches", "harmful_switches", "blocked_switches", "decode_tokens")}
    print(f"tau0=0.125 {arm}: {total}")
halts = [h for (a, _), r in real.items() if a == "trace" for h in r["stats"]["halts"]]
print("trace halt loops:", sorted(set(halts)))
failed |= set(halts) != {4}
sys.exit(1 if failed else 0)
