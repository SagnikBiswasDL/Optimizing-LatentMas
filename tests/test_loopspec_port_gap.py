"""Scheduler checks for the gap prune rules in the LoopSpec engine port, on a toy model.

The engine itself needs CUDA; run_schedule does not. The toy model gives every
(prefix, loop) a fixed logit vector, so every lossless arm must emit the same tokens.
"""
import importlib.util
import json
import os
import random
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load():
    pytest.importorskip("torch")
    triton = types.ModuleType("triton")
    triton.jit = lambda fn: fn
    language = types.ModuleType("triton.language")
    language.constexpr = int
    triton.language = language
    sys.modules.setdefault("triton", triton)
    sys.modules.setdefault("triton.language", language)
    package = types.ModuleType("loopspec_port_stub")
    package.__path__ = []
    sys.modules["loopspec_port_stub"] = package
    request = types.ModuleType("loopspec_port_stub.request")
    request.RecurrentRequest = object
    sys.modules["loopspec_port_stub.request"] = request
    spec = importlib.util.spec_from_file_location(
        "loopspec_port_stub.deltaexit", os.path.join(ROOT, "looped", "loopspec_port", "deltaexit.py"),
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["loopspec_port_stub.deltaexit"] = module
    spec.loader.exec_module(module)
    return module


def _load_calibrate():
    spec = importlib.util.spec_from_file_location(
        "calibrate_gap", os.path.join(ROOT, "scripts", "loopspec_gpu", "calibrate_gap.py"),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ToyCells:
    """Logits depend only on the committed prefix and the loop, as in a real model."""

    VOCAB = 9

    def __init__(self, cfg, seed):
        self.cfg = cfg
        self.seed = seed
        self.prefix = {}

    def spawn(self, lane):
        base = () if lane.parent is None else self.prefix[id(lane.parent)]
        self.prefix[id(lane)] = base + (lane.token,)

    def _logits(self, prefix, loop):
        rng = random.Random(repr((self.seed, prefix)))
        final = [rng.uniform(0, 4) for _ in range(self.VOCAB)]
        noise = random.Random(repr((self.seed, prefix, loop)))
        scale = 0.9 * (4 - loop)
        # Multiples of 0.125, like bfloat16 logits of this size.
        return [round((f + scale * noise.uniform(-1, 1)) * 8) / 8 for f in final]

    def _delta(self, prefix, loop):
        return random.Random(repr((self.seed, prefix, loop, "d"))).uniform(0, 1.6) / loop

    def probes(self, lane):
        if self.cfg.trace:
            return list(lane.readouts)
        if self.cfg.prune in ("gap", "gap_settled") and lane.child is not None:
            return [lane.child.token]
        return []

    def advance(self, lanes):
        out = []
        for lane in lanes:
            loop = lane.loops + 1
            logits = self._logits(self.prefix[id(lane)], loop)
            top = max(range(self.VOCAB), key=lambda v: (logits[v], -v))
            gaps = tuple(logits[top] - logits[token] for token in self.probes(lane))
            out.append((top, self._delta(self.prefix[id(lane)], loop), gaps))
        return out

    def halt(self, lane):
        pass

    def drop(self, lane):
        pass

    def commit(self, lane):
        pass

    def end_step(self, lanes):
        pass

    def finish(self):
        pass


def _run(mod, arm, seed, tokens=120, **kw):
    cfg = mod.arm_config(arm, epsilon=kw.pop("epsilon", 0.35), **kw)
    return mod.run_schedule(1, tokens, cfg, ToyCells(cfg, seed))


KEYS = ("tokens", "steps", "cells", "prunes", "prune_right", "prune_wrong", "halts", "restarts")


@pytest.mark.parametrize("seed", range(6))
def test_gap_rules_reduce_to_known_arms(seed):
    mod = _load()
    # A zero threshold is the readout (top-1) prune, without and with the exit.
    a, b = _run(mod, "gap", seed, tau0=0.0), _run(mod, "readout_noexit", seed)
    assert all(a[k] == b[k] for k in KEYS)
    a, b = _run(mod, "exit_gap", seed, tau0=0.0), _run(mod, "readout", seed)
    assert all(a[k] == b[k] for k in KEYS)
    # alpha = 0 is the fixed rule.
    a, b = _run(mod, "gap_settled", seed, alpha=0.0), _run(mod, "gap", seed)
    assert all(a[k] == b[k] for k in KEYS)
    a, b = _run(mod, "exit_gap_settled", seed, alpha=0.0), _run(mod, "exit_gap", seed)
    assert all(a[k] == b[k] for k in KEYS)


@pytest.mark.parametrize("seed", range(6))
def test_pruning_without_exit_is_lossless(seed):
    mod = _load()
    base = _run(mod, "B4", seed)
    for arm, kw in (("gap", {}), ("gap", {"tau0": 1.0}), ("gap_settled", {"alpha": 4.0}), ("trace", {})):
        run = _run(mod, arm, seed, **kw)
        assert run["tokens"] == base["tokens"], arm
        assert run["halts"] == base["halts"], arm
    assert _run(mod, "trace", seed)["steps"] == base["steps"]


@pytest.mark.parametrize("seed", range(6))
def test_gate_only_removes_switches(seed):
    mod = _load()
    fixed = _run(mod, "gap", seed)
    gated = _run(mod, "gap_settled", seed, alpha=8.0)
    assert gated["switches"] <= fixed["switches"]
    assert fixed["switches"] > 0 and fixed["harmful_switches"] <= fixed["switches"]
    assert fixed["prunes"] >= fixed["switches"]


@pytest.mark.parametrize("seed", range(6))
def test_offline_simulation_matches_the_scheduler(seed, tmp_path):
    """The Stage 0b simulator, fed the trace, must count the switches the engine arm makes."""
    mod, cal = _load(), _load_calibrate()
    trace = _run(mod, "trace", seed, tokens=200)
    path = tmp_path / "trace.jsonl"
    path.write_text(json.dumps({"arm": "trace", "stats": {"lanes": trace["lanes"]}}) + "\n")
    trajs = list(cal.trajectories(str(path)))
    assert len(trajs) == len(trace["tokens"]) - 1
    for arm, kw, fires in (
        ("gap", {}, lambda gap, delta: gap >= 0.125),
        ("gap", {"tau0": 1.0}, lambda gap, delta: gap >= 1.0),
        ("gap_settled", {"alpha": 4.0}, lambda gap, delta: gap >= 0.125 * (1 + 4.0 * delta)),
    ):
        run = _run(mod, arm, seed, tokens=200, **kw)
        # The last token has no child to prune, so the simulator may count one token more.
        sim = cal.summarise(trajs[:-1], fires)
        assert sim["switches"] == run["switches"], arm
        assert sim["harmful"] == run["harmful_switches"], arm
