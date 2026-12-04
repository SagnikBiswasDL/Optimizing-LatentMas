"""DeltaExit on the LoopSpec pipeline, driven by scripted cells instead of Ouro."""
import random

import pytest
import torch

import looped.delta_exit as de
from looped.deltaexit_pipeline import (
    ExitConfig,
    OuroCells,
    arm_config,
    replay,
    run_schedule,
)

EPS, TAU = 0.1, 0.5
MID = 0.3


class Scripted:
    """``script[ordinal] = (token, readouts, deltas)``. Any other token is a wrong branch."""

    def __init__(self, script, wrong_delta=MID):
        self.script = script
        self.wrong_delta = wrong_delta
        self.dropped = []

    def spawn(self, lane):
        row = self.script.get(lane.ordinal)
        lane.on_path = row is not None and row[0] == lane.token and (lane.parent is None or lane.parent.on_path)

    def advance(self, lanes):
        loops = [lane.loops for lane in lanes]
        assert len(loops) == len(set(loops)), f"two lanes on the same loop: {loops}"
        out = []
        for lane in lanes:
            k = lane.loops
            if lane.on_path:
                _, readouts, deltas = self.script[lane.ordinal]
                out.append((readouts[k], None if k == 0 else deltas[k - 1]))
            else:
                out.append((-1 - lane.ordinal, None if k == 0 else self.wrong_delta))
        return out

    def halt(self, lane):
        pass

    def drop(self, lane):
        self.dropped.append((lane.ordinal, lane.token))


def _figure_script(first_draft_right=False):
    # Halt depths 2/4/3/2, the grid shared by Figures 5 and 6 of the proposal.
    return {
        0: (10, [11, 11, 11, 11], [0.05, 0.05, 0.05]),
        1: (11, [12 if first_draft_right else 99, 12, 12, 12], [0.9, 0.3, 0.2]),
        2: (12, [13, 13, 13, 13], [0.3, 0.05, 0.05]),
        3: (13, [14, 14, 14, 14], [0.05, 0.05, 0.05]),
    }


def _run(script, cfg, n=5, log=True):
    return run_schedule(script[0][0], n, cfg, Scripted(script), log=log)


def test_figure_5_token_major_exit():
    out = _run(_figure_script(), arm_config("B5", epsilon=EPS))
    assert out["tokens"] == [10, 11, 12, 13, 14]
    assert out["halts"] == [2, 4, 3, 2]
    assert (out["steps"], out["cells"], out["wasted_cells"]) == (11, 11, 0)


def test_figure_6_exit_prune_redraft():
    out = _run(_figure_script(), arm_config("B11", epsilon=EPS, tau=TAU))
    assert out["tokens"] == [10, 11, 12, 13, 14]
    assert out["halts"] == [2, 4, 3, 2]
    assert (out["steps"], out["cells"], out["wasted_cells"]) == (6, 12, 1)
    assert out["waste_pruned"] == 1 and out["waste_rejected"] == 0
    assert (out["prunes"], out["prune_right"], out["prune_wrong"]) == (1, 1, 0)
    assert (out["redrafts"], out["redraft_accepted"]) == (1, 1)
    grid = [[(o, loop, mark) for o, loop, _, mark in row] for row in out["schedule"]]
    assert grid == [
        [(0, 0, "run")],
        [(0, 1, "halt"), (1, 0, "run")],
        [(1, 1, "run"), (2, 0, "run"), (2, 0, "pruned")],
        [(1, 2, "run"), (2, 0, "run")],
        [(1, 3, "halt"), (2, 1, "run"), (3, 0, "run")],
        [(2, 2, "halt"), (3, 1, "halt")],
    ]


def test_prune_without_redraft_waits_for_the_parent():
    out = _run(_figure_script(), arm_config("B10", epsilon=EPS, tau=TAU))
    assert out["tokens"] == [10, 11, 12, 13, 14]
    assert (out["steps"], out["cells"], out["wasted_cells"]) == (8, 12, 1)
    assert out["restarts"] == 1


def test_exit_without_pruning_runs_the_stale_branch_to_verification():
    out = _run(_figure_script(), arm_config("B9", epsilon=EPS))
    assert out["tokens"] == [10, 11, 12, 13, 14]
    assert out["halts"] == [2, 4, 3, 2]
    # The wrong token 2 runs three loops and its own child two before token 1 halts.
    assert (out["steps"], out["cells"], out["wasted_cells"]) == (8, 16, 5)
    assert out["waste_rejected"] == 5


def test_a_prune_of_a_good_draft_is_counted_as_wrong():
    out = _run(_figure_script(first_draft_right=True), arm_config("B11", epsilon=EPS, tau=TAU))
    assert out["tokens"] == [10, 11, 12, 13, 14]
    assert (out["prunes"], out["prune_right"], out["prune_wrong"]) == (1, 0, 1)
    assert out["steps"] == 6
    # Reading the parent's token before pruning keeps the good draft.
    kept = _run(_figure_script(first_draft_right=True), arm_config("delta_readout", epsilon=EPS, tau=TAU))
    assert (kept["prunes"], kept["steps"], kept["wasted_cells"]) == (0, 5, 0)


def _fixed_script(n, depth, draft_depth, accept):
    script = {}
    for k in range(n):
        readouts = [20 + k + 1] * depth
        if not accept:
            for loop in range(draft_depth):
                readouts[loop] = 500 + k
        script[k] = (20 + k, readouts, [MID] * (depth - 1))
    return script


def test_figure_3_loopspec_all_accept():
    cfg = ExitConfig(depth=4, epsilon=0.0, pipeline=True, draft_depth=2)
    out = _run(_fixed_script(4, 4, 2, True), cfg)
    assert out["tokens"] == [20, 21, 22, 23, 24]
    assert (out["steps"], out["cells"], out["wasted_cells"]) == (10, 16, 0)


def test_figure_4_loopspec_no_acceptance():
    cfg = ExitConfig(depth=4, epsilon=0.0, pipeline=True, draft_depth=2)
    out = _run(_fixed_script(4, 4, 2, False), cfg)
    assert out["tokens"] == [20, 21, 22, 23, 24]
    assert (out["steps"], out["cells"], out["wasted_cells"]) == (16, 22, 6)


def test_stop_token_ends_generation_and_drops_the_tail():
    script = _figure_script()
    cells = Scripted(script)
    out = run_schedule(10, 50, arm_config("B11", epsilon=EPS, tau=TAU), cells, stop_ids=[13])
    assert out["tokens"] == [10, 11, 12, 13]
    assert out["hit_eos"]


def _random_script(rng, n, depth):
    script = {}
    for k in range(n):
        final = 100 + k + 1
        halt = rng.randint(2, depth)
        deltas = []
        for loop in range(2, depth + 1):
            if loop < halt:
                deltas.append(rng.choice([0.15, 0.3, 0.7, 1.2]))
            elif loop == halt and halt < depth:
                deltas.append(0.01)
            else:
                deltas.append(rng.choice([0.15, 0.7]))
        readouts = [final if rng.random() < 0.7 else 900 + rng.randint(0, 3) for _ in range(depth)]
        readouts[halt - 1] = final
        script[k] = (100 + k, readouts, deltas)
    return script


@pytest.mark.parametrize("seed", range(40))
def test_every_arm_commits_what_token_major_commits(seed):
    rng = random.Random(seed)
    depth = rng.choice([3, 4, 6])
    n = rng.randint(2, 14)
    script = _random_script(rng, n, depth)
    base = run_schedule(100, n + 1, arm_config("B5", epsilon=EPS, depth=depth), Scripted(script))
    assert base["steps"] == sum(base["halts"]) == base["cells"]
    for arm in ("B9", "B10", "B11", "readout", "delta_readout"):
        cfg = arm_config(arm, epsilon=EPS, tau=TAU, depth=depth)
        out = run_schedule(100, n + 1, cfg, Scripted(script))
        assert out["tokens"] == base["tokens"], arm
        assert out["halts"] == base["halts"], arm
        assert out["committed_cells"] == base["cells"], arm
        assert out["steps"] <= base["steps"], arm
        assert out["cells"] == out["committed_cells"] + out["waste_pruned"] + out["waste_rejected"] + out["waste_tail"]
        assert out["prunes"] >= out["prune_right"] + out["prune_wrong"]
        # The same schedule replayed from the token-major trace gives the same ledger.
        again = replay(base, cfg)
        for key in ("tokens", "halts", "steps", "cells", "wasted_cells", "prunes", "prune_right", "restarts"):
            assert again[key] == out[key], (arm, key)


class _Runner:
    def __init__(self, layers):
        self.device = torch.device("cpu")
        self.L = layers
        self.stop_ids = []


class _Cache:
    def __init__(self, slots, prompt_len):
        self.key_cache = [torch.zeros(1, 1, prompt_len, 1) for _ in range(slots)]
        self.value_cache = [torch.zeros(1, 1, prompt_len, 1) for _ in range(slots)]

    def get_seq_length(self, layer_idx=0):
        return int(self.key_cache[layer_idx].shape[2])


def test_ouro_cells_keep_the_shared_cache_in_token_major_shape(monkeypatch):
    """Every loop slot ends with one entry per committed token, and a halted token's
    deeper slots hold its halt-loop value."""
    depth, layers, prompt_len = 4, 2, 3
    script = _figure_script()

    def value(token, loop):
        return float(token * 10 + loop)

    def open_token(runner, token_id, rope_pos):
        tok = de._PipeTok(token_id, torch.zeros(1, 1, 1))
        tok.rope_pos = int(rope_pos)
        return tok

    def advance(runner, toks, cache, pad_count=0):
        for tok in toks:
            loop = tok.ut_done
            assert cache.get_seq_length(loop * runner.L) == tok.pos_index, (tok.ordinal, loop)
            piece = torch.full((1, 1, 1, 1), value(tok.token_id, loop))
            for layer in range(runner.L):
                idx = loop * runner.L + layer
                cache.key_cache[idx] = torch.cat([cache.key_cache[idx], piece], dim=2)
                cache.value_cache[idx] = torch.cat([cache.value_cache[idx], piece], dim=2)
            row = script.get(tok.ordinal)
            good = row is not None and row[0] == tok.token_id
            tok.ut_done = loop + 1
            tok._script = (row[1][loop], None if loop == 0 else row[2][loop - 1]) if good else (-7, MID)

    monkeypatch.setattr(de, "_open_pipe_token", open_token)
    monkeypatch.setattr(de, "_advance_diagonal", advance)
    monkeypatch.setattr(de, "_delta_at", lambda cache, L, new, old, pos: None)
    monkeypatch.setattr(de, "_greedy", lambda logits: None)

    class Cells(OuroCells):
        def advance(self, lanes):
            super().advance(lanes)
            return [lane.handle._script for lane in lanes]

    for arm in ("B5", "B9", "B10", "B11"):
        cache = _Cache(depth * layers, prompt_len)
        cells = Cells(_Runner(layers), cache, 0, prompt_len, depth)
        out = run_schedule(10, 5, arm_config(arm, epsilon=EPS, tau=TAU), cells)
        assert out["halts"] == [2, 4, 3, 2], arm
        cells._settle()
        assert not cells.pending, arm
        for loop in range(depth):
            for layer in range(layers):
                got = cache.key_cache[loop * layers + layer][0, 0, prompt_len:, 0].tolist()
                want = [
                    value(token, min(loop, halt - 1))
                    for token, halt in zip([10, 11, 12, 13], out["halts"])
                ]
                assert got == want, (arm, loop, got, want)
