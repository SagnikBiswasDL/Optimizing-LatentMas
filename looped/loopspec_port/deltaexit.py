"""DeltaExit on LoopSpec's engine: per-token early exit, delta pruning and re-draft.

This module adds a second scheduler beside pipeline.continue_pipelined. It keeps
LoopSpec's execution engine unchanged (role CUDA graphs, state banks, branch-local
KV timelines) and changes only which lanes run and when a token commits:

* a lane halts at the first loop (two or later) whose cross-loop KV delta is
  below epsilon, and commits its readout at that loop;
* the halted token's K/V is carried into every deeper loop's timeline by
  writing its existing KV slot ID into that timeline's request mapping
  (an alias: no K/V bytes are copied and no new slot is allocated);
* a child branch is verified against the parent's halt-depth readout;
* optionally the child is pruned early and re-drafted from the parent's
  current loop. The trigger is the parent's delta, the parent's own readout,
  or the logit gap between the parent's current argmax and the draft
  (LoopCache's rule), optionally with a threshold that grows with the delta.

run_schedule is the scheduler used for the offline reference study
(looped/deltaexit_pipeline.py in the research repo), with three hooks added
for the engine: cells.commit, cells.end_step/finish, and on_commit.
"""

from __future__ import annotations

import heapq
import random
import time
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import triton
import triton.language as tl

from .request import RecurrentRequest


PRUNE_RULES = ("none", "delta", "readout", "delta_readout", "gap", "gap_settled")
GAP_RULES = ("gap", "gap_settled")


@dataclass(frozen=True)
class ExitConfig:
    depth: int = 4
    epsilon: float = 0.0
    pipeline: bool = True
    draft_depth: int = 1
    prune: str = "none"
    tau: float = float("inf")
    redraft: bool = False
    # Control: ignore the delta and halt after the third loop with this probability.
    random_halt: float = 0.0
    # Gap rules: prune when the parent's argmax s differs from the draft x and
    # z(s) - z(x) >= tau0 ("gap"), or >= tau0 * (1 + alpha * delta) ("gap_settled").
    tau0: float = 0.125
    alpha: float = 0.0
    # Log, for every lane and loop, the gap from the argmax to each earlier loop's argmax.
    trace: bool = False

    def __post_init__(self) -> None:
        if self.depth < 1:
            raise ValueError("depth must be positive")
        if self.prune not in PRUNE_RULES:
            raise ValueError(f"unknown prune rule {self.prune}")
        if self.pipeline and not 1 <= self.draft_depth < max(self.depth, 2):
            raise ValueError(f"draft_depth {self.draft_depth} is outside 1..{self.depth - 1}")
        if self.prune in ("delta", "delta_readout") and not self.tau >= self.epsilon:
            raise ValueError("tau must be at least epsilon")
        if self.redraft and self.prune == "none":
            raise ValueError("a re-draft needs a prune rule")
        if self.tau0 < 0 or self.alpha < 0:
            raise ValueError("tau0 and alpha must not be negative")
        if self.trace and (self.prune != "none" or self.epsilon > 0 or not self.pipeline):
            raise ValueError("the trace needs the plain pipeline: no exit and no prune")


ARMS: dict[str, dict[str, Any]] = {
    "B1": {"pipeline": False, "epsilon": 0.0},
    "B4": {"pipeline": True, "epsilon": 0.0},
    "B5": {"pipeline": False},
    "B9": {"pipeline": True},
    "B10": {"pipeline": True, "prune": "delta"},
    "B11": {"pipeline": True, "prune": "delta", "redraft": True},
    "readout": {"pipeline": True, "prune": "readout", "redraft": True},
    "delta_readout": {"pipeline": True, "prune": "delta_readout", "redraft": True},
    # Readout pruning without any exit: LoopSpec plus an every-loop parent check.
    "readout_noexit": {"pipeline": True, "epsilon": 0.0, "prune": "readout", "redraft": True},
    # The delta rule on the draft without any exit: every token runs every loop.
    "delta_noexit": {"pipeline": True, "epsilon": 0.0, "prune": "delta", "redraft": True},
    # Control for the exit rule: halt depth drawn at random, independent of the delta.
    "random": {"pipeline": True, "epsilon": 0.5},
    # LoopCache's fixed-threshold gap rule on the pipeline, without and with the exit.
    "gap": {"pipeline": True, "epsilon": 0.0, "prune": "gap", "redraft": True},
    "exit_gap": {"pipeline": True, "prune": "gap", "redraft": True},
    # The gap rule with a threshold that grows with the parent's KV delta.
    "gap_settled": {"pipeline": True, "epsilon": 0.0, "prune": "gap_settled", "redraft": True},
    "exit_gap_settled": {"pipeline": True, "prune": "gap_settled", "redraft": True},
    # The plain pipeline with every loop's readout, delta and gaps logged.
    "trace": {"pipeline": True, "epsilon": 0.0, "trace": True},
}


def arm_config(
    arm: str, *, epsilon: float, tau: float = float("inf"), depth: int = 4, random_halt: float = 0.0,
    tau0: float = 0.125, alpha: float = 0.0,
) -> ExitConfig:
    spec = dict(ARMS[arm])
    spec.setdefault("epsilon", epsilon)
    if spec.get("prune") in ("delta", "delta_readout"):
        spec["tau"] = tau
    if spec.get("prune") in GAP_RULES:
        spec["tau0"] = tau0
    if spec.get("prune") == "gap_settled":
        spec["alpha"] = alpha
    if arm == "random":
        if not 0.0 < random_halt <= 1.0:
            raise ValueError("the random arm needs a halt probability in (0, 1]")
        spec["random_halt"] = random_halt
    return ExitConfig(depth=depth, **spec)


def config_from_control(control: dict[str, Any], *, depth: int) -> ExitConfig:
    """Build the arm named by one experiment control record (see the server hook)."""
    return arm_config(
        control["arm"],
        epsilon=float(control.get("epsilon", 0.0)),
        tau=float(control.get("tau", "inf")),
        depth=depth,
        random_halt=float(control.get("random_halt", 0.0)),
        tau0=float(control.get("tau0", 0.125)),
        alpha=float(control.get("alpha", 0.0)),
    )


@dataclass
class Lane:
    """One input token. ordinal k means it reads completion token k and predicts k + 1."""

    ordinal: int
    token: int
    kind: str  # first | draft | redraft | restart
    born_step: int
    origin_loop: int = 0  # parent loops done when this token was read
    parent: "Lane | None" = None
    loops: int = 0
    halted: bool = False
    readouts: list[int] = field(default_factory=list)
    deltas: list[float] = field(default_factory=list)
    # Last loop's logit gaps, argmax minus each probed token (see EngineCells.probes).
    gaps: tuple[float, ...] = ()
    gap_log: list[list[float]] = field(default_factory=list)
    # (loop, replaced draft token) for every prune this lane fired on its child.
    switches: list[tuple[int, int]] = field(default_factory=list)
    child: "Lane | None" = None
    spawned: list["Lane"] = field(default_factory=list)
    outcome: str | None = None  # accepted | rejected | pruned | tail
    pruned_at: int | None = None
    # Engine fields, owned by EngineCells.
    branch: int = 0
    parent_branch: int | None = None
    state: int | None = None  # hidden-state bank row while the lane is running
    kv: list[int] = field(default_factory=list)  # KV slot written by each loop
    filled: int = 0  # deeper-loop timelines that already hold this position


def _subtree(lane: Lane | None) -> list[Lane]:
    out = []
    while lane is not None:
        out.append(lane)
        lane = lane.child
    return out


def run_schedule(
    first_token: int,
    max_new_tokens: int,
    cfg: ExitConfig,
    cells: Any,
    stop_ids: Sequence[int] = (),
    *,
    on_commit: Callable[[Sequence[int]], bool] | None = None,
    keep_lanes: bool = True,
) -> dict[str, Any]:
    """Decode greedily under cfg. Return the committed tokens and the work ledger.

    cells supplies spawn(lane), advance(lanes) -> [(readout, delta, gaps)], halt(lane),
    drop(lane), commit(lane), end_step(lanes) and finish(). delta is unused for a
    lane's first loop. gaps may be omitted; for a gap rule its first entry is the
    logit gap from the readout's argmax to the lane's current child token, and
    for the trace it holds the gap to each earlier loop's argmax.
    drop removes that lane and every later position.
    on_commit receives the committed completion and returns True to stop; without
    it, generation stops on a token in stop_ids.
    """
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    stop = set(int(t) for t in stop_ids)
    out = [int(first_token)]
    res: dict[str, Any] = {
        "tokens": out, "hit_eos": False, "steps": 0, "cells": 0,
        "committed_cells": 0, "waste_pruned": 0, "waste_rejected": 0, "waste_tail": 0,
        "lanes": [], "widths": {}, "halts": [],
        "drafts": 0, "draft_accepted": 0, "draft_rejected": 0, "draft_pruned": 0,
        "redrafts": 0, "redraft_accepted": 0, "redraft_rejected": 0, "redraft_pruned": 0,
        "restarts": 0, "prunes": 0, "prune_right": 0, "prune_wrong": 0,
        "switches": 0, "harmful_switches": 0, "blocked_switches": 0,
    }

    def spawn(parent: Lane | None, token: int, kind: str, step: int) -> Lane:
        lane = Lane(
            ordinal=0 if parent is None else parent.ordinal + 1, token=int(token), kind=kind,
            born_step=step, origin_loop=0 if parent is None else parent.loops, parent=parent,
        )
        if parent is not None:
            parent.child = lane
            parent.spawned.append(lane)
        cells.spawn(lane)
        return lane

    def drop(parent: Lane, outcome: str, bucket: str) -> None:
        child = parent.child
        if child is None:
            return
        res[bucket] += sum(lane.loops for lane in _subtree(child))
        child.outcome = outcome
        cells.drop(child)
        parent.child = None

    def wants_child(lane: Lane) -> bool:
        # The child reads token ordinal + 1 and predicts ordinal + 2.
        return lane.ordinal + 2 < max_new_tokens

    root = spawn(None, first_token, "first", 0)
    step = 0
    done = False
    while not done:
        running = [lane for lane in _subtree(root) if not lane.halted]
        if not running:
            raise RuntimeError("pipeline drained before generation completed")
        step += 1
        results = cells.advance(running)
        if len(results) != len(running):
            raise ValueError("cells must return one result per lane")
        res["cells"] += len(running)
        res["widths"][len(running)] = res["widths"].get(len(running), 0) + 1
        ran = set()
        for lane, (readout, delta, *rest) in zip(running, results):
            lane.loops += 1
            lane.readouts.append(int(readout))
            lane.gaps = tuple(rest[0]) if rest else ()
            if cfg.trace:
                lane.gap_log.append([float(x) for x in lane.gaps])
            if lane.loops >= 2:
                lane.deltas.append(float(delta))
                if float(delta) < cfg.epsilon:
                    lane.halted = True
            if lane.loops >= cfg.depth:
                lane.halted = True
            if lane.halted:
                cells.halt(lane)
            ran.add(id(lane))

        # Draft, prune and re-draft, walking from the oldest lane to the newest.
        lane = root
        while lane is not None:
            if id(lane) in ran and not lane.halted:
                child = lane.child
                if child is None:
                    if cfg.pipeline and lane.loops == cfg.draft_depth and wants_child(lane) \
                            and lane.readouts[-1] not in stop:
                        spawn(lane, lane.readouts[-1], "draft", step)
                elif lane.loops > child.origin_loop:
                    fire = False
                    if cfg.prune == "delta":
                        fire = lane.deltas[-1] > cfg.tau
                    elif cfg.prune == "readout":
                        fire = lane.readouts[-1] != child.token
                    elif cfg.prune == "delta_readout":
                        fire = lane.deltas[-1] > cfg.tau and lane.readouts[-1] != child.token
                    elif cfg.prune in GAP_RULES and lane.readouts[-1] != child.token:
                        need = cfg.tau0
                        if cfg.prune == "gap_settled":
                            need = cfg.tau0 * (1.0 + cfg.alpha * lane.deltas[-1])
                        fire = lane.gaps[0] >= need
                        if not fire:
                            res["blocked_switches"] += 1
                    if fire:
                        lane.switches.append((lane.loops, child.token))
                        child.pruned_at = lane.loops
                        drop(lane, "pruned", "waste_pruned")
                        res["prunes"] += 1
                        if cfg.redraft and lane.readouts[-1] not in stop:
                            spawn(lane, lane.readouts[-1], "redraft", step)
            lane = lane.child

        # Commit every halted lane at the front of the chain.
        while root.halted:
            nxt = root.readouts[-1]
            out.append(nxt)
            res["committed_cells"] += root.loops
            res["halts"].append(root.loops)
            for kid in root.spawned:
                if kid.outcome == "pruned":
                    res["prune_right" if kid.token != nxt else "prune_wrong"] += 1
            # A switch is harmful when the replaced draft is the argmax again at a later loop.
            for loop, old in root.switches:
                res["switches"] += 1
                res["harmful_switches"] += old in root.readouts[loop:]
            child = root.child
            accepted = child is not None and child.token == nxt
            if child is not None and not accepted:
                drop(root, "rejected", "waste_rejected")
            for kid in root.spawned:
                if kid.kind in ("draft", "redraft"):
                    res["drafts" if kid.kind == "draft" else "redrafts"] += 1
                    if kid is child and accepted:
                        kid.outcome = "accepted"
                    key = f"{kid.kind}_{kid.outcome or 'tail'}"
                    res[key] = res.get(key, 0) + 1
            if keep_lanes:
                res["lanes"].append({
                    "ordinal": root.ordinal, "token": root.token, "kind": root.kind,
                    "halt": root.loops, "readouts": list(root.readouts), "deltas": list(root.deltas),
                })
                if cfg.trace:
                    res["lanes"][-1]["gaps"] = root.gap_log
            cells.commit(root)
            stopped = on_commit(out) if on_commit is not None else nxt in stop
            if stopped or len(out) >= max_new_tokens:
                res["hit_eos"] = bool(stopped) and len(out) < max_new_tokens
                drop(root, "tail", "waste_tail")
                done = True
                break
            if accepted:
                root = child
                root.parent = None
            else:
                res["restarts"] += 1
                root = spawn(root, nxt, "restart", step)
                root.parent.child = None
                root.parent = None

        if done:
            cells.finish()
        else:
            cells.end_step(_subtree(root))

    res["steps"] = step
    res["wasted_cells"] = res["cells"] - res["committed_cells"]
    return res


# ------------------------------------------------------------------ KV delta


@triton.jit
def _kv_delta_kernel(
    data_ptrs,
    slots,
    out,
    rows: tl.constexpr,
    width: tl.constexpr,
    BLOCK: tl.constexpr,
    BF16: tl.constexpr,
):
    """One program per (K or V layer buffer, lane): ||cur - prev||^2 / ||prev||^2.

    data_ptrs holds each buffer's base address; slots is int64 [2 * rows], the
    current-loop KV slot of each lane followed by its previous-loop slot.
    width is the number of elements one slot holds in one buffer.
    """
    bid = tl.program_id(0)
    row = tl.program_id(1)
    cur = tl.load(slots + row)
    prev = tl.load(slots + rows + row)
    offs = tl.arange(0, BLOCK)
    mask = offs < width
    base = tl.load(data_ptrs + bid)
    if BF16:
        # bfloat16 is the upper half of a float32: widen the bits, then reinterpret.
        ptr = tl.cast(base, tl.pointer_type(tl.uint16))
        a = tl.load(ptr + cur * width + offs, mask=mask, other=0)
        b = tl.load(ptr + prev * width + offs, mask=mask, other=0)
        a = (a.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        b = (b.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    else:
        ptr = tl.cast(base, tl.pointer_type(tl.float32))
        a = tl.load(ptr + cur * width + offs, mask=mask, other=0.0)
        b = tl.load(ptr + prev * width + offs, mask=mask, other=0.0)
    d = a - b
    num = tl.sum(d * d, axis=0)
    den = tl.sum(b * b, axis=0)
    tl.store(out + bid * rows + row, num / tl.maximum(den, 1e-12))


PROBES = 3  # most tokens whose logit is read per lane and loop (depth - 1 for the trace)


class _DeltaKit:
    """Per-runner buffers for the delta kernel and the one-sync-per-step readback."""

    def __init__(self, runner: Any, rows: int) -> None:
        pool = runner.token_to_kv_pool
        k0 = pool.k_buffer[0]
        if k0.ndim != 3:
            raise RuntimeError(f"unsupported KV layout {tuple(k0.shape)}")
        if any(tuple(x.shape) != tuple(k0.shape) or x.dtype != k0.dtype for x in pool.k_buffer + pool.v_buffer):
            raise RuntimeError("K and V buffers must share one shape and dtype")
        if k0.dtype not in (torch.bfloat16, torch.float32):
            raise RuntimeError(f"unsupported KV dtype {k0.dtype}")
        self.pool = pool
        self.rows = rows
        self.bf16 = k0.dtype == torch.bfloat16
        self.width = int(k0.shape[1] * k0.shape[2])
        self.block = triton.next_power_of_2(self.width)
        self.buffers = len(pool.k_buffer) + len(pool.v_buffer)
        device = k0.device
        self.data_ptrs = torch.tensor(
            [x.data_ptr() for x in pool.k_buffer + pool.v_buffer], dtype=torch.uint64, device=device,
        )
        self.slots_host = torch.zeros(2 * rows, dtype=torch.int64, pin_memory=True)
        self.slots_numpy = self.slots_host.numpy()
        self.slots = torch.zeros(2 * rows, dtype=torch.int64, device=device)
        self.ratios = torch.zeros(self.buffers * rows, dtype=torch.float32, device=device)
        # One readback per step: argmax and delta per lane, plus up to PROBES gaps per lane.
        self.read_host = torch.zeros((2 + PROBES) * rows, dtype=torch.float32, pin_memory=True)
        self.probe_host = torch.zeros(PROBES * rows, dtype=torch.int64, pin_memory=True)
        self.probe_numpy = self.probe_host.numpy()
        self.probe = torch.zeros(PROBES * rows, dtype=torch.int64, device=device)
        self.ready = torch.cuda.Event()

    def launch(self, cur: Sequence[int], prev: Sequence[int]) -> torch.Tensor:
        """Queue the delta of each lane; return CUDA float32 [rows] (unused rows are 0)."""
        rows = self.rows
        n = len(cur)
        self.slots_numpy[:n] = cur
        self.slots_numpy[n:rows] = 0
        self.slots_numpy[rows:rows + n] = prev
        self.slots_numpy[rows + n:] = 0
        self.slots.copy_(self.slots_host, non_blocking=True)
        _kv_delta_kernel[(self.buffers, rows)](
            self.data_ptrs, self.slots, self.ratios, rows, self.width, self.block, self.bf16,
        )
        return self.ratios.view(self.buffers, rows).mean(0)

    def reference(self, cur: Sequence[int], prev: Sequence[int]) -> torch.Tensor:
        """The same quantity with plain torch indexing (slow; for checks only)."""
        a = torch.as_tensor(cur, device=self.slots.device)
        b = torch.as_tensor(prev, device=self.slots.device)
        ratios = []
        for buf in self.pool.k_buffer + self.pool.v_buffer:
            x, y = buf[a].float().flatten(1), buf[b].float().flatten(1)
            ratios.append((x - y).square().sum(1) / y.square().sum(1).clamp_min(1e-12))
        return torch.stack(ratios).mean(0)


def _delta_kit(runner: Any, rows: int) -> _DeltaKit:
    kit = getattr(runner, "_deltaexit_kit", None)
    if kit is None or kit.rows != rows:
        kit = _DeltaKit(runner, rows)
        runner._deltaexit_kit = kit
    return kit


# ------------------------------------------------------------------ engine cells


class EngineCells:
    """Run schedule cells on LoopSpec's request runtime (one loop of one token each)."""

    def __init__(self, runner: Any, request: RecurrentRequest, cfg: ExitConfig, *, check: bool = False) -> None:
        schedule = runner.pipeline_schedule
        if schedule.step_size != 1 or schedule.second_step is not None:
            raise ValueError("DeltaExit needs the single-proposal schedule with K = 1")
        if cfg.depth != schedule.stages:
            raise ValueError("exit depth must equal the model's recurrence count")
        if request.has_pre_attention or request.has_post_attention:
            raise ValueError("DeltaExit currently needs attention-free pre and post roles")
        self.runner = runner
        self.request = request
        self.branches = request.branch_manager
        self.cfg = cfg
        self.depth = cfg.depth
        self.rows = schedule.max_rows
        self.check = check
        self.mapping = runner.req_to_token_pool.req_to_token
        self.prompt_len = len(request.prompt_ids)
        self.next_branch = 1
        self.free_states = list(range(self.rows))
        self.pending: list[Lane] = []
        # Every loop needs a readout when a lane can halt there or a prune rule reads it.
        self.need_delta = (
            (cfg.epsilon > 0 and cfg.random_halt == 0)
            or cfg.prune in ("delta", "delta_readout", "gap_settled") or cfg.trace
        )
        # The random control draws one number per token position, seeded by the prompt,
        # so its halt depths do not depend on how lanes happen to be scheduled.
        self.random_seed = zlib.crc32(repr(list(request.prompt_ids)).encode())
        # A re-draft reads the parent's current token, so it needs every loop's readout too.
        self.post_all = cfg.epsilon > 0 or cfg.prune in ("readout", "delta_readout") or cfg.redraft or cfg.trace
        # Tokens whose logit is read next to the argmax: the child's token for a gap rule,
        # every earlier loop's argmax for the trace.
        self.probe_width = (cfg.depth - 1) if cfg.trace else (1 if cfg.prune in GAP_RULES else 0)
        if self.probe_width > PROBES:
            raise ValueError("the trace supports at most PROBES + 1 loops")
        self.logit_dtype: str | None = None
        self.gap_check_failures = 0
        self.kit = _delta_kit(runner, self.rows)
        self.aliases = 0
        self.max_check_error = 0.0

    def spawn(self, lane: Lane) -> None:
        if lane.parent is None:
            lane.branch, lane.parent_branch = 0, None
        else:
            lane.branch, lane.parent_branch = self.next_branch, lane.parent.branch
            self.next_branch += 1

    def probes(self, lane: Lane) -> list[int]:
        """Token IDs whose logit gap to the argmax this lane reports for its next loop."""
        if self.cfg.trace:
            return list(lane.readouts)
        return [lane.child.token] if lane.child is not None else []

    def _alias(self, lane: Lane, stage: int) -> None:
        """Make loop `stage`'s timeline hold this token's halt-loop K/V (mapping write only)."""
        cursor = self.branches.get_or_create_cursors("core", [stage], [lane.branch], [lane.parent_branch])[0]
        length = cursor.seq_len
        if length != self.prompt_len + lane.ordinal:
            raise RuntimeError("copy-forward reached a timeline at the wrong position")
        row = cursor.req_pool_idx
        if cursor.pending_parent_req_pool_idx is not None:
            self.mapping[row, :length] = self.mapping[cursor.pending_parent_req_pool_idx, :length]
            cursor.pending_parent_req_pool_idx = None
        self.mapping[row, length] = lane.kv[-1]
        cursor.seq_len = length + 1
        self.aliases += 1

    def _settle(self) -> None:
        """Carry halted tokens into deeper loops as far as the token before them reaches."""
        if not self.pending:
            return
        self.pending.sort(key=lambda lane: lane.ordinal)
        keep = []
        for lane in self.pending:
            limit = self.depth if lane.parent is None else min(self.depth, lane.parent.filled)
            while lane.filled < limit:
                self._alias(lane, lane.filled)
                lane.filled += 1
            if lane.filled < self.depth:
                keep.append(lane)
        self.pending = keep

    def advance(self, lanes: Sequence[Lane]) -> list[tuple[int, float]]:
        request = self.request
        request.begin_decode_cycle()
        self._settle()
        n = len(lanes)
        for lane in lanes:
            if lane.parent is not None and lane.parent.filled <= lane.loops:
                raise RuntimeError("a lane ran a loop its predecessor has not reached")
            if lane.state is None:
                lane.state = heapq.heappop(self.free_states)
        new = [lane for lane in lanes if lane.loops == 0]
        if new:
            request.pre_batch(
                [lane.token for lane in new],
                [lane.ordinal + 1 for lane in new],
                [lane.branch for lane in new],
                [lane.parent_branch for lane in new],
                state_output_slots=[lane.state for lane in new],
            )
        stages = [lane.loops for lane in lanes]
        tokens = [lane.token for lane in lanes]
        branch_ids = [lane.branch for lane in lanes]
        parent_ids = [lane.parent_branch for lane in lanes]
        states = [lane.state for lane in lanes]
        cursors = self.branches.get_or_create_cursors("core", stages, branch_ids, parent_ids)
        for lane, cursor in zip(lanes, cursors):
            if cursor.seq_len != self.prompt_len + lane.ordinal:
                raise RuntimeError("a lane reached a timeline at the wrong position")
        _, forward_batch = request._decode(
            cursors, tokens, "recurrent", state_input_slots=states, state_output_slots=states,
        )
        for lane, cursor in zip(lanes, cursors):
            lane.kv.append(cursor.owned_kv_slots[-1])
            lane.filled = lane.loops + 1

        if self.post_all:
            post_rows = list(range(n))
        else:
            post_rows = [
                row for row, stage in enumerate(stages)
                if stage + 1 == self.depth or (self.cfg.pipeline and stage + 1 == self.cfg.draft_depth)
            ]
        parts = []
        if post_rows:
            logits = request.post(
                forward_batch,
                post_rows,
                [stages[row] for row in post_rows],
                [branch_ids[row] for row in post_rows],
                [parent_ids[row] for row in post_rows],
                state_slots=states,
            ).next_token_logits
            choice = torch.argmax(logits, dim=-1)
            parts.append(choice.to(torch.float32))
            width = self.probe_width
            if width:
                kit = self.kit
                probed = [self.probes(lanes[row]) for row in post_rows]
                kit.probe_numpy[:len(post_rows) * width] = 0
                for index, ids in enumerate(probed):
                    kit.probe_numpy[index * width:index * width + len(ids)] = ids
                kit.probe.copy_(kit.probe_host, non_blocking=True)
                # The same argmax as every other arm, so a tie reads as a gap of exactly 0.
                top = logits.gather(1, choice.unsqueeze(1)).to(torch.float32)
                picked = logits.gather(1, kit.probe[:len(post_rows) * width].view(len(post_rows), width))
                parts.append((top - picked.to(torch.float32)).reshape(-1))
                self.logit_dtype = str(logits.dtype)
        use_delta = self.need_delta and any(stage > 0 for stage in stages)
        if use_delta:
            cur = [lane.kv[-1] for lane in lanes]
            prev = [lane.kv[-2] if len(lane.kv) > 1 else lane.kv[-1] for lane in lanes]
            delta = self.kit.launch(cur, prev)
            parts.append(delta[:n])
            if self.check:
                error = (delta[:n] - self.kit.reference(cur, prev)).abs().max().item()
                self.max_check_error = max(self.max_check_error, error)

        readouts = [-1] * n
        deltas = [float("nan")] * n
        gaps: list[tuple[float, ...]] = [()] * n
        if parts:
            packed = torch.cat(parts)
            count = packed.shape[0]
            kit = self.kit
            kit.read_host[:count].copy_(packed, non_blocking=True)
            kit.ready.record()
            kit.ready.synchronize()
            values = kit.read_host[:count].tolist()
            posted = len(post_rows)
            for row, value in zip(post_rows, values):
                readouts[row] = int(value)
            width = self.probe_width if posted else 0
            for index, row in enumerate(post_rows if width else ()):
                start = posted + index * width
                ids = probed[index]
                gaps[row] = tuple(values[start:start + len(ids)])
                if self.check:
                    # The argmax's own gap is exactly 0, and no token beats the argmax.
                    for token, gap in zip(ids, gaps[row]):
                        if gap < 0 or (token == readouts[row] and gap != 0):
                            self.gap_check_failures += 1
            if use_delta:
                deltas = values[posted * (1 + width):]
        if self.cfg.random_halt > 0:
            deltas = [
                0.0 if stage == 2 and random.Random(self.random_seed * 1000003 + lane.ordinal).random()
                < self.cfg.random_halt else float("inf")
                for lane, stage in zip(lanes, stages)
            ]
        return list(zip(readouts, deltas, gaps))

    def halt(self, lane: Lane) -> None:
        heapq.heappush(self.free_states, lane.state)
        lane.state = None
        if lane.filled < self.depth:
            self.pending.append(lane)

    def drop(self, lane: Lane) -> None:
        gone = _subtree(lane)
        for item in gone:
            if item.state is not None:
                heapq.heappush(self.free_states, item.state)
                item.state = None
        ids = {id(item) for item in gone}
        self.pending = [item for item in self.pending if id(item) not in ids]

    def commit(self, lane: Lane) -> None:
        # The token before a committed token is committed too, so nothing can block this.
        while lane.filled < self.depth:
            self._alias(lane, lane.filled)
            lane.filled += 1
        self.pending = [item for item in self.pending if item is not lane]

    def end_step(self, lanes: Sequence[Lane]) -> None:
        self.request.retain_branches(lanes)

    def finish(self) -> None:
        self.request.retain_branches(())


@torch.inference_mode()
def generate_deltaexit(
    runner: Any,
    prompt_ids: Sequence[int],
    max_new_tokens: int,
    cfg: ExitConfig,
    *,
    should_stop: Callable[[Sequence[int]], bool],
    stop_ids: Sequence[int] = (),
    keep_lanes: bool = False,
    check: bool = False,
) -> tuple[list[int], dict[str, Any]]:
    """Greedy batch-one decode of one prompt under cfg on LoopSpec's engine.

    Prompt tokens run every loop in the usual eager prefill. Return the committed
    completion IDs and the work ledger; decode_started_at marks the host time
    after the first completion token, as in generate_loopspec.
    """
    decode_started_at: float | None = None

    def timed_should_stop(output_ids: Sequence[int]) -> bool:
        nonlocal decode_started_at
        stopped = should_stop(output_ids)
        if decode_started_at is None:
            decode_started_at = time.perf_counter()
        return stopped

    request = RecurrentRequest(runner, prompt_ids, max_new_tokens)
    first_token = int(torch.argmax(request.prefill()[-1]).item())
    torch.cuda.synchronize(runner.device)

    stats: dict[str, Any]
    if timed_should_stop([first_token]) or max_new_tokens == 1:
        request.finish_without_pipeline()
        output = [first_token]
        stats = {"steps": 0, "cells": 0}
    else:
        cells = EngineCells(runner, request, cfg, check=check)
        stats = run_schedule(
            first_token, max_new_tokens, cfg, cells, stop_ids,
            on_commit=timed_should_stop, keep_lanes=keep_lanes,
        )
        output = stats.pop("tokens")
        stats["aliases"] = cells.aliases
        if check:
            stats["max_delta_check_error"] = cells.max_check_error
            stats["gap_check_failures"] = cells.gap_check_failures
        if cells.logit_dtype is not None:
            stats["logit_dtype"] = cells.logit_dtype
        if not keep_lanes:
            stats.pop("lanes")
    torch.cuda.synchronize(runner.device)
    stats["decode_tokens"] = max(len(output) - 1, 0)
    if decode_started_at is not None:
        stats["decode_started_at"] = decode_started_at
    return output, stats
