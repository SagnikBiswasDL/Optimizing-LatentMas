"""DeltaExit on a LoopSpec-style branch pipeline (Jiayi's proposal of 2026-11-30, Figure 6).

One scheduler, three ways to run a cell (one loop of one token):

* ``OuroCells`` runs the frozen model.
* ``TraceCells`` replays a saved token-major trace, so thresholds can be swept
  without the model.
* Tests script the cells directly.

The schedule follows LoopSpec's single-proposal pipeline (Cho et al., 2026):
a lane is one input token moving through the loops. After ``draft_depth`` loops
its readout spawns a child lane on the extended prefix, and the child runs one
loop per step beside it. LoopSpec verifies the child at full depth. Here a lane
halts at the first loop (two or later) where its own cross-loop KV delta is
below ``epsilon``, and the child is verified against that halt-depth readout.

Pruning uses the same delta. After the draft, each further parent loop whose
delta is above ``tau`` deletes the child branch at once. With ``redraft`` a new
child is read from the parent's current loop and starts on the next step.
Without it the next token waits for the parent to halt.

A lane's own loops never read anything from its children, and a child is always
at least one loop behind its parent, so each committed token sees exactly the
keys it would see in token-major order. The committed tokens and halt depths
are therefore the token-major exit's. Only steps and wasted cells change.

The arms of the proposal:

=====  ========  =======  ======  =======
arm    pipeline  epsilon  prune   redraft
=====  ========  =======  ======  =======
B1     no        0        none    no
B4     yes       0        none    no
B5     no        > 0      none    no
B9     yes       > 0      none    no
B10    yes       > 0      delta   no
B11    yes       > 0      delta   yes
=====  ========  =======  ======  =======

Two prune rules are controls, not part of the proposal. ``readout`` reads the
parent's LM head after every loop and prunes when its token differs from the
child's. ``delta_readout`` does that read only on loops the delta flags.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

PRUNE_RULES = ("none", "delta", "readout", "delta_readout")


@dataclass(frozen=True)
class ExitConfig:
    depth: int = 4
    epsilon: float = 0.0
    pipeline: bool = True
    draft_depth: int = 1
    prune: str = "none"
    tau: float = float("inf")
    redraft: bool = False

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


ARMS: Dict[str, Dict[str, Any]] = {
    "B1": {"pipeline": False, "epsilon": 0.0},
    "B4": {"pipeline": True, "epsilon": 0.0},
    "B5": {"pipeline": False},
    "B9": {"pipeline": True},
    "B10": {"pipeline": True, "prune": "delta"},
    "B11": {"pipeline": True, "prune": "delta", "redraft": True},
    "readout": {"pipeline": True, "prune": "readout", "redraft": True},
    "delta_readout": {"pipeline": True, "prune": "delta_readout", "redraft": True},
}


def arm_config(arm: str, *, epsilon: float, tau: float = float("inf"), depth: int = 4) -> ExitConfig:
    spec = dict(ARMS[arm])
    spec.setdefault("epsilon", epsilon)
    if spec.get("prune") in ("delta", "delta_readout"):
        spec["tau"] = tau
    return ExitConfig(depth=depth, **spec)


@dataclass
class Lane:
    """One input token. ``ordinal`` k means it reads completion token k and predicts k + 1."""

    ordinal: int
    token: int
    kind: str                      # first | draft | redraft | restart
    born_step: int
    origin_loop: int = 0           # parent loops done when this token was read
    parent: Optional["Lane"] = None
    loops: int = 0
    halted: bool = False
    readouts: List[int] = field(default_factory=list)
    deltas: List[float] = field(default_factory=list)
    child: Optional["Lane"] = None
    spawned: List["Lane"] = field(default_factory=list)
    outcome: Optional[str] = None  # accepted | rejected | pruned | tail
    pruned_at: Optional[int] = None
    handle: Any = None
    on_path: bool = True


def _subtree(lane: Optional[Lane]) -> List[Lane]:
    out = []
    while lane is not None:
        out.append(lane)
        lane = lane.child
    return out


def run_schedule(
    first_token: int,
    max_new_tokens: int,
    cfg: ExitConfig,
    cells,
    stop_ids: Sequence[int] = (),
    *,
    log: bool = False,
) -> Dict:
    """Decode greedily under ``cfg``. Returns the committed tokens and the ledger.

    ``cells`` supplies ``spawn(lane)``, ``advance(lanes) -> [(readout, delta)]``,
    ``halt(lane)`` and ``drop(lane)``. ``delta`` is None for a lane's first loop.
    ``drop`` removes that lane and every later position.
    """
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    stop = set(int(t) for t in stop_ids)
    out = [int(first_token)]
    res: Dict[str, Any] = {
        "tokens": out, "hit_eos": int(first_token) in stop, "steps": 0, "cells": 0,
        "committed_cells": 0, "waste_pruned": 0, "waste_rejected": 0, "waste_tail": 0,
        "lanes": [], "widths": {}, "schedule": [] if log else None,
        "drafts": 0, "draft_accepted": 0, "draft_rejected": 0, "draft_pruned": 0,
        "redrafts": 0, "redraft_accepted": 0, "redraft_rejected": 0, "redraft_pruned": 0,
        "restarts": 0, "prunes": 0, "prune_right": 0, "prune_wrong": 0, "prune_log": [],
    }
    if res["hit_eos"] or max_new_tokens == 1:
        return res

    def spawn(parent: Optional[Lane], token: int, kind: str, step: int) -> Lane:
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
        row = []
        for lane, (readout, delta) in zip(running, results):
            lane.loops += 1
            lane.readouts.append(int(readout))
            if lane.loops >= 2:
                lane.deltas.append(float(delta))
                if float(delta) < cfg.epsilon:
                    lane.halted = True
            if lane.loops >= cfg.depth:
                lane.halted = True
            if lane.halted:
                cells.halt(lane)
            ran.add(id(lane))
            row.append((lane.ordinal, lane.loops - 1, lane.kind, "halt" if lane.halted else "run"))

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
                    if fire:
                        child.pruned_at = lane.loops
                        if log:
                            row.append((child.ordinal, child.loops - 1, child.kind, "pruned"))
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
            for kid in root.spawned:
                if kid.outcome == "pruned":
                    right = kid.token != nxt
                    res["prune_right" if right else "prune_wrong"] += 1
                    res["prune_log"].append({
                        "ordinal": root.ordinal, "loop": kid.pruned_at,
                        "delta": root.deltas[kid.pruned_at - 2], "right": right, "kind": kid.kind,
                    })
            child = root.child
            accepted = child is not None and child.token == nxt
            if child is not None and not accepted:
                drop(root, "rejected", "waste_rejected")
            for kid in root.spawned:
                if kid.kind in ("draft", "redraft"):
                    key = "drafts" if kid.kind == "draft" else "redrafts"
                    res[key] += 1
                    if kid is child and accepted:
                        kid.outcome = "accepted"
                    res[f"{kid.kind}_{kid.outcome or 'tail'}"] = res.get(f"{kid.kind}_{kid.outcome or 'tail'}", 0) + 1
            res["lanes"].append({
                "ordinal": root.ordinal, "token": root.token, "kind": root.kind,
                "origin_loop": root.origin_loop, "born_step": root.born_step, "commit_step": step,
                "halt": root.loops, "readouts": list(root.readouts), "deltas": list(root.deltas),
                "children": len(root.spawned),
            })
            if nxt in stop or len(out) >= max_new_tokens:
                res["hit_eos"] = nxt in stop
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
        if log:
            res["schedule"].append(row)

    res["steps"] = step
    res["wasted_cells"] = res["cells"] - res["committed_cells"]
    res["halts"] = [lane["halt"] for lane in res["lanes"]]
    return res


# ------------------------------------------------------------------ replay


class TraceCells:
    """Replay a token-major trace. Lanes on the committed path read their saved loops.

    A lane off that path was never run by the trace. ``off_path`` sets what it is
    assumed to do: ``never_halt`` runs every loop and keeps a child chain (the most
    cells a wrong branch can cost), ``halt_fast`` halts at its second loop.
    """

    def __init__(self, lanes: Sequence[Dict], cfg: ExitConfig, off_path: str = "never_halt") -> None:
        if off_path not in ("never_halt", "halt_fast"):
            raise ValueError(f"unknown off-path policy {off_path}")
        self.rows = {int(row["ordinal"]): row for row in lanes}
        self.off_path = off_path
        if off_path == "halt_fast":
            self.mid = -1.0
        elif cfg.tau == float("inf"):
            self.mid = cfg.epsilon + 1.0
        else:
            self.mid = (cfg.epsilon + cfg.tau) / 2.0

    def spawn(self, lane: Lane) -> None:
        row = self.rows.get(lane.ordinal)
        parent_ok = lane.parent is None or lane.parent.on_path
        lane.on_path = bool(parent_ok and row is not None and int(row["token"]) == lane.token)

    def advance(self, lanes: Sequence[Lane]) -> List[Tuple[int, Optional[float]]]:
        out = []
        for lane in lanes:
            k = lane.loops
            if lane.on_path:
                row = self.rows[lane.ordinal]
                if k >= len(row["readouts"]):
                    raise RuntimeError(
                        f"replay asked for loop {k + 1} of token {lane.ordinal}, trace halts at {len(row['readouts'])}"
                    )
                out.append((int(row["readouts"][k]), None if k == 0 else float(row["deltas"][k - 1])))
            else:
                out.append((-1 - lane.ordinal, None if k == 0 else self.mid))
        return out

    def halt(self, lane: Lane) -> None:
        return None

    def drop(self, lane: Lane) -> None:
        return None


def replay(trace: Dict, cfg: ExitConfig, *, off_path: str = "never_halt", stop_ids: Sequence[int] = ()) -> Dict:
    """Run ``cfg`` over a saved token-major trace made at the same epsilon."""
    tokens = trace["tokens"]
    return run_schedule(
        tokens[0], len(tokens), cfg, TraceCells(trace["lanes"], cfg, off_path), stop_ids,
    )


# ------------------------------------------------------------------ the model


class OuroCells:
    """Cells on one frozen Ouro model with a shared per-loop KV cache.

    Loop caches have different lengths while lanes are in flight. A halted lane's
    key/value is appended to each deeper loop as soon as the position before it
    is there, which is always before any later token needs it.
    """

    def __init__(self, runner, cache, pad_count: int, rope0: int, depth: int, *, batched: bool = False) -> None:
        self.runner = runner
        self.cache = cache
        self.pad_count = int(pad_count)
        self.rope0 = int(rope0)
        self.depth = int(depth)
        self.batched = batched
        self.base = int(cache.get_seq_length(0))
        self.pending: Dict[int, int] = {}
        self.copied = 0

    def spawn(self, lane: Lane) -> None:
        from looped.delta_exit import _open_pipe_token

        tok = _open_pipe_token(self.runner, lane.token, self.rope0 + lane.ordinal)
        tok.ordinal = lane.ordinal
        tok.pos_index = self.base + lane.ordinal
        lane.handle = tok

    def _settle(self) -> None:
        import torch

        L = self.runner.L
        cache = self.cache
        for pos in sorted(self.pending):
            src = self.pending[pos]
            full = True
            for loop in range(src + 1, self.depth):
                have = int(cache.key_cache[loop * L].shape[2])
                if have > pos:
                    continue
                if have < pos:
                    full = False
                    continue
                for layer in range(L):
                    dst, frm = loop * L + layer, src * L + layer
                    cache.key_cache[dst] = torch.cat(
                        [cache.key_cache[dst], cache.key_cache[frm][:, :, pos:pos + 1, :]], dim=2)
                    cache.value_cache[dst] = torch.cat(
                        [cache.value_cache[dst], cache.value_cache[frm][:, :, pos:pos + 1, :]], dim=2)
                self.copied += 1
            if full:
                del self.pending[pos]

    def advance(self, lanes: Sequence[Lane]) -> List[Tuple[int, Optional[float]]]:
        from looped.delta_exit import _advance_diagonal, _delta_at, _greedy

        self._settle()
        toks = [lane.handle for lane in lanes]
        if self.batched:
            _advance_diagonal(self.runner, toks, self.cache, self.pad_count)
        else:
            for tok in toks:
                _advance_diagonal(self.runner, [tok], self.cache, self.pad_count)
        out = []
        for tok in toks:
            ut = tok.ut_done - 1
            delta = None
            if ut > 0:
                delta = _delta_at(self.cache, self.runner.L, ut, ut - 1, tok.pos_index)
            out.append((_greedy(tok.logits), delta))
            tok.logits = None
        return out

    def halt(self, lane: Lane) -> None:
        if lane.loops < self.depth:
            self.pending[lane.handle.pos_index] = lane.loops - 1

    def drop(self, lane: Lane) -> None:
        pos = lane.handle.pos_index
        cache = self.cache
        for idx, key in enumerate(cache.key_cache):
            if key is not None and key.shape[2] > pos:
                cache.key_cache[idx] = key[:, :, :pos, :]
                cache.value_cache[idx] = cache.value_cache[idx][:, :, :pos, :]
        for later in [p for p in self.pending if p >= pos]:
            del self.pending[later]


def generate_deltaexit(
    runner, prompt: Sequence[int], *, max_new_tokens: int, cfg: ExitConfig, batched: bool = False,
) -> Dict:
    """Greedy batch-1 decode of one prompt under ``cfg``. Prompt words run every loop."""
    import torch

    from looped.delta_exit import _greedy, _prefill_fixed
    from looped.ouro_adapter import sync

    with torch.no_grad():
        pre = _prefill_fixed(runner, prompt, cfg.depth)
        cells = OuroCells(runner, pre["cache"], pre["pad_count"], pre["rope0"], cfg.depth, batched=batched)
        res = run_schedule(_greedy(pre["logits"]), max_new_tokens, cfg, cells, runner.stop_ids)
        sync(runner.device)
    res["wall_s"] = time.perf_counter() - pre["t0"]
    res["prompt_tokens"] = len(prompt)
    stop = set(runner.stop_ids)
    res["text"] = ""
    if getattr(runner, "tok", None) is not None:
        res["text"] = runner.tok.decode([t for t in res["tokens"] if t not in stop], skip_special_tokens=True)
    return res
