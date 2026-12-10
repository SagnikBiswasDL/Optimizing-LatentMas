# DeltaExit on the LoopSpec pipeline: protocol and result

Source: Jiayi's proposal of 2026-11-30 (`docs/jiayi/loopspec-exit-proposal.pdf`, Figure 6). Code: `looped/deltaexit_pipeline.py`. Tests: `tests/test_deltaexit_pipeline.py`. Runner: `scripts/deltaexit_pipeline_study.py`. Analysis: `scripts/deltaexit_pipeline_analyze.py`.

## Protocol (written 2026-11-30, before any calibration or validation row existed)

**Model.** Non-thinking Ouro-1.4B at the pinned revision, frozen. Greedy. float32 on Apple MPS. Solver prompt with a boxed answer. R = 4 loops, draft depth d1 = 1. Prompt tokens run every loop.

**Arms.** All share one scheduler and one cell implementation.

| Arm | Schedule | Halt | Prune | Re-draft |
|---|---|---|---|---|
| B1 | token-major | never (depth 4) | — | — |
| B4 | pipeline | never (verify at depth 4) | — | — |
| B5 | token-major | own KV delta < epsilon | — | — |
| B9 | pipeline | same, verify at the halt depth | — | — |
| B10 | pipeline | same | parent delta > tau | no, wait for the parent |
| B11 | pipeline | same | parent delta > tau | yes, from the parent's current loop |
| readout (control) | pipeline | same | parent's current token differs from the child's | yes |
| delta_readout (control) | pipeline | same | delta > tau and the token differs | yes |

The two controls are not in the proposal. They ask whether the KV delta is needed for pruning when the parent's LM head can be read after each loop.

**Epsilon.** 0.1, the value used in the 2026-11-18 to 11-24 runs. Not re-tuned here.

**Data.** Frozen MATH-train splits in `artifacts/looped_serving/splits/`. Calibration: the first 3 questions of each level in file order (15). Validation: the first 4 of each level (20). The first 160 generated tokens of each answer. The confirmation reserve, GSM8K test and MATH-500 are not read.

**Stage 0 on calibration (B1 and B5 traces only).**

1. Halt-depth histogram at epsilon 0.1, and the share of d1 drafts that differ from the halt-depth readout.
2. Does the delta predict a rejected draft? AUROC of the parent's loop-2 delta for "the d1 draft differs from the halt-depth readout", with a 95% interval from 10,000 question-level bootstrap draws, seed 0.
3. Tau grid: the 10th to 90th percentiles in steps of 10, plus the 95th and 99th, of the calibration parent deltas at loops after the draft that do not halt. Tau is the grid value that minimises replayed B11 steps per token on calibration. Ties go to the larger tau. It is then frozen.
4. The pruning rule passes Stage 0 only if the AUROC interval's lower end is above 0.5 and replayed B11 at that tau takes fewer steps per token than replayed B9 on calibration. Validation runs B10 and B11 at the frozen tau either way.

**Comparisons on validation, declared in advance.**

* E1, order agreement (claim C5). B9, B10, B11 and both controls must emit the same tokens and the same halt depths as B5 on every question. B4 must emit the same tokens as B1. Any mismatch is reported with its question and position.
* E2, the merge. B9 against B5 on steps per token, and B9 against B4 on cells per token.
* E3, pruning and re-draft. B11 against B9 and against B10, on steps per token and on cells per token. The proposal's claim holds if B11 wastes fewer cells than B9 without taking more steps.
* E4, the control. B11 against the readout control on the same two measures.

Differences are paired by question, as a ratio of sums, with 95% intervals from 10,000 question-level bootstrap draws, seed 0.

**Measures.** A step is one batched call of the shared block. A cell is one loop of one token. Steps per token and cells per token divide by the number of committed handoffs. Wasted cells are cells run on branches that were pruned, rejected, or alive when generation stopped. Prune precision is the share of pruned branches whose token was not the parent's halt-depth token.

**Not measured.** Accuracy: answers are cut at 160 tokens, and under E1 every exit arm has B5's answers anyway. Wall-clock: cells run one lane at a time so that arms are bit-comparable.

**Replay check.** Every pipeline arm is also replayed from the B5 trace. Replayed steps, prunes and restarts must equal the executed ones. Wasted cells on wrong branches can only be bounded by replay, so those are taken from execution.

## Amendment 1 (2026-11-30, before any validation row existed)

The device is CPU, not MPS. Everything else in the protocol stands.

The first calibration run on MPS was stopped after 4 of 15 questions. Its memory footprint grew to 17 GB on a 16 GB machine and the time per cell rose from 58 ms to 318 ms. Clearing the MPS cache between generations did not release it. The 8 rows it wrote are kept in `artifacts/looped_serving/deltaexit_pipeline/calibration_mps_aborted/` and are not used. Calibration was restarted from the first question on CPU so that every row comes from one device.

One of those MPS questions had been run through the fit script as a dry run of the code before the stop. Its numbers were seen. No threshold was chosen from it.

## Calibration result, Stage 0 (2026-11-30, before any validation row existed)

15 questions, 2,385 tokens, CPU float32, epsilon 0.1. Full numbers: `artifacts/looped_serving/deltaexit_pipeline/fit.json`.

* Halt depths: 1,581 tokens at loop 3 and 804 at loop 4, mean 3.337. No token halts at loop 2.
* 267 of 2,385 d1 drafts (11.2%) differ from the halt-depth readout.
* AUROC of the loop-2 delta for a rejected draft: 0.592, 95% interval 0.540 to 0.642.
* Replayed steps per token: B5 3.337, B4 1.352, B9 1.296, readout control 1.183.
* Replayed B11 is slower than replayed B9 at every tau on the grid. It ranges from 2.247 steps per token at the smallest tau (0.141) to 1.305 at the largest (0.940). Prune precision stays near the 11% base rate: 296 right and 2,556 wrong at the smallest tau, 4 right and 28 wrong at the largest.
* **Frozen tau: 0.939890**, the largest grid value. Replayed B11 minus B9 there is +0.008 steps per token, interval +0.005 to +0.012.
* **The pruning rule fails the Stage 0 gate.** The AUROC interval is above 0.5, but B11 does not beat B9 at any tau.

Validation runs every arm at epsilon 0.1 and tau 0.939890, as declared.

## Amendment 2 (2026-11-30, before any validation row existed)

Validation runs as three processes, each taking every third question (`--shard i/3`), with the float32 weights memory-mapped from one file (`--shared-weights`) so the processes share them. Everything else in the protocol stands.

Checks made on calibration questions before launch:

* One saved calibration row (`q_b1fa51dc82b8899dfd86`, B5, 160 tokens) rerun through the memory-mapped path gave identical tokens, halt depths, readouts and all 375 deltas, bit for bit.
* Three processes at once with the default thread count gave deltas bit-identical to one process. With 3 threads each the tokens and halt depths were the same but deltas moved by up to 1.1e-6, so validation keeps the default thread count that calibration used.
* The module code for the memory-mapped model is pinned to the same revision as the weights (`code_revision`).

## Amendment 3 (2026-11-30, before any validation row existed)

Amendment 2 is withdrawn. Validation runs as one CPU float32 process, loaded the same way as calibration.

The three-process run was stopped after 8 minutes with no row written. Memory-mapped weights are file-backed pages, and with the other applications open on this 16 GB machine the system kept evicting and re-reading them (about 700 MB/s of page-ins, 20% CPU per process). The short probes had not shown this. The empty outputs are in `artifacts/looped_serving/deltaexit_pipeline/validation_sharded_aborted/`. The `--shard` and `--shared-weights` options stay in the runner but no reported row uses them.

## Validation status (2026-11-30 16:15): paused at 87 of 160 rows, not final

The run was stopped by hand because the laptop was on battery at 8%. It resumes from the saved rows with `scripts/deltaexit_pipeline_validation.sh`. Saved so far: all 8 arms for 10 questions (4 at level 1, 4 at level 2, 2 at level 3) and 7 arms for an eleventh. Levels 4 and 5 have not run.

An interim table over those 11 questions is in `artifacts/looped_serving/deltaexit_pipeline/report_interim_10of20/`. It is not the declared analysis: it covers the easier levels only, and it was looked at before the run finished. Nothing is tuned between now and the final report. The first 3 questions were also run through the report script earlier as a dry run of the code.

Interim numbers (1,749 tokens, 95% intervals over questions):

| Arm | Steps per token | Cells per token | Wasted cells per token |
|---|---|---|---|
| B1 | 4.000 | 4.000 | 0 |
| B4 | 1.305 (1.237 to 1.376) | 4.568 (4.433 to 4.706) | 0.568 |
| B5 | 3.347 (3.301 to 3.393) | 3.347 | 0 |
| B9 | 1.298 (1.212 to 1.405) | 3.839 (3.670 to 4.045) | 0.492 |
| B10 | 1.329 (1.247 to 1.428) | 3.843 (3.670 to 4.050) | 0.496 |
| B11 | 1.306 (1.220 to 1.411) | 3.843 (3.670 to 4.050) | 0.496 |
| readout control | 1.178 (1.125 to 1.240) | 3.536 (3.454 to 3.626) | 0.189 |

* E1: every pipeline exit arm matched B5's tokens and halt depths on 11 of 11 questions, and B4 matched B1. Replayed steps, on-path prunes and restarts equalled the executed ones on 11 of 11 for every arm.
* E2: B9 minus B5 is -2.049 steps per token (-2.144 to -1.944) and +0.492 cells per token. B9 minus B4 is -0.729 cells per token (-0.834 to -0.613) with no change in steps (-0.007, -0.059 to +0.054).
* E3: B11 minus B9 is +0.008 steps per token (+0.003 to +0.013) and +0.005 cells per token (-0.005 to +0.012). Prune precision 0.100. Held-out AUROC 0.539 (0.511 to 0.568).
* E4: the readout control minus B9 is -0.120 steps per token (-0.168 to -0.085) and -0.302 cells per token (-0.427 to -0.209).

## Validation status (2026-12-01 17:04): paused at 131 of 160 rows, not final

Resumed on 2026-12-01 at 16:28 with the same command and stopped by the script's battery floor (20%). Saved: all 8 arms for 16 questions (levels 1 to 4) and 3 arms for the first level-5 question. The 29 remaining rows are all level 5. No report was run on these rows; the only interim look is the 11-question one above.

## Second interim look (2026-12-01 18:05), 16 of 20 questions, not final

At the user's request the report was run on the 16 complete questions (levels 1 to 4, 2,544 tokens): `artifacts/looped_serving/deltaexit_pipeline/report_interim_16of20/`. Level 5 is missing. Nothing was tuned from it.

* E1: all six order-agreement checks 16 of 16. Replay equals execution 16 of 16 for every arm.
* E2: B9 minus B5 is -2.061 steps per token (-2.132 to -1.982) and +0.447 cells per token (+0.325 to +0.593). B9 minus B4 is -0.766 cells per token (-0.857 to -0.670) and -0.021 steps per token (-0.059 to +0.024).
* E3: B11 minus B9 is +0.007 steps per token (+0.003 to +0.011) and +0.004 cells per token (-0.004 to +0.010). Prune precision 0.111 against a 10.8% base rate. Held-out AUROC 0.545 (0.519 to 0.571).
* E4: readout control minus B9 is -0.108 steps per token (-0.144 to -0.081) and -0.276 cells per token (-0.370 to -0.201).

## Final validation result (2026-12-02)

All 160 rows: 20 questions (4 per level), 8 arms, 3,180 tokens per arm, no answer reached end-of-sequence within 160 tokens. Epsilon 0.1, tau 0.939890 as frozen. One CPU float32 process, run in three sittings with the same command (paused twice for the laptop battery; the script skips rows already on disk). Report: `artifacts/looped_serving/deltaexit_pipeline/report/` (`table.md`, `results.json`). 95% intervals over questions.

| Arm | Steps per token | Cells per token | Wasted cells per token |
|---|---|---|---|
| B1 | 4.000 | 4.000 | 0 |
| B4 | 1.332 (1.271 to 1.397) | 4.624 (4.502 to 4.754) | 0.624 |
| B5 | 3.363 (3.315 to 3.417) | 3.363 | 0 |
| B9 | 1.308 (1.239 to 1.386) | 3.883 (3.720 to 4.069) | 0.520 |
| B10 | 1.338 (1.270 to 1.415) | 3.888 (3.724 to 4.075) | 0.525 |
| B11 | 1.316 (1.247 to 1.395) | 3.888 (3.724 to 4.075) | 0.525 |
| readout control | 1.187 (1.144 to 1.235) | 3.560 (3.476 to 3.656) | 0.197 |
| delta_readout control | 1.306 (1.237 to 1.385) | 3.878 (3.714 to 4.066) | 0.515 |

* **E1 holds.** B9, B10, B11 and both controls emitted B5's tokens and halt depths on 20 of 20 questions. B4 emitted B1's tokens on 20 of 20. Replayed steps, on-path prunes and restarts equalled the executed ones on 20 of 20 for every arm, and executed cells were within the replay bound.
* **E2, the merge.** B9 minus B5: -2.055 steps per token (-2.118 to -1.986), +0.520 cells per token (+0.391 to +0.669). B9 minus B4: -0.741 cells per token (-0.825 to -0.649), -0.024 steps per token (-0.054 to +0.013).
* **E3, the proposal's pruning claim fails.** B11 minus B9: +0.008 steps per token (+0.004 to +0.012), +0.005 wasted cells per token (-0.001 to +0.011). B11 minus B10: -0.022 steps per token (-0.028 to -0.016). Prune precision 0.086 (0.000 to 0.182) against a 12.0% share of drafts that are wrong. Held-out AUROC of the loop-2 delta: 0.549 (0.526 to 0.571; this interval uses 2,000 draws).
* **E4, the control.** Readout minus B9: -0.121 steps per token (-0.155 to -0.092), -0.323 cells per token (-0.421 to -0.239). Its prune precision is 0.925. B11 minus readout: +0.130 steps per token, +0.328 cells per token. Its extra LM-head calls are not counted as cells.
* Halt depths under B5: 2,026 tokens at loop 3, 1,154 at loop 4, none at loop 2.

Post hoc, not part of the declared analysis: replaying B11 on the validation traces at every tau on the grid gives 2.270 steps per token at the 10th percentile, falling to 1.319 at the 99th. No tau beats B9's 1.308.

Limits: 20 questions, 160-token prefixes, one model, one epsilon. No accuracy and no wall-clock were measured. Two interim looks were taken (11 and 16 questions); nothing was changed after them.

## GPU stage on the LoopSpec code: protocol (written 2026-12-03 23:03 PT, before any G2 or G3 row existed)

Why: Jiayi asked for the design to be built on the open-source LoopSpec code. The laptop study above was a PyTorch reimplementation that counted steps and cells. This stage ports the design into LoopSpec's own engine and measures wall-clock and answer accuracy.

Setup. Runpod pod `74fpodtle9gly3`, one RTX PRO 6000 Blackwell (97 GB), $2.69/hr. LoopSpec `kaist-flexml-lab/loopspec` at commit `41aa710`, its locked environment (SGLang 0.5.14, torch 2.11.0+cu130), Ouro-1.4B at revision `574fa66`, bfloat16 (the repo default; its float32 mode does not start). Batch one, greedy.

The port. One new file, `sglang_recurrent/loopspec/deltaexit.py`, and two small hooks in the server. LoopSpec's engine is unchanged: role CUDA graphs, state banks, branch KV timelines. The new scheduler is the laptop study's `run_schedule`. A halted token's K/V is carried into deeper loops by writing its existing KV slot ID into those loops' request mapping, so no K/V is copied. The KV delta is one Triton kernel per step over the 48 K and V layer buffers. Every arm, including unmodified LoopSpec (arm `loopspec`), runs in one server process and is selected per request.

Already seen before this was written (engineering checks, nothing tuned from them): 3 validation questions with all arms at 160 tokens, and 4 calibration questions timed once. On those, B4 in the new scheduler matched unmodified LoopSpec in tokens, steps, cells and speed, and exit arms ran faster than LoopSpec.

Frozen: epsilon 0.1 and tau 0.939890 from the laptop calibration. Neither is refit on the GPU.

**G1, engine checks.** (a) B4 in the new scheduler against unmodified LoopSpec: tokens, steps, cells. (b) The delta kernel against plain torch indexing. (c) Each exit arm against the laptop float32 rows: length of the common token prefix, and halt depths and deltas on that prefix. bfloat16 arithmetic depends on batch width, so arms can drift apart after a near-tie; exact agreement between arms with different lane schedules is not expected and is reported as measured.

**G2, wall-clock.** The same 20 validation questions and 160 tokens as the laptop study. Arms: `loopspec`, B4, B1, B5, B9, B10, B11, `readout`, `delta_readout`, and `readout_noexit` (LoopSpec plus the readout prune, no exit). 5 repeats, arms rotated per question. Metric: decode tokens per second, the server-side interval from the first completion token to output enqueue (the LoopSpec repo's own metric), as a ratio of sums over questions and repeats. Comparisons, as ratios with a paired bootstrap over questions (10,000 draws, seed 0):

* P1: B9 against `loopspec`. Does the exit make LoopSpec faster in wall-clock?
* P2: B11 against B9. Does delta pruning with re-draft add anything? The laptop result says no.
* P3: `readout` against B9, and `readout_noexit` against `loopspec`.

**G3, accuracy on full answers.** All 200 questions of the frozen validation split (40 per level), up to 2,048 new tokens. Graded on the laptop with `looped.loopdelta.grade_math`. Arms in one server, rotated per question: `loopspec` (every token 4 loops), B9, `readout`, and `random`. `random` halts each token after loop 3 with probability p regardless of its delta; p is 4 minus B9's mean halt depth on 40 calibration questions (8 per level) run at full length first. Two more servers run unmodified LoopSpec with the model's loop count set to 3 and to 2 (every token, prompt included). Comparisons, accuracy differences with a paired bootstrap over questions:

* A1: B9 minus `loopspec`. What does the exit cost in accuracy?
* A2: B9 minus `random`. Does the delta choose which tokens to stop better than chance at the same depth?
* A3: fixed 3 loops minus `loopspec`, and its speed against B9. Is the exit better than simply running fewer loops?
* `readout` minus B9 is the noise floor: the same exit rule, so any difference is arithmetic drift.

Decode speed on these full answers is reported for the four in-server arms. The confirmation reserve, GSM8K test and MATH-500 are not read.

## GPU stage: G1 and G2 results (2026-12-03 23:30 PT)

Rows: `artifacts/looped_serving/deltaexit_pipeline/gpu/g2.jsonl` (1,000 rows: 20 questions, 10 arms, 5 repeats, 160 tokens, none reached end-of-sequence). Report: `gpu/report/g2.md`, `g2.json`. Code: `looped/loopspec_port/` (the new file and the server diff), `scripts/loopspec_gpu/`, `scripts/deltaexit_gpu_analyze.py`.

One deviation. The client crashed once on its 997th request: it read the stats file before the server had appended that request's line. The client now waits for the line. The 4 missing rows (one question, repeat 5, arms `loopspec`, B4, B1, `readout_noexit`) were filled by rerunning the same command against the same server process about 7 minutes later, after the calibration run below.

**G1, engine checks.**

* (a) B4 in the new scheduler against unmodified LoopSpec: identical tokens, steps and cells on 20 of 20 questions; speed ratio 1.001 (1.000 to 1.001).
* (b) Delta kernel against plain torch indexing, on 3 questions and 6 arms: largest absolute difference 3.8e-6.
* (c) Against the laptop float32 rows: 9 to 13 of 20 questions per arm have identical 160-token outputs; the rest split at a later token. On the shared prefixes, B1 and B4 have 0 halt mismatches (they cannot have any), and the exit arms have 8 to 13 mismatched halt depths out of 2,200 to 2,650 compared.
* Every arm gave the same tokens on all 5 repeats of every question, so each arm is deterministic. Arms differ from each other: unmodified LoopSpec equals token-major fixed depth (B1) on 10 of 20 questions, and pipeline exit arms equal token-major exit (B5) on 8 to 15 of 20. On the laptop in float32 both were 20 of 20. The cause is bfloat16 arithmetic that depends on how many lanes share a batch. The laptop's order-agreement result (E1) therefore does not carry over exactly to the bfloat16 engine, and neither does LoopSpec's own token-for-token agreement with fixed depth.

**G2, wall-clock.** Decode tokens per second, ratio of sums; 95% intervals over questions.

| Arm | Tokens/s | Speed against LoopSpec | Steps per token | Cells per token |
|---|---|---|---|---|
| LoopSpec, unmodified | 252.1 | 1 | 1.348 | 4.656 |
| B4 (same schedule, new scheduler) | 252.3 | 1.001 (1.000 to 1.001) | 1.348 | 4.656 |
| B1 (token-major, 4 loops) | 101.5 | 0.403 (0.383 to 0.423) | 4.000 | 4.000 |
| B5 (token-major exit) | 111.4 | 0.442 (0.422 to 0.461) | 3.356 | 3.356 |
| B9 (pipeline + exit) | 263.4 | 1.045 (1.023 to 1.065) | 1.295 | 3.852 |
| B10 (+ delta prune) | 257.0 | 1.019 (1.002 to 1.035) | 1.328 | 3.875 |
| B11 (+ delta prune + re-draft) | 261.2 | 1.036 (1.019 to 1.051) | 1.306 | 3.861 |
| readout control | 285.3 | 1.132 (1.104 to 1.158) | 1.191 | 3.557 |
| delta_readout control | 263.8 | 1.046 (1.027 to 1.065) | 1.292 | 3.843 |
| readout, no exit | 281.8 | 1.118 (1.090 to 1.145) | 1.194 | 4.209 |

* **P1.** B9 is 1.045 times LoopSpec (1.023 to 1.065). The exit makes LoopSpec faster in wall-clock, by about 4%. Steps per token fall 4% and cells per token fall 17%; speed follows steps, not cells. Token-major, the exit is worth 1.097 (1.082 to 1.112), so the per-step cost of the delta and the every-loop readout is small.
* **P2.** B11 is 0.992 times B9 (0.982 to 1.003). Delta pruning with re-draft adds nothing. B10 is 0.976 times B9 (0.967 to 0.984). On repeat 1, B11 pruned 33 children; of the 31 on the committed path, 3 were wrong drafts. This matches the laptop result.
* **P3.** `readout` is 1.083 times B9 (1.065 to 1.104) and 1.132 times LoopSpec (1.104 to 1.158). `readout_noexit` is 1.118 times LoopSpec (1.090 to 1.145). Readout prunes on the committed path were right 362 of 400 with exit and 376 of 422 without. Restarts after a finished parent fell from 349 (LoopSpec schedule) to 42.

So most of the wall-clock gain comes from the readout prune, which needs no early exit and no delta, and which leaves every token at 4 loops.

Calibration for the `random` arm (G3): B9 on 40 calibration questions at up to 2,048 tokens had mean halt depth 3.3761, so p = 0.6239 (`gpu/cal_b9_full.jsonl`). 15 of the 40 answers hit the 2,048-token limit under B9, and 15 under unmodified LoopSpec.

Grader note (2026-12-03 23:32 PT, before any G3 row was graded): `math_verify` is not installed in the laptop environment, so `grade_math` uses its normalised string match of the last boxed answer. That is the grader for G3; it is not changed after seeing results. The analyser was dry-run on the 40 calibration questions to check that it runs (B9 23 of 40, LoopSpec 20 of 40; calibration data, not a result).

## GPU stage: G3 results (2026-12-04)

Rows: `gpu/runs/g3_main.jsonl` (800 rows: 200 questions, 4 arms), `gpu/runs/g3_fixed3.jsonl` (200 rows), `gpu/runs/g3_fixed2.jsonl` (147 of 200 rows, see deviations). Reports: `gpu/report/g3.md`, `g3.json`, `g3_grades.jsonl` (200 questions, without fixed 2) and `gpu/report/g3_fixed2_147q/` (the 147 questions that have a fixed-2 row).

Deviations.

* The laptop slept at 00:48 PT while the fixed-2 server was running, so the last copy holds 147 of its 200 rows: levels 1 to 3 complete and 27 of 40 at level 4, none at level 5. The pod stopped itself afterwards. The remaining 53 rows were never retrieved: the stopped pod could not start again because its host had no free GPU, and the pod was deleted on 2026-12-04. Fixed 2 is therefore reported on 147 easier-than-average questions and is not final.
* Fixed 3 and fixed 2 ran in their own server processes after the main run, not interleaved with it. Their speed ratios against `loopspec` compare across processes.
* The fixed-depth override was checked first with arm B1 on one question: 189 steps for 63 tokens at 3 loops and 126 steps for 63 tokens at 2 loops.

Accuracy and decode speed, 200 questions, up to 2,048 new tokens. Intervals are 95%, bootstrap over questions.

| Arm | Correct of 200 | Accuracy | Tokens/s | Speed against LoopSpec | Mean halt depth | Mean new tokens | Hit token limit |
|---|---|---|---|---|---|---|---|
| LoopSpec, unmodified | 130 | 0.650 (0.580 to 0.715) | 228.8 | 1 | 4 | 1110 | 53 |
| B9 (pipeline + exit) | 133 | 0.665 (0.600 to 0.730) | 243.3 | 1.064 (1.053 to 1.075) | 3.376 | 1098 | 49 |
| readout (exit + readout prune) | 133 | 0.665 (0.600 to 0.730) | 261.0 | 1.141 (1.128 to 1.153) | 3.374 | 1099 | 50 |
| random (halt after loop 3 with p = 0.6239) | 129 | 0.645 (0.580 to 0.710) | 246.3 | 1.077 (1.064 to 1.089) | 3.375 | 1073 | 49 |
| Fixed 3 loops | 133 | 0.665 (0.600 to 0.730) | 257.4 | 1.125 (1.104 to 1.146) | 3 | 979 | 54 |

* **A1.** B9 minus `loopspec`: +1.5 points (-2.0 to +5.5); 9 questions only B9 got right, 6 only LoopSpec. The exit costs no measurable accuracy.
* **A2.** B9 minus `random`: +2.0 points (-2.0 to +6.0). `random` minus `loopspec`: -0.5 points (-4.0 to +3.0). B9 is 0.988 times the speed of `random` (0.979 to 0.997). The delta does not choose which tokens to stop better than chance at the same depth. **The hypothesis that the KV delta carries the exit decision is not supported.**
* **A3.** Fixed 3 loops minus `loopspec`: +1.5 points (-3.0 to +6.0). B9 minus fixed 3: 0.0 points (-4.0 to +4.0). B9 is 0.946 times the speed of fixed 3 (0.930 to 0.961), and fixed 3 writes shorter answers, so its total decode time is 0.784 of LoopSpec's against 0.930 for B9. The exit is not better than simply running 3 loops.
* **Noise floor.** `readout` minus B9: 0.0 points (-3.5 to +3.5), with 6 questions flipping each way. Twelve of 200 answers change from arithmetic drift alone, so none of the differences above is distinguishable from it.
* **Fixed 2 loops (147 questions, not final).** Minus `loopspec`: -3.4 points (-10.2 to +3.4); 11 questions only fixed 2 got right, 16 only LoopSpec. Speed 1.295 times LoopSpec (1.267 to 1.322). An earlier result on this branch (`NEXT_AGENT.md`) had depth 2 at -8.75 points on 400 practice questions under sampling.
* About a quarter of answers reach the 2,048-token limit (53 of 200 for LoopSpec) and are graded wrong. This affects all arms about equally.

What this stage shows. The design runs inside the LoopSpec engine and is 6% faster than LoopSpec at the same accuracy, 14% with the readout prune. The gain comes from skipping loop 4, which this model does not need on these questions for any token, and from pruning wrong drafts by the readout. The KV delta adds nothing measurable to either. What follows from this is in `docs/looped_serving/PAPER_STRATEGY.md`.

## GPU stage G4: exit on the target, the delta rule on the draft, and both (protocol written 2026-12-07 12:55 PT, before any G4 row existed)

Why. Jiayi, 2026-12-07, after seeing the G3 numbers for LoopSpec, B9 and the readout prune: "You can follow the proposal and test early exit on both target and draft." The reading taken here: the KV delta is the signal on both sides of the speculation. On the target side a token halts when its delta falls below epsilon and its child is verified at that depth. On the draft side a child is pruned when its parent's delta exceeds tau, and re-drafted from the parent's current loop. The readout prune is not part of this stage. If she meant something else, this stage still reports each side alone and both together.

Arms, a 2 x 2. One server process, arms rotated per question, as in G3.

| Arm | Exit on the target (delta < epsilon, verify at the halt depth) | Delta rule on the draft (prune at delta > tau, re-draft) |
|---|---|---|
| `loopspec` | no | no |
| B9 | yes | no |
| `delta_noexit` (new) | no | yes |
| B11 (Figure 6) | yes | yes |

`delta_noexit` is B11 with epsilon 0: every token runs 4 loops and its child is verified at loop 4, so it changes when a child is dropped but never which token is emitted. Its tokens should equal LoopSpec's except for bfloat16 drift. The code change is one new entry in `ARMS`, and reading every lane's output after every loop whenever an arm re-drafts (the re-draft needs the parent's current token; B11 already had this through its exit rule).

Frozen: epsilon 0.1 and tau 0.939890, as in G2 and G3. Nothing is refit. A tau sweep is not part of this stage; on the laptop no tau on the calibration grid made B11 faster than B9.

Data and grading: the same 200 validation questions, up to 2,048 new tokens, greedy, graded with `looped.loopdelta.grade_math` as in G3. LoopSpec at commit `41aa710`, Ouro-1.4B at revision `574fa66`, bfloat16, on a fresh pod (the G3 pod was deleted). The GPU type is recorded; if it differs from G3's RTX PRO 6000, speeds are compared only within this stage.

Engine check first (not a result): `delta_noexit` and `loopspec` on the 20-question validation set at 160 tokens, with the delta kernel checked against torch. Reported: how many questions give identical tokens, and that every committed token halted at loop 4.

Comparisons, declared now. Accuracy differences and speed ratios with a paired bootstrap over questions (10,000 draws, seed 0).

* D1: B11 against `loopspec`. What the full design gives over LoopSpec.
* D2: B11 against B9. Does the delta rule on the draft add anything once the target exits? G2 on 20 questions says no (0.992, 0.982 to 1.003).
* D3: `delta_noexit` against `loopspec`. The delta rule on the draft alone. Accuracy can differ only by drift.
* D4: B9 against `loopspec`, as a replication of G3 (speed 1.064, accuracy +1.5 points).
* Prune precision for B11 and `delta_noexit`: of the pruned children on the committed path, the share whose token was not the one finally emitted, against the share of all first drafts that are wrong.

What is already known and is not being re-litigated: G3's controls (random halting and fixed 3 loops match B9). This stage does not change that reading whatever it shows.

## GPU stage G4: results (2026-12-07)

Rows: `artifacts/looped_serving/deltaexit_pipeline/gpu/runs/g4/g4_main.jsonl` (800 rows: 200 questions, 4 arms) and `g4_check.jsonl` (the engine check). Report: `gpu/report/g4.md`, `g4.json`, `g4_grades.jsonl`. Pod scripts: `scripts/loopspec_gpu/setup_pod.sh`, `run_g4.sh`, `autostop_g4.sh`. GPU: RTX PRO 6000, the same type as G3.

Engine check (20 questions, 160 tokens). All 3,180 tokens of `delta_noexit` halted at loop 4. The delta kernel differed from torch by at most 7.6e-6. `delta_noexit` gave the same tokens as LoopSpec on 15 of 20 questions: all 3 questions where it pruned nothing, and 12 of the 17 where it pruned. A prune changes which lanes share a batch, and in G2 the token-major arm B1, which is also lossless, matched LoopSpec on 10 of 20 for that reason. So the 5 differences are consistent with bfloat16 drift, but the tokens alone do not prove it.

Main result (200 questions, up to 2,048 new tokens).

| Arm | Exit on target | Delta rule on draft | Correct of 200 | Tokens/s | Speed vs LoopSpec | Steps/token | Cells/token |
|---|---|---|---|---|---|---|---|
| `loopspec` | no | no | 130 | 233.2 | 1 | 1.303 | 4.605 |
| B9 | yes | no | 133 | 248.5 | 1.066 (1.054 to 1.077) | 1.248 | 3.816 |
| `delta_noexit` | no | yes | 134 | 227.2 | 0.974 (0.966 to 0.982) | 1.332 | 4.635 |
| B11 | yes | yes | 131 | 242.5 | 1.040 (1.028 to 1.051) | 1.280 | 3.853 |

* D1, B11 against LoopSpec: accuracy +0.5 points (-3.5 to +4.0), speed 1.040 (1.028 to 1.051).
* D2, B11 against B9: accuracy -1.0 point (-4.0 to +1.5), speed 0.976 (0.969 to 0.983). The delta rule on the draft makes the exit arm 2.4% slower. This agrees with G2 (0.992, 0.982 to 1.003) and is now outside zero.
* D3, `delta_noexit` against LoopSpec: speed 0.974 (0.966 to 0.982), accuracy +2.0 points (-0.5 to +5.0; 6 questions gained, 2 lost). This arm cannot change the model's answer except through drift (its tokens equal LoopSpec's on 99 of 200 questions), so 4 questions is a measure of how much this benchmark moves from drift alone.
* D4, B9 against LoopSpec: speed 1.066 (1.054 to 1.077), accuracy +1.5 points (-2.0 to +5.5). G3 gave 1.064 and +1.5 points; the correct counts (130 and 133) are the same as in G3.

Prune precision. B11 pruned 5,508 children, 5,401 of them on the committed path; 58 of those (1.1%) held a token that was not the one finally emitted. `delta_noexit`: 5,442 pruned, 53 of 5,255 (1.0%). In B9, 9.9% of first drafts are rejected (21,752 of 219,135). So a parent delta above tau marks drafts that are right more often than average, not less. The re-draft is accepted 99.7% of the time (5,384 of 5,401 in B11), which says it is almost always the same token, issued one loop later. In the first 160 tokens of 20 questions the precision was near the base rate (3 of 31, in G2 and again in this stage's engine check); over full answers the rule fires 2.5 times as often per draft and almost only on right drafts.

Where the cost comes from. With the exit, the rule adds 2.6% steps and 1.0% cells per token (B11 against B9). Without the exit, `delta_noexit` runs 2.2% more steps than LoopSpec and also pays for computing the delta at every loop; this stage has no arm that separates those two. In G2 the same scheduler with neither rule (B4) ran at 1.001 of LoopSpec.

Reading. Exit on the target is the only part that helps (about 6.6%), and G3 already showed that a fixed 3 loops or random halting matches it. The delta rule on the draft, as specified in the proposal with tau frozen at 0.939890, is a small loss with or without the exit. The hypothesis that one KV delta serves both sides is not supported on Ouro-1.4B: on the draft side the signal points the wrong way at this threshold. Not tested here: other values of tau, a draft depth other than 1, sampling, other models.

Deviations. The engine check ran all four arms, not only `delta_noexit` and `loopspec`. The laptop slept during the run, so no rows were copied while it ran; the pod stopped itself 10 minutes after the run ended, was started again for 2 minutes to copy the files (md5 of the row files checked against the pod), and stopped. GPU cost about $3.55 by run time (79 minutes at $2.69 per hour); Runpod's billing record had not caught up when this was written.

## GPU stage G5: logit-gap pruning, with and without the KV-settled gate (protocol written 2026-12-10 00:35 PT, before any G5 row existed)

Why. Jiayi, 2026-12-09 23:07 PT, with an updated proposal (`docs/jiayi/looped-deltaexit-proposal.pdf`, not committed): G4 killed the old prune rule (prune when the parent's KV delta is large). The new rule takes its trigger from LoopCache ([arXiv 2611.24301](https://arxiv.org/abs/2611.24301)) and uses the KV delta as a reason to wait instead: prune when the logit gap is large and the KV has settled. She asks for a five-arm matrix plus the exit-only arm that is already done.

Definitions, fixed now.

* Logit gap, as in LoopCache's equation 2. A parent token has run loop t and its child was drafted from an earlier loop with token x. Let s be the argmax of the parent's readout at loop t. The gap is z_t(s) − z_t(x), in raw logits, 0 when s = x. Logits are taken as the server produces them (bfloat16), widened to float32 for the subtraction.
* Fixed-threshold rule (LoopCache's rule): when s ≠ x and the gap ≥ tau0, drop the child and everything after it and re-draft from s. tau0 = 0.125, LoopCache's value. With tau0 = 0 this is the readout (top-1) prune of G2 and G3.
* Gap-plus-settled rule (the proposal's): the same, but the gap must reach tau0 × (1 + alpha × Δ), where Δ is the parent's cross-loop KV delta at loop t (the same quantity the exit rule uses).
* The rule is checked at every loop of the parent after the draft and before the loop where the parent halts. A re-draft can itself be replaced at a later loop.
* Harmful switch, as in LoopCache's equation 1: a switch away from draft x at loop t is harmful when x is the parent's argmax again at some later loop up to its halt loop.

Stage 0b, offline, on calibration data only. Run the 40 calibration questions (8 per level, the set used for the random-halting rate in G3; none is a validation question) at full length with every token running 4 loops and no pruning, and log for every committed token the argmax at each loop, the KV delta at loops 2 to 4, and at each loop the gap from that loop's argmax to each earlier loop's argmax. From these trajectories, by simulation of each rule on each token:

* the share of argmax changes that a 0.125 gap threshold blocks (bfloat16 logits of magnitude 16 or more are spaced 0.125 apart, so the expectation written here is: very few, and the fixed-threshold rule will behave like the top-1 prune);
* harmful-switch probability against the gap (LoopCache's Figure 7) and against Δ, and the rank correlation of gap and Δ over switches;
* for the fixed rule at tau0 in {0, 0.125, 0.25, 0.5, 1, 2, 4} and the gated rule at tau0 = 0.125 and alpha in {0, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256}: switches, harmful switches, and mean head start. Head start is the number of loops the surviving child has already run when its parent commits, 0 if the child is rejected; LoopSpec's is 3 for a right first draft and 0 otherwise. The robust variant (the condition at two consecutive loops) is evaluated here only.

Choosing alpha. alpha is the grid value with the largest mean head start on the calibration trajectories (no exit), ties to the smaller alpha. It is frozen in `alpha.txt` by the run script before the first validation request is sent.

Kill rule for the gate, from the proposal ("kill the new prune rule if it does not cut harmful switches versus fixed-tau at matched speedup"), made concrete here: the gate fails Stage 0b if the chosen alpha is 0, that is, if no alpha on the grid gives more head start than the fixed rule. If it fails, that is recorded as the Stage 0b result, and the matrix is still run so the gate is measured on the engine: alpha is then the smallest grid value that at least halves the fixed rule's harmful switches on calibration (the largest grid value if none does).

Main run: six arms in one server process, rotated per question, the same 200 validation questions, up to 2,048 new tokens, greedy, bfloat16, LoopSpec at `41aa710`, Ouro-1.4B at `574fa66`, epsilon = 0.1, tau0 = 0.125, alpha from Stage 0b. The proposal's renumbered IDs are on the left; the code names differ because B4 and B5 already mean other things in `deltaexit.py`.

| Proposal ID | Arm in code | Exit on target | Prune on draft |
|---|---|---|---|
| B3 | `loopspec` | no | none |
| B4 | `B9` | yes | none |
| B5 | `gap` | no | fixed threshold |
| B6 | `gap_settled` | no | gap plus settled |
| B7 | `exit_gap_settled` | yes | gap plus settled |
| B8 | `exit_gap` | yes | fixed threshold |

Comparisons, declared now. Speed is the ratio of decode tokens per second (ratio of sums); accuracy is `looped.loopdelta.grade_math`; intervals are paired bootstraps over questions (10,000 draws, seed 0).

* E1, B5 against B3: does pruning help at all.
* E2, B6 against B5: the gate against the fixed threshold, no exit. Also harmful switches per 1,000 tokens.
* E3, B7 against B6: the exit on top of the gated prune.
* E4, B7 against B8: the gate inside the full design.
* Also reported: B7 against B4 (what pruning adds to the exit), B7 and B8 against B3, prune precision (pruned children on the committed path whose token was not the one emitted), re-draft acceptance, steps and cells per token. B5 and B6 cannot change the answer except through bfloat16 drift; the count of questions with identical tokens to `loopspec` is reported.

Already known, and not changed by this stage: a fixed 3 loops reaches 1.125 and random halting 1.077 at the exit arm's accuracy (G3); the top-1 prune reached 1.118 without the exit (G2, 20 questions) and 1.141 with it (G3).

Engine checks before any result (calibration questions, 160 tokens): `gap` at tau0 = 0 must give the same tokens, steps and cells as `readout_noexit`, and `exit_gap` at tau0 = 0 the same as `readout`; the gated arms at alpha = 0 must give the same as the fixed arms; a gap must be exactly 0 whenever the argmax equals the draft; the logging arm must give the same tokens as `loopspec`; the delta kernel is checked against torch.

## GPU stage G5: engine checks and Stage 0b results (2026-12-10 00:52 PT)

Pod `deltaexit-g5` (`b5mv5m3lp6fs9j`), one RTX PRO 6000, $2.69 per hour, created 00:39 PT. Files: `artifacts/looped_serving/deltaexit_pipeline/gpu/runs/g5/`.

Engine checks (12 calibration questions, 160 tokens, check mode; `g5_check_tau0.jsonl`, `g5_check_real.jsonl`). All passed: `gap` and `gap_settled` at tau0 = 0 gave the tokens, steps, cells and prunes of `readout_noexit` on 12 of 12; `exit_gap` and `exit_gap_settled` at tau0 = 0 those of `readout` on 12 of 12; at tau0 = 0.125 and alpha = 0 the gated arms equalled the fixed arms on 12 of 12; the logging arm gave `loopspec`'s tokens on 12 of 12 and ran every token for 4 loops; no gap was negative, and every gap was exactly 0 when the argmax equalled the draft; the delta kernel differed from torch by at most 7.6e-6. The scheduler has the same checks on a toy model in `tests/test_loopspec_port_gap.py`, where the offline simulator also reproduces the engine's switch and harmful-switch counts exactly. On the GPU the two agree to within bfloat16 drift (230 against 235 switches on the 12 questions): one question's tokens diverged between the logging arm and the `gap` arm at a final-loop tie.

A correction to the protocol's wording: the server hands back float32 logits, but they are computed in bfloat16, so the gaps are still multiples of 0.125 (quantiles of the gap at an argmax change: 0.125, 0.375, 0.875, 1.875, 3.5 at the 10th, 25th, 50th, 75th and 90th percentile).

Stage 0b (`g5_cal_trace.jsonl`, `g5_stage0b.json`): 40 calibration questions, 48,307 committed tokens, every token run for 4 loops, nothing pruned.

* The loop-1 draft is the emitted token for 90.1% of tokens; the loop-2 argmax for 95.9%; the loop-3 argmax for 98.4%.
* The argmax changes 5,966 times (124 per 1,000 tokens; 4,295 at loop 2 and 1,671 at loop 3). If the draft followed every change, 12.7% of the changes would be harmful (the old draft comes back) and 79% would land on the emitted token.
* A 0.125 threshold blocks 4.9% of the changes (those with a gap of exactly 0). As expected, the fixed-threshold rule at LoopCache's value is nearly the top-1 prune on this model.
* The gap predicts harm, as in LoopCache's Figure 7: 36% harmful at gap 0, 34% at 0.125, 23% at 0.25 to 0.5, 12% at 0.5 to 1, 4% at 1 to 2, 1% at 2 to 4, none of 473 at 4 and above (rank correlation of gap and harm −0.34).
* The KV delta does not, taken alone: 13.1%, 13.5% and 11.6% harmful in the lowest, middle and highest third of delta (rank correlation −0.02). Gap and delta are correlated at 0.43.

| Rule (no exit) | Switches | Harmful | Harmful per 1,000 tokens | Mean head start (loops) |
|---|---|---|---|---|
| LoopSpec (never switch) | 0 | 0 | 0 | 2.7027 |
| Fixed, tau0 = 0 (top-1) | 5,966 | 759 | 15.7 | 2.8277 |
| Fixed, tau0 = 0.125 | 5,685 | 651 | 13.5 | 2.8284 |
| Fixed, tau0 = 0.25 | 5,179 | 463 | 9.6 | 2.8292 |
| Fixed, tau0 = 0.5 | 4,378 | 237 | 4.9 | 2.8238 |
| Fixed, tau0 = 1 | 3,318 | 67 | 1.4 | 2.8030 |
| Fixed, tau0 = 2 | 1,971 | 10 | 0.2 | 2.7633 |
| Gated, alpha = 0.5 or 1 | 5,185 | 464 | 9.6 | 2.8291 |
| Gated, alpha = 2 (chosen) | 5,175 | 460 | 9.5 | 2.8292 |
| Gated, alpha = 4 | 4,991 | 364 | 7.5 | 2.8289 |
| Gated, alpha = 8 | 4,739 | 257 | 5.3 | 2.8280 |
| Gated, alpha = 16 | 4,327 | 129 | 2.7 | 2.8202 |
| Gated, alpha = 32 | 3,793 | 47 | 1.0 | 2.8008 |
| Gated, alpha = 64 | 3,086 | 8 | 0.2 | 2.7751 |
| Fixed, tau0 = 0.125, two loops in a row | 3,737 | 107 | 2.2 | 2.7679 |
| Gated, alpha = 2, two loops in a row | 3,484 | 63 | 1.3 | 2.7665 |

Decision by the declared rule: alpha = 2 (largest mean head start, 2.8292 against 2.8284 for the fixed rule), written to `alpha.txt` at 08:51:47 UTC, before the first validation request. The gate passes the declared kill rule, but only just: its margin over the fixed rule is 0.0008 loops per token, and at alpha = 2 it is the fixed rule at tau0 = 0.25 in all but 4 switches (the gate lifts the threshold by one bfloat16 step).

What Stage 0b says before any wall-clock number:

* The gate does cut harmful switches at a given head start: alpha = 8 keeps the fixed rule's head start (2.8280 against 2.8284) with 257 harmful switches instead of 651, a 61% cut.
* Harmful switches cost almost nothing here. Across every rule that switches at all, head start stays between 2.80 and 2.83. Every pruning rule is bounded by the same ceiling: 90.1% of first drafts are already right, so the most any rule can add over LoopSpec is about 0.13 loops of head start per token, on a base of 2.70.
* The robust variant (two loops in a row) loses about half of that gain, because with 4 loops there is only one chance to act at loop 3.

Not declared in advance, done after seeing the tables: the gate's cut in harmful switches is largely a loop effect. The delta is about 0.37 at loop 2 and 0.10 at loop 3 (medians at an argmax change), so the gate mostly sets a higher bar at loop 2. A fixed threshold per loop (0.5 at loop 2, 0.25 at loop 3) gives 4,855 switches, 290 harmful and head start 2.8290, close to alpha = 8. Within loop 2 and within a gap bin, high-delta changes are not consistently more harmful than low-delta ones (47.7% against 37.9% below 0.25; 32.1% against 33.8% at 0.25 to 0.5; 19.6% against 14.2% at 0.5 to 1; 4.9% against 4.3% at 1 to 2).

## GPU stage G5: results of the six-arm run (2026-12-10 02:35 PT)

Rows: `gpu/runs/g5/g5_main.jsonl` (1,200 rows: 6 arms on 200 validation questions, tau0 = 0.125, alpha = 2, epsilon = 0.1). Report: `gpu/report/g5.json`, `g5.md`, `g5_grades.jsonl`. The run took 87 minutes with no server error.

| Proposal ID | Arm | Correct of 200 | Tokens/s | Speed against LoopSpec (95% interval) | Steps per token | Cells per token |
|---|---|---|---|---|---|---|
| B3 | `loopspec` | 130 | 235.7 | 1.000 | 1.303 | 4.60 |
| B4 | `B9` (exit only) | 133 | 250.7 | 1.064 (1.053 to 1.075) | 1.248 | 3.82 |
| B5 | `gap` (fixed threshold) | 133 | 258.2 | 1.096 (1.084 to 1.108) | 1.176 | 4.22 |
| B6 | `gap_settled` (gap plus settled) | 130 | 256.7 | 1.089 (1.077 to 1.102) | 1.176 | 4.23 |
| B7 | `exit_gap_settled` (full design) | 130 | 268.9 | 1.141 (1.129 to 1.153) | 1.156 | 3.56 |
| B8 | `exit_gap` (fixed threshold plus exit) | 131 | 268.3 | 1.139 (1.125 to 1.151) | 1.161 | 3.56 |

No accuracy difference between any two arms excludes 0 (largest: 3 questions of 200). B3 and B4 repeat G4 (130 and 133 correct; 1.064 here against 1.066).

The declared comparisons:

| Comparison | Speed ratio (95% interval) | Accuracy difference |
|---|---|---|
| E1, B5 against B3: does pruning help | 1.096 (1.084 to 1.108) | +3 questions |
| E2, B6 against B5: gate against fixed threshold | 0.994 (0.987 to 1.001) | −3 |
| E3, B7 against B6: exit on top of the gated prune | 1.047 (1.038 to 1.056) | 0 |
| E4, B7 against B8: gate inside the full design | 1.002 (0.996 to 1.009) | −1 |
| B7 against B4: pruning on top of the exit | 1.073 (1.062 to 1.083) | −3 |
| B8 against B4 | 1.070 (1.060 to 1.080) | −2 |

Prune statistics:

| Arm | Switches per 1,000 tokens | Harmful switches per 1,000 tokens (95% interval) | Blocked changes | Prune precision | Re-draft accepted | First draft accepted |
|---|---|---|---|---|---|---|
| B5 `gap` | 119.4 | 13.9 (12.8 to 14.9) | 1,302 | 89.3% | 79.7% | 88.8% |
| B6 `gap_settled` | 109.4 | 9.7 (8.8 to 10.6) | 4,164 | 92.0% | 82.4% | 89.0% |
| B8 `exit_gap` | 106.6 | 10.2 (9.3 to 11.1) | 858 | 90.8% | 81.1% | 88.8% |
| B7 `exit_gap_settled` | 96.0 | 7.1 (6.5 to 7.8) | 2,895 | 92.9% | 83.1% | 89.3% |

Prune precision is the share of pruned drafts on the committed path whose token was not the one emitted. The gate cuts harmful switches by 4.2 per 1,000 tokens without the exit (3.5 to 4.9) and by 3.1 with it (2.4 to 3.7), about 30%, as Stage 0b predicted (13.5 to 9.5 on calibration). Halt depths with the exit are unchanged by pruning (62% at loop 3, 38% at loop 4). B5 and B6 are lossless in exact arithmetic; under bfloat16 their tokens equal `loopspec`'s on 58 and 52 of the 200 questions, and their accuracy is the same within noise.

Reading.

* The logit-gap prune works where the KV-delta prune did not. It prunes drafts that are wrong 89 to 93% of the time (the delta rule in G4: 1%), and it is worth about 10% without the exit and about 7% on top of the exit. Pruning and exit add up: 1.14 against LoopSpec for the full design.
* The KV-settled gate does what it was designed to do to the count (about 30% fewer harmful switches) and nothing to the speed: 0.994 without the exit and 1.002 with it, both intervals containing 1. Stage 0b showed the same thing offline: head start barely moves across rules that differ several-fold in harmful switches (2.80 to 2.83 loops), and every pruning rule is capped at about 0.13 loops of head start per token.
* The proposal's kill rule, "kill the new prune rule if it does not cut harmful switches versus fixed-tau at matched speedup", is met as worded (fewer harmful switches at the same speed), but the gate buys no speed and no accuracy. As a speed method, B7 is B8.
* The fixed threshold itself is not new here. At tau0 = 0.125 it blocks 5% of argmax changes, and the top-1 prune (tau0 = 0) plus the exit already reached 1.141 in G3, the same number as B7 and B8 in this stage.
* The exit is still matched by a fixed depth: 3 loops for every token gave 1.125 at the exit arm's accuracy in G3. A fixed 3 loops plus the gap prune has not been run; from these numbers it would be expected to be at or above B7.

So what stands on Ouro-1.4B is: draft pruning by the readout (top-1 or LoopCache's gap) on LoopSpec's pipeline gives about 10%, a shallower target gives about 4 to 6% more, and the KV delta contributes to neither beyond what a constant does. Not tested here: alpha other than 2 on the engine (Stage 0b predicts fewer harmful switches and the same head start up to alpha = 8), the two-loops-in-a-row variant on the engine (Stage 0b predicts a loss), sampling, models with more loops.

Deviations. Two helper processes started on the laptop in detached mode died with their shell (the sleep guard and the copy loop); both were restarted as one foreground job at 00:53 PT and copied the rows every 3 minutes from then on. The analysis script first computed prune precision from the wrong counter (the share of pruned drafts that were right); corrected before this section was written. Cost: the pod ran from 00:39 to 02:28 PT and was stopped by hand one minute before its own timer; the balance went from $173.06 to $168.22 ($4.84). The pod is stopped, not deleted; its 20 GB volume still holds the run files, which are also on the laptop with matching md5 sums.
