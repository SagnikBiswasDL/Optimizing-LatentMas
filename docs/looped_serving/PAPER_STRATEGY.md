# Paper strategy after the DeltaExit GPU stage

Written 2026-12-04. ICML 2027: abstract due January 14, full paper due January 22, 2027 (AoE). That is 7 weeks.

Read first: `docs/looped_serving/DELTAEXIT_PIPELINE.md` (protocol and results, laptop and GPU), then this file. Nothing here is a result unless it cites a measured number.

## 1. Where the DeltaExit idea stands

Measured on Ouro-1.4B (4 loops), LoopSpec engine at commit `41aa710`, one RTX PRO 6000, bfloat16, greedy.

| Method | Speed against plain 4-loop decoding | Speed against LoopSpec | Accuracy (200 held-out questions) |
|---|---|---|---|
| Plain decoding | 1 | 0.40 | not run |
| LoopSpec, one proposal at depth 1 | 2.48 | 1 | 130 |
| + KV-delta exit, verify at halt depth | 2.60 | 1.045 to 1.064 | 133 |
| + exit + readout prune | 2.81 | 1.13 to 1.14 | 133 |
| LoopSpec at a fixed 3 loops | not run | 1.125 | 133 |
| Random halting at the same rate | not run | 1.077 | 129 |

The first two speed columns come from the 20-question speed run where both exist; the ranges combine it with the 200-question run.

Three facts decide the strategy:

1. **The KV delta does not carry the decision.** Random halting and a fixed 3 loops match it in accuracy and beat it in speed. The KV-delta prune removes correct drafts (3 of 31 prunes on the committed path were wrong drafts).
2. **The ceiling on this pipeline is low.** LoopSpec with one proposal costs 1.35 batched calls per token and the floor is 1, so nothing built on it can exceed 1.35 times LoopSpec. Time follows calls, not loop computations: the exit removes 17% of loop computations and 4% of calls.
3. **Ouro does not need loop 4 on these questions, and does need loop 3.** Fixed 3 ties fixed 4 here and on the 400-question practice set under sampling (`NEXT_AGENT.md`); fixed 2 lost 8.75 points there. The room for a per-token rule on Ouro is the gap between 2 and 3 loops, at most about 15% in speed.

## 2. Prior art that bounds any claim

Checked on 2026-12-04. Links are to the papers; quotes are from them.

* **LoopSpec** (Cho et al., Sep 2026, [arXiv 2609.17184](https://arxiv.org/abs/2609.17184)). Training-free, lossless under greedy and sampling. Its second proposal is gated: under greedy the gate opens when the deeper readout's argmax differs from the first draft; under sampling when the deeper readout gives the first draft less probability than the first readout did. **Our readout prune is this gate, applied at every loop and with the first child dropped instead of kept.** We ran only the one-proposal setting. In the paper's table, Ouro-1.4B with proposals at depths 1 and 2 is 0 to 8% faster than with depth 1 alone (5 and 8% on the two math benchmarks); our readout prune without exit was 12% faster on our 20 questions. We have not run the two-proposal setting, so we do not know that the prune beats it. The sampling question Jiayi raised is already answered by this gate.
* **LoopAhead** (Oct 2026, [arXiv 2610.21594](https://arxiv.org/abs/2610.21594), code public). Adds a small trained drafter that proposes several future tokens, and uses deeper-loop feedback to pause conflicting branches. Lossless. Up to 7.82 times plain decoding; 16 to 37% over LoopSpec under sampling. By its Figure 3, on Ouro-1.4B LoopSpec with two proposals takes 1.14 calls per token and LoopAhead 0.65. Our best arm takes 1.19 (on different questions), and our pipeline's floor is 1.0. Its first figure shows Ouro-1.4B accuracy at each fixed loop depth, so fact 3 above is not new either.
* **Ouro** (Zhu et al., [arXiv 2510.25741](https://arxiv.org/abs/2510.25741)). Ships a learned per-token exit gate (stop when cumulative exit probability passes a threshold) and last-loop KV reuse. This is the baseline any exit rule on Ouro must beat, and we have not run it.
* **Huginn** (Geiping et al., NeurIPS 2025, [arXiv 2502.05171](https://arxiv.org/abs/2502.05171)). Zero-shot per-token exit on a recurrent-depth model with four criteria, including a latent-difference rule and argmax stability, and attention to the latest available KV entry of earlier tokens. Our KV-delta exit with slot aliasing is a variant of this.

So the two ingredients are both published: convergence-based exit (Ouro, Huginn) and intermediate-readout pruning (LoopSpec, LoopAhead). What neither LoopSpec nor LoopAhead does:

* **Lossy verification.** Both verify every token at the full depth. Nobody has combined a convergence exit with the pipeline.
* **Concurrent serving.** LoopSpec's server runs one request at a time (`loopspec_scheduler.py`: "External requests run one at a time"). LoopAhead lists it as a limitation: "Our evaluation uses one request per GPU ... Wider execution may also become less beneficial when the GPU is already busy."

## 3. What is dead

* DeltaExit as designed (KV-delta exit plus KV-delta prune on Ouro) as a paper. The signal fails its controls and the ingredients are published.
* Any single-request latency claim on Ouro. LoopAhead is already below our floor.
* "Top-1 pruning" as a contribution. It is LoopSpec's gate.

## 4. Two candidate papers

### A. Loop speculation under load (recommended first)

Claim to test: pipelined self-speculation buys latency with compute, and under concurrent load that trade inverts.

Why it might hold. Per output token, relative to plain decoding, LoopSpec spends 1.14 times the loop computations on Ouro and LoopAhead 1.91 times (LoopAhead's Figure 3; our own count for LoopSpec is 1.16). On Raven models LoopSpec reports a mean of 32 to 34 live branches per call with its gate (41 to 44 without); at its 4 to 6 times speedup over 32 loops that is roughly 6 to 8 times the compute of plain decoding per token. That last figure is arithmetic from their numbers, not a measurement. When one request has the GPU to itself the extra rows are nearly free. When many requests share it they are not.

What the paper would be: (1) a measurement of single-request speculation against batched plain decoding as concurrency grows; (2) a scheduler that batches branches from many requests and sets each request's speculation width from the load, moving between plain batching at one end and LoopSpec at the other; (3) readout pruning and convergence exit used as the tools that cut width. The claim is a throughput and latency frontier that dominates both ends.

What we already have: the LoopSpec port with per-lane control, pruning and exit; a batched looped engine on this branch (`vllm-rlt`, 32 and 64 slots) with latency evidence; the measurement and bootstrap tooling.

Risk: the multi-request scheduler is real engineering (the LoopSpec branch manager is per request). The LoopAhead authors named this as future work two months ago.

### B. Convergence-aware verification on deep-loop models

Claim to test: on Raven models (32 loops) most tokens converge long before loop 32, so verifying at convergence instead of at 32 shortens the pipeline and cuts the 32 to 34 live branches.

Why it might hold. LoopSpec reaches 4.5 to 6.8 times on Raven against a bound of 16 for a first proposal at depth 2, so there is 2.3 to 3.5 times of headroom, against 1.35 on Ouro.

Risk: it is lossy, so it needs accuracy on every benchmark, and it must beat "run Raven at a fixed lower loop count", which these models are trained to support. That is the same control that sank the Ouro result.

## 5. Gates, cheapest first

Predeclare each comparison in `DELTAEXIT_PIPELINE.md` or a new protocol file before running it. Record a failed gate before changing anything.

**Gate A0, about 2 days and under $10.** No new engine code.

* Measure time per batched call against the number of rows (1 to 256) for the Ouro recurrent role on the GPU.
* Run N concurrent clients (1, 2, 4, 8, 16, 32, 64) against a batched plain engine, and against the LoopSpec server. Report total tokens per second and per-request latency. First check whether the LoopSpec repo's own baseline server batches concurrent requests; if it does, use it so both sides share an engine, otherwise use `vllm-rlt` and say so.
* From the saved per-request ledgers (rows per call, calls per token) and the row-time curve, predict the throughput of LoopSpec, readout prune and exit if their rows were batched across requests.
* Pass: a load range where a width-limited variant is predicted to beat both plain batching and LoopSpec by 20% or more in throughput at equal or better latency. Fail otherwise, and record it.

**Gate B0, about 2 days and under $20.**

* Run unmodified LoopSpec (proposals at 2 and 8) and plain decoding on one Raven model, 100 validation questions. Save calls per token, rows per call, and the readout token at every even depth.
* Compute the depth at which each token's readout stops changing, the speed an oracle that verifies there would reach, and accuracy at fixed loop counts 8, 16, 24, 32.
* Pass: the oracle is 1.5 times LoopSpec or more, and no fixed loop count matches its accuracy at that speed. Fail otherwise.

**Decision.** Build whichever passes with the larger margin. If both fail, stop: this line does not make an ICML paper, and the options are a workshop note on the negative result or the deadline study already chosen in `NEXT_AGENT.md`.

**If a gate passes** (weeks 2 to 7): build (2 weeks); evaluate on LoopSpec's own benchmarks (GSM8K, MATH-500, BBH, HumanEval+, MBPP+), greedy and sampling, Ouro and one Raven model, against LoopSpec with two proposals and LoopAhead (2 weeks); write (1 week). The final benchmarks are read once, after the method is frozen on validation data.

## 6. Budget

Runpod balance $231.55 on 2026-12-04. Gates: under $30. A full evaluation is a guess of about 40 GPU-hours, $108 at $2.69/hr, so the budget covers one direction, not both. Ouro-1.4B does not need a 97 GB card; every speed comparison must stay on one GPU type.

## 7. Constraints that still bind

* Do not open the confirmation reserve. GSM8K test and MATH-500 are untouched and are not tuned on.
* Calibration for fitting, validation for choosing, then freeze and confirm.
* Predeclare the comparison before running it. Record a failed hypothesis before changing policy.
* Do not start a GPU unless the user says to. State the hourly price first. Stop it when the run ends.

## 8. Open items

* The GPU pod was deleted on 2026-12-04 and nothing is running or billing. The last 53 rows of the fixed-2 run were on its volume and are lost; they can be regenerated in a few minutes on any pod. Rebuilding the environment: clone LoopSpec at `41aa710`, apply `looped/loopspec_port/`, copy `scripts/loopspec_gpu/`.
* The draft reply to Jiayi (Gmail draft in thread "Results on Token Level Method") describes only the laptop results.
* `docs/slides_deltaexit_gpu.tex` compares against LoopSpec only and omits the random-halting and fixed-3 controls, at the user's request for that talk. The controls are in `DELTAEXIT_PIPELINE.md`.
