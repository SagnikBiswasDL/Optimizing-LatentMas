Validation: 20 questions, epsilon 0.1, tau 0.9399. 95% intervals from 10,000 question-level bootstrap draws.

| Arm | Tokens | Steps per token | Cells per token | Wasted cells per token | Mean halt depth | Draft acceptance | Prune precision |
|---|---|---|---|---|---|---|---|
| B1 | 3180 | 4.000 (4.000 to 4.000) | 4.000 (4.000 to 4.000) | 0.000 (0.000 to 0.000) | 4.000 | — | — |
| B4 | 3180 | 1.332 (1.271 to 1.397) | 4.624 (4.502 to 4.754) | 0.624 (0.502 to 0.754) | 4.000 | 0.895 (0.873 to 0.916) | — |
| B5 | 3180 | 3.363 (3.315 to 3.417) | 3.363 (3.315 to 3.417) | 0.000 (0.000 to 0.000) | 3.363 | — | — |
| B9 | 3180 | 1.308 (1.239 to 1.386) | 3.883 (3.720 to 4.069) | 0.520 (0.391 to 0.669) | 3.363 | 0.880 (0.851 to 0.907) | — |
| B10 | 3180 | 1.338 (1.270 to 1.415) | 3.888 (3.724 to 4.075) | 0.525 (0.394 to 0.675) | 3.363 | 0.870 (0.841 to 0.896) | 0.086 (0.000 to 0.182) |
| B11 | 3180 | 1.316 (1.247 to 1.395) | 3.888 (3.724 to 4.075) | 0.525 (0.394 to 0.675) | 3.363 | 0.870 (0.841 to 0.896) | 0.086 (0.000 to 0.182) |
| readout | 3180 | 1.187 (1.144 to 1.235) | 3.560 (3.476 to 3.656) | 0.197 (0.148 to 0.252) | 3.363 | 0.872 (0.838 to 0.902) | 0.925 (0.900 to 0.954) |
| delta_readout | 3180 | 1.306 (1.237 to 1.385) | 3.878 (3.714 to 4.066) | 0.515 (0.384 to 0.665) | 3.363 | 0.880 (0.851 to 0.907) | 1.000 (0.000 to 1.000) |

| Difference | Steps per token | Cells per token | Wasted cells per token |
|---|---|---|---|
| B9 - B5 | -2.055 (-2.118 to -1.986) | +0.520 (+0.391 to +0.669) | +0.520 (+0.391 to +0.669) |
| B9 - B4 | -0.024 (-0.054 to +0.013) | -0.741 (-0.825 to -0.649) | -0.103 (-0.161 to -0.039) |
| B11 - B9 | +0.008 (+0.004 to +0.012) | +0.005 (-0.001 to +0.011) | +0.005 (-0.001 to +0.011) |
| B11 - B10 | -0.022 (-0.028 to -0.016) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| B10 - B9 | +0.030 (+0.022 to +0.039) | +0.005 (-0.001 to +0.011) | +0.005 (-0.001 to +0.011) |
| B11 - readout | +0.130 (+0.101 to +0.163) | +0.328 (+0.243 to +0.427) | +0.328 (+0.243 to +0.427) |
| readout - B9 | -0.121 (-0.155 to -0.092) | -0.323 (-0.421 to -0.239) | -0.323 (-0.421 to -0.239) |
| delta_readout - B9 | -0.002 (-0.004 to +0.000) | -0.005 (-0.009 to +0.000) | -0.005 (-0.009 to +0.000) |
| delta_readout - readout | +0.119 (+0.090 to +0.154) | +0.318 (+0.233 to +0.418) | +0.318 (+0.233 to +0.418) |
| B4 - B1 | -2.668 (-2.729 to -2.603) | +0.624 (+0.502 to +0.754) | +0.624 (+0.502 to +0.754) |
| B5 - B1 | -0.637 (-0.685 to -0.583) | -0.637 (-0.685 to -0.583) | +0.000 (+0.000 to +0.000) |

Order agreement:
- B4 against B1: 20/20 questions identical in tokens and halt depths
- B9 against B5: 20/20 questions identical in tokens and halt depths
- B10 against B5: 20/20 questions identical in tokens and halt depths
- B11 against B5: 20/20 questions identical in tokens and halt depths
- readout against B5: 20/20 questions identical in tokens and halt depths
- delta_readout against B5: 20/20 questions identical in tokens and halt depths

Replay against execution:
- B4: steps 20/20, prunes 20/20, restarts 20/20, cells within the replay bound 20/20
- B9: steps 20/20, prunes 20/20, restarts 20/20, cells within the replay bound 20/20
- B10: steps 20/20, prunes 20/20, restarts 20/20, cells within the replay bound 20/20
- B11: steps 20/20, prunes 20/20, restarts 20/20, cells within the replay bound 20/20
- readout: steps 20/20, prunes 20/20, restarts 20/20, cells within the replay bound 20/20
- delta_readout: steps 20/20, prunes 20/20, restarts 20/20, cells within the replay bound 20/20

Held-out Stage 0: 12.0% of 3180 d1 drafts differ from the halt-depth readout. AUROC of the loop-2 delta: 0.549 (0.526 to 0.571); among tokens that do not halt at loop 2: 0.549 (0.526 to 0.571).
