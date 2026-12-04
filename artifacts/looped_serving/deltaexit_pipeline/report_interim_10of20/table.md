Validation: 11 questions, epsilon 0.1, tau 0.9399. 95% intervals from 10,000 question-level bootstrap draws.

| Arm | Tokens | Steps per token | Cells per token | Wasted cells per token | Mean halt depth | Draft acceptance | Prune precision |
|---|---|---|---|---|---|---|---|
| B1 | 1749 | 4.000 (4.000 to 4.000) | 4.000 (4.000 to 4.000) | 0.000 (0.000 to 0.000) | 4.000 | — | — |
| B4 | 1749 | 1.305 (1.237 to 1.376) | 4.568 (4.433 to 4.706) | 0.568 (0.433 to 0.706) | 4.000 | 0.904 (0.880 to 0.927) | — |
| B5 | 1749 | 3.347 (3.301 to 3.393) | 3.347 (3.301 to 3.393) | 0.000 (0.000 to 0.000) | 3.347 | — | — |
| B9 | 1749 | 1.298 (1.212 to 1.405) | 3.839 (3.670 to 4.045) | 0.492 (0.338 to 0.683) | 3.347 | 0.881 (0.839 to 0.916) | — |
| B10 | 1749 | 1.329 (1.247 to 1.428) | 3.843 (3.670 to 4.050) | 0.496 (0.341 to 0.687) | 3.347 | 0.871 (0.831 to 0.904) | 0.100 (0.000 to 0.235) |
| B11 | 1749 | 1.306 (1.220 to 1.411) | 3.843 (3.670 to 4.050) | 0.496 (0.341 to 0.687) | 3.347 | 0.871 (0.831 to 0.904) | 0.100 (0.000 to 0.235) |
| readout | 1749 | 1.178 (1.125 to 1.240) | 3.536 (3.454 to 3.626) | 0.189 (0.126 to 0.261) | 3.347 | 0.877 (0.831 to 0.915) | 0.956 (0.929 to 0.992) |

| Difference | Steps per token | Cells per token | Wasted cells per token |
|---|---|---|---|
| B9 - B5 | -2.049 (-2.144 to -1.944) | +0.492 (+0.338 to +0.683) | +0.492 (+0.338 to +0.683) |
| B9 - B4 | -0.007 (-0.059 to +0.054) | -0.729 (-0.834 to -0.613) | -0.076 (-0.170 to +0.027) |
| B11 - B9 | +0.008 (+0.003 to +0.013) | +0.005 (-0.005 to +0.012) | +0.005 (-0.005 to +0.012) |
| B11 - B10 | -0.023 (-0.030 to -0.015) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| B10 - B9 | +0.031 (+0.021 to +0.041) | +0.005 (-0.005 to +0.012) | +0.005 (-0.005 to +0.012) |
| B11 - readout | +0.128 (+0.092 to +0.174) | +0.307 (+0.212 to +0.432) | +0.307 (+0.212 to +0.432) |
| readout - B9 | -0.120 (-0.168 to -0.085) | -0.302 (-0.427 to -0.209) | -0.302 (-0.427 to -0.209) |
| B4 - B1 | -2.695 (-2.763 to -2.624) | +0.568 (+0.433 to +0.706) | +0.568 (+0.433 to +0.706) |
| B5 - B1 | -0.653 (-0.699 to -0.607) | -0.653 (-0.699 to -0.607) | +0.000 (+0.000 to +0.000) |

Order agreement:
- B4 against B1: 11/11 questions identical in tokens and halt depths
- B9 against B5: 11/11 questions identical in tokens and halt depths
- B10 against B5: 11/11 questions identical in tokens and halt depths
- B11 against B5: 11/11 questions identical in tokens and halt depths
- readout against B5: 11/11 questions identical in tokens and halt depths

Replay against execution:
- B4: steps 11/11, prunes 11/11, restarts 11/11, cells within the replay bound 11/11
- B9: steps 11/11, prunes 11/11, restarts 11/11, cells within the replay bound 11/11
- B10: steps 11/11, prunes 11/11, restarts 11/11, cells within the replay bound 11/11
- B11: steps 11/11, prunes 11/11, restarts 11/11, cells within the replay bound 11/11
- readout: steps 11/11, prunes 11/11, restarts 11/11, cells within the replay bound 11/11

Held-out Stage 0: 11.9% of 1749 d1 drafts differ from the halt-depth readout. AUROC of the loop-2 delta: 0.539 (0.511 to 0.568); among tokens that do not halt at loop 2: 0.539 (0.511 to 0.568).
