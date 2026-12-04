Validation: 16 questions, epsilon 0.1, tau 0.9399. 95% intervals from 10,000 question-level bootstrap draws.

| Arm | Tokens | Steps per token | Cells per token | Wasted cells per token | Mean halt depth | Draft acceptance | Prune precision |
|---|---|---|---|---|---|---|---|
| B1 | 2544 | 4.000 (4.000 to 4.000) | 4.000 (4.000 to 4.000) | 0.000 (0.000 to 0.000) | 4.000 | — | — |
| B4 | 2544 | 1.294 (1.238 to 1.350) | 4.546 (4.436 to 4.660) | 0.546 (0.436 to 0.660) | 4.000 | 0.908 (0.889 to 0.926) | — |
| B5 | 2544 | 3.333 (3.289 to 3.377) | 3.333 (3.289 to 3.377) | 0.000 (0.000 to 0.000) | 3.333 | — | — |
| B9 | 2544 | 1.272 (1.204 to 1.353) | 3.780 (3.636 to 3.944) | 0.447 (0.325 to 0.593) | 3.333 | 0.892 (0.860 to 0.920) | — |
| B10 | 2544 | 1.301 (1.235 to 1.379) | 3.784 (3.637 to 3.948) | 0.451 (0.328 to 0.598) | 3.333 | 0.883 (0.851 to 0.909) | 0.111 (0.000 to 0.231) |
| B11 | 2544 | 1.279 (1.211 to 1.360) | 3.784 (3.637 to 3.948) | 0.451 (0.328 to 0.598) | 3.333 | 0.883 (0.851 to 0.909) | 0.111 (0.000 to 0.231) |
| readout | 2544 | 1.164 (1.122 to 1.212) | 3.504 (3.429 to 3.582) | 0.171 (0.122 to 0.228) | 3.333 | 0.887 (0.852 to 0.917) | 0.948 (0.925 to 0.977) |
| delta_readout | 2544 | 1.270 (1.201 to 1.352) | 3.774 (3.627 to 3.940) | 0.441 (0.318 to 0.590) | 3.333 | 0.892 (0.860 to 0.920) | 1.000 (0.000 to 1.000) |

| Difference | Steps per token | Cells per token | Wasted cells per token |
|---|---|---|---|
| B9 - B5 | -2.061 (-2.132 to -1.982) | +0.447 (+0.325 to +0.593) | +0.447 (+0.325 to +0.593) |
| B9 - B4 | -0.021 (-0.059 to +0.024) | -0.766 (-0.857 to -0.670) | -0.099 (-0.169 to -0.020) |
| B11 - B9 | +0.007 (+0.003 to +0.011) | +0.004 (-0.004 to +0.010) | +0.004 (-0.004 to +0.010) |
| B11 - B10 | -0.021 (-0.027 to -0.015) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |
| B10 - B9 | +0.028 (+0.020 to +0.037) | +0.004 (-0.004 to +0.010) | +0.004 (-0.004 to +0.010) |
| B11 - readout | +0.116 (+0.088 to +0.151) | +0.279 (+0.204 to +0.375) | +0.279 (+0.204 to +0.375) |
| readout - B9 | -0.108 (-0.144 to -0.081) | -0.276 (-0.370 to -0.201) | -0.276 (-0.370 to -0.201) |
| delta_readout - B9 | -0.002 (-0.005 to +0.000) | -0.006 (-0.012 to +0.000) | -0.006 (-0.012 to +0.000) |
| delta_readout - readout | +0.106 (+0.078 to +0.142) | +0.270 (+0.194 to +0.366) | +0.270 (+0.194 to +0.366) |
| B4 - B1 | -2.706 (-2.762 to -2.650) | +0.546 (+0.436 to +0.660) | +0.546 (+0.436 to +0.660) |
| B5 - B1 | -0.667 (-0.711 to -0.623) | -0.667 (-0.711 to -0.623) | +0.000 (+0.000 to +0.000) |

Order agreement:
- B4 against B1: 16/16 questions identical in tokens and halt depths
- B9 against B5: 16/16 questions identical in tokens and halt depths
- B10 against B5: 16/16 questions identical in tokens and halt depths
- B11 against B5: 16/16 questions identical in tokens and halt depths
- readout against B5: 16/16 questions identical in tokens and halt depths
- delta_readout against B5: 16/16 questions identical in tokens and halt depths

Replay against execution:
- B4: steps 16/16, prunes 16/16, restarts 16/16, cells within the replay bound 16/16
- B9: steps 16/16, prunes 16/16, restarts 16/16, cells within the replay bound 16/16
- B10: steps 16/16, prunes 16/16, restarts 16/16, cells within the replay bound 16/16
- B11: steps 16/16, prunes 16/16, restarts 16/16, cells within the replay bound 16/16
- readout: steps 16/16, prunes 16/16, restarts 16/16, cells within the replay bound 16/16
- delta_readout: steps 16/16, prunes 16/16, restarts 16/16, cells within the replay bound 16/16

Held-out Stage 0: 10.8% of 2544 d1 drafts differ from the halt-depth readout. AUROC of the loop-2 delta: 0.545 (0.519 to 0.571); among tokens that do not halt at loop 2: 0.545 (0.519 to 0.571).
