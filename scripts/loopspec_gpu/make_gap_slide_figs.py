"""Figures for docs/slides_gap_pruning.tex. Reads the G5 report and Stage 0b; writes PNGs into docs/figs."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
GPU = ROOT / "artifacts/looped_serving/deltaexit_pipeline/gpu"
FIGS = ROOT / "docs/figs"
BLUE, GREY, ORANGE = "#2b6cb0", "#8a8f98", "#dd6b20"
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False})


def results():
    data = json.loads((GPU / "report/g5.json").read_text())
    arms, speed = data["arms"], data["speed_ratios"]
    rows = [
        ("loopspec", "LoopSpec (4 loops)", GREY),
        ("B9", "Early exit", BLUE),
        ("gap", "Gap prune", BLUE),
        ("gap_settled", "Gap + settled prune", ORANGE),
        ("exit_gap", "Early exit + gap prune", BLUE),
        ("exit_gap_settled", "Early exit + gap + settled", ORANGE),
    ][::-1]
    fig, ax = plt.subplots(figsize=(10, 3.9))
    for y, (key, _, color) in enumerate(rows):
        if key == "loopspec":
            ratio, err = 1.0, None
        else:
            entry = speed[f"{key}/loopspec"]
            ratio = entry["tok_s_ratio"]
            err = [[ratio - entry["ci"][0]], [entry["ci"][1] - ratio]]
        ax.barh(y, ratio, xerr=err, color=color, capsize=4, height=0.68)
        ax.text(0.905, y, f"{ratio:.2f}x", va="center", color="white", fontweight="bold")
        ax.text(1.168, y, f"{arms[key]['correct']} of 200 correct", va="center", fontsize=13, color="#4a5568")
    ax.axvline(1.0, color="black", linewidth=0.8)
    ax.set_xlim(0.9, 1.25)
    ax.set_xticks([0.9, 1.0, 1.1])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([label for _, label, _ in rows])
    ax.set_xlabel("tokens/s relative to LoopSpec")
    fig.tight_layout()
    fig.savefig(FIGS / "gap_results.png", dpi=200)


def gate():
    data = json.loads((GPU / "report/g5.json").read_text())
    arms, speed = data["arms"], data["speed_ratios"]
    groups = [("No exit", "gap", "gap_settled"), ("With early exit", "exit_gap", "exit_gap_settled")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    width = 0.36
    for i, (_, fixed, gated) in enumerate(groups):
        for offset, key, color in ((-width / 2, fixed, BLUE), (width / 2, gated, ORANGE)):
            entry = arms[key]
            value = entry["harmful_switches_per_1000_tokens"]
            lo, hi = entry["harmful_switches_per_1000_tokens_ci"]
            axes[0].bar(i + offset, value, width, yerr=[[value - lo], [hi - value]], color=color, capsize=4)
            axes[0].text(i + offset, hi + 0.5, f"{value:.1f}", ha="center", fontsize=14)
            ratio = speed[f"{key}/loopspec"]
            axes[1].bar(i + offset, ratio["tok_s_ratio"], width, color=color, capsize=4,
                        yerr=[[ratio["tok_s_ratio"] - ratio["ci"][0]], [ratio["ci"][1] - ratio["tok_s_ratio"]]])
            axes[1].text(i + offset, ratio["ci"][1] + 0.006, f"{ratio['tok_s_ratio']:.2f}x", ha="center", fontsize=14)
    for ax in axes:
        ax.set_xticks([0, 1])
        ax.set_xticklabels([name for name, *_ in groups])
    axes[0].set_ylim(0, 18)
    axes[0].set_ylabel("harmful switches\nper 1,000 tokens")
    axes[0].set_title("Harmful switches: 30% fewer", fontsize=16)
    axes[1].set_ylim(0.95, 1.2)
    axes[1].axhline(1.0, color="black", linewidth=0.8)
    axes[1].set_ylabel("tokens/s relative\nto LoopSpec")
    axes[1].set_title("Speed: no change", fontsize=16)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)]
    axes[0].legend(handles, ["gap only", "gap + settled"], frameon=False, fontsize=13, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGS / "gap_gate.png", dpi=200)


def signal():
    data = json.loads((GPU / "runs/g5/g5_stage0b.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True, gridspec_kw={"width_ratios": [1.5, 1]})
    bins = data["harmful_by_gap"]
    labels = ["0", ".125", ".25-.5", ".5-1", "1-2", "2-4", "4+"]
    axes[0].bar(range(len(bins)), [100 * b["harmful_share"] for b in bins], color=BLUE, width=0.7)
    axes[0].set_xticks(range(len(bins)))
    axes[0].set_xticklabels(labels, fontsize=12)
    axes[0].set_xlabel("logit gap at the switch")
    axes[0].set_ylabel("switches that are\nharmful (%)")
    axes[0].set_title("Logit gap: predicts it", fontsize=16)
    thirds = data["harmful_by_delta_third"]
    axes[1].bar(range(3), [100 * t["harmful_share"] for t in thirds], color=ORANGE, width=0.55)
    for i, t in enumerate(thirds):
        axes[1].text(i, 100 * t["harmful_share"] + 1.5, f"{100 * t['harmful_share']:.0f}%", ha="center", fontsize=14)
    axes[1].set_xticks(range(3))
    axes[1].set_xticklabels(["low", "middle", "high"])
    axes[1].set_xlabel("KV change at the switch")
    axes[1].set_title("KV change: does not", fontsize=16)
    fig.tight_layout()
    fig.savefig(FIGS / "gap_signal.png", dpi=200)


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["results", "gate", "signal"]:
        {"results": results, "gate": gate, "signal": signal}[name]()
