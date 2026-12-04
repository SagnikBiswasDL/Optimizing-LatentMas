"""Figures for docs/slides_deltaexit_gpu.tex. Reads the G3 report; writes PNGs into docs/figs."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "artifacts/looped_serving/deltaexit_pipeline/gpu/report"
FIGS = ROOT / "docs/figs"
BLUE, GREY, ORANGE, LIGHT = "#2b6cb0", "#8a8f98", "#dd6b20", "#e2e8f0"
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False})


def concept():
    tokens = ["The", "answer", "is", "x", "=", "42"]
    depths = [2, 3, 2, 4, 3, 3]  # illustrative
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, title, halts in (
        (axes[0], "Standard: all 4 loops", [4] * 6),
        (axes[1], "Early exit: stop when KV settles", depths),
    ):
        for i, (tok, halt) in enumerate(zip(tokens, halts)):
            for loop in range(1, 5):
                done = loop <= halt
                ax.add_patch(Rectangle((i + 0.06, loop - 0.94), 0.88, 0.88, facecolor=BLUE if done else LIGHT,
                                       edgecolor="white", hatch=None if done else "//", linewidth=0))
                if not done:
                    ax.text(i + 0.5, loop - 0.5, "reuse", ha="center", va="center", fontsize=11, color="#4a5568")
            ax.text(i + 0.5, -0.3, tok, ha="center", va="center", fontsize=15)
        ax.set_xlim(0, 6)
        ax.set_ylim(-0.6, 4.05)
        ax.set_yticks([0.5, 1.5, 2.5, 3.5])
        ax.set_yticklabels(["loop 1", "loop 2", "loop 3", "loop 4"])
        ax.set_xticks([])
        ax.tick_params(length=0)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_title(title, fontsize=17)
    fig.tight_layout()
    fig.savefig(FIGS / "deltaexit_concept.png", dpi=200)


def results():
    data = json.loads((REPORT / "g3.json").read_text())
    arms, speed = data["arms"], data["speed_ratios"]
    rows = [
        ("loopspec", "LoopSpec (all 4 loops)", GREY),
        ("B9", "Early exit", BLUE),
        ("readout", "Early exit + top-1 pruning", BLUE),
    ][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.9), sharey=True)
    ys = range(len(rows))
    colors = [c for _, _, c in rows]
    acc = [100 * arms[key]["accuracy"] for key, _, _ in rows]
    lo = [100 * (arms[key]["accuracy"] - arms[key]["accuracy_ci"][0]) for key, _, _ in rows]
    hi = [100 * (arms[key]["accuracy_ci"][1] - arms[key]["accuracy"]) for key, _, _ in rows]
    axes[0].barh(ys, acc, xerr=[lo, hi], color=colors, capsize=4, height=0.65)
    for y, value in zip(ys, acc):
        axes[0].text(3, y, f"{value:.1f}%", va="center", color="white", fontweight="bold")
    axes[0].set_xlim(0, 85)
    axes[0].set_xlabel("accuracy (%)")
    axes[0].set_title("Accuracy: unchanged", fontsize=16)
    axes[0].set_yticks(list(ys))
    axes[0].set_yticklabels([label for _, label, _ in rows])

    ratio, rlo, rhi = [], [], []
    for key, _, _ in rows:
        if key == "loopspec":
            ratio.append(1.0); rlo.append(0.0); rhi.append(0.0)
            continue
        entry = speed[f"{key}/loopspec"]
        ratio.append(entry["tok_s_ratio"])
        rlo.append(entry["tok_s_ratio"] - entry["ci"][0])
        rhi.append(entry["ci"][1] - entry["tok_s_ratio"])
    axes[1].barh(ys, ratio, xerr=[rlo, rhi], color=colors, capsize=4, height=0.65)
    for y, value in zip(ys, ratio):
        axes[1].text(0.908, y, f"{value:.2f}x", va="center", color="white", fontweight="bold")
    axes[1].axvline(1.0, color="black", linewidth=0.8)
    axes[1].set_xlim(0.9, 1.18)
    axes[1].set_xlabel("tokens/s relative to LoopSpec")
    axes[1].set_title("Decode speed", fontsize=16)
    fig.tight_layout()
    fig.savefig(FIGS / "deltaexit_results.png", dpi=200)


def prune():
    # Speed run (20 questions x 160 tokens x 5 repeats): prunes that removed a guess that was in fact wrong.
    rows = [("KV change is large", 3, 33, GREY), ("Top-1 token\nhas changed", 362, 400, BLUE)]
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for i, (label, right, total, color) in enumerate(rows):
        ax.bar(i, 100 * right / total, color=color, width=0.55)
        ax.text(i, 100 * right / total + 3, f"{right} of {total}", ha="center", fontsize=15)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([label for label, *_ in rows])
    ax.set_ylim(0, 110)
    ax.set_ylabel("discarded guesses that\nwere really wrong (%)")
    fig.tight_layout()
    fig.savefig(FIGS / "deltaexit_prune.png", dpi=200)


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or ["concept", "results", "prune"]:
        {"concept": concept, "results": results, "prune": prune}[name]()
