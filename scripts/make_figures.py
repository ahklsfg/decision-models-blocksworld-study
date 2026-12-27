"""Draw the figures in STUDY.md from docs/study_numbers.json and the Phase 5 systems.csv (no API calls)."""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures"
N = json.loads((ROOT / "docs/study_numbers.json").read_text(encoding="utf-8"))
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
NAMES = {"llm": "DeepSeek, reasoning off", "jev": "Jev", "gemini": "Gemini Decision", "logprob": "Logprob judge"}


def bars(ax, labels, values, colors, xmax):
    y = range(len(labels))[::-1]
    ax.barh(list(y), values, height=0.55, color=colors, zorder=2)
    for i, v in zip(y, values):
        ax.text(v + xmax * 0.015, i, str(v), va="center", fontsize=9, color=INK, zorder=4,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
    ax.set_yticks(list(y), labels)
    ax.set_xlim(0, xmax)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(length=0)


def ref(ax, x, text):
    ax.axvline(x, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=3)
    ax.text(x, 1.01, text, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5, color=MUTED)


def fig_lookahead():
    conds = [("none", "No lookahead"), ("exact", "Exact"), ("llm", "Written by DeepSeek"), ("corrupt25", "25% corrupted"),
             ("corrupt50", "50% corrupted"), ("corrupt100", "100% corrupted"), ("swap", "Best and worst swapped")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    chance = N["phase3_random_legal"] * 20
    for ax, ev, color in zip(axes, ("jev", "gemini", "logprob"), (BLUE, ORANGE, AQUA)):
        bars(ax, [c[1] for c in conds], [N["phase3_all20"][ev][c[0]][0] for c in conds], color, 20)
        ref(ax, chance, f"chance {chance:.1f}")
        ax.set_title(NAMES[ev], loc="left", fontsize=11, color=INK, pad=20)
        ax.set_xlabel("optimal picks out of 20")
        ax.set_xticks([0, 5, 10, 15, 20])
    fig.tight_layout()
    fig.savefig(OUT / "fig1_lookahead_quality.png", dpi=170)


def fig_systems():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), sharey=True)
    p5 = N["phase5"]
    for ax, pool in zip(axes, ("original", "diverse")):
        g = p5[pool]["systems"]
        labels = ["A. Direct, reasoning on", "B. Direct, reasoning off", "C. Self-selection", "D. Jev selects", "E. Gemini selects", "F. Logprob judge selects"]
        vals = [p5["A_direct_on"], p5["B_direct_off"]] + [g[e]["none"][0] for e in ("llm", "jev", "gemini", "logprob")]
        bars(ax, labels, vals, [GRAY, GRAY, BLUE, BLUE, BLUE, BLUE], 12.8)
        ref(ax, p5[pool]["oracle"], "pool ceiling 8")
        ref(ax, p5[pool]["random_expected"], f"random {p5[pool]['random_expected']}")
        ax.set_title(f"{pool.capitalize()} candidate prompt", loc="left", fontsize=11, pad=20)
        ax.set_xlabel("optimal decisions out of 12")
        ax.set_xticks([0, 2, 4, 6, 8, 10, 12])
    fig.tight_layout()
    fig.savefig(OUT / "fig2_reasoning_off_systems.png", dpi=170)


def fig_cost():
    rows = list(csv.DictReader((ROOT / "results/live/dev_hard_reasoning_off/summaries/systems.csv").open(encoding="utf-8")))
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    groups = {"Direct answer (A, B)": ([], [], GRAY), "Self-selection (C)": ([], [], ORANGE), "External selector (D, E, F)": ([], [], BLUE)}
    for r in rows:
        cost = float(r["go_list_usd"] or 0) + float(r["openrouter_usd"] or 0)
        k = "Direct answer (A, B)" if r["system"] in "AB" else "Self-selection (C)" if r["system"] == "C" else "External selector (D, E, F)"
        groups[k][0].append(cost * 1000)
        groups[k][1].append(int(r["optimal"]))
        if r["system"] in "AB":
            ax.annotate({"A": "A. reasoning on", "B": "B. reasoning off"}[r["system"]], (cost * 1000, int(r["optimal"])), xytext=(0, 9),
                        textcoords="offset points", ha="center", fontsize=9.5)
    for k, (x, y, c) in groups.items():
        ax.scatter(x, y, s=62, color=c, edgecolor="white", linewidth=1.3, label=k, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50], ["$0.0005", "$0.001", "$0.002", "$0.005", "$0.01", "$0.02", "$0.05"])
    ax.minorticks_off()
    ax.set_xlim(0.38, 62)
    ax.set_ylim(0, 13.2)
    ax.set_yticks([0, 2, 4, 6, 8, 10, 12])
    ax.grid(color=GRID, lw=0.8, zorder=0)
    ax.tick_params(length=0)
    ax.set_xlabel("list-price cost of the complete system for 12 states (log scale)")
    ax.set_ylabel("optimal decisions out of 12")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_cost_vs_accuracy.png", dpi=170)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_lookahead()
    fig_systems()
    fig_cost()
    print("wrote", *(p.name for p in sorted(OUT.glob("*.png"))))
