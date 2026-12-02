"""Figures for the README: tie rate vs pool size, and accuracy vs measured cost.

Colors are the first two slots of a CVD-validated categorical palette (blue #2a78d6, orange
#eb6834), one per judge, in fixed order. Text stays in neutral ink.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .analyze import boot_ci

JUDGE_COLORS = ["#2a78d6", "#eb6834"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# readable label + offset per method; pointwise and P(yes) share an x, so one labels above and one below
SHORT = {"pointwise": ("pointwise", (7, 4, "left")), "pointwise_pyes": ("pointwise + P(yes)", (7, -12, "left")),
         "flashbon": ("Flash-BoN", (7, 4, "left")), "rr1": ("round-robin, 1 order", (7, -10, "left")),
         "rr2": ("round-robin, 2 orders", (7, 4, "left"))}


def tie_curve(judge_dir: Path, sizes=(2, 4, 8, 16)) -> dict[int, tuple[float, float, float]]:
    """P(>=2 candidates share the top pointwise score) using only the first n samples.
    Samples are i.i.d. draws scored by independent calls, so a prefix is a valid pool of n.
    Needs no execution labels, so it uses every task the judge scored."""
    per_task: dict[str, dict[int, list[float]]] = {}
    for line in (judge_dir / "selection.jsonl").read_text().splitlines():
        rec = json.loads(line)
        pw = {int(k): (v["score"] if v["score"] is not None else 0) for k, v in rec["pointwise"].items()}
        for n in sizes:
            s = [pw[i] for i in range(n) if i in pw]
            if len(s) == n:
                per_task.setdefault(rec["task_id"], {}).setdefault(n, []).append(float(s.count(max(s)) >= 2))
    return {n: boot_ci(np.array([np.mean(v[n]) for v in per_task.values() if n in v])) for n in sizes}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_tie_curve(judge_dirs: list[Path], out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=200)
    for jd, c in zip(judge_dirs, JUDGE_COLORS):
        cur = tie_curve(jd)
        ns = sorted(cur)
        m = [100 * cur[n][0] for n in ns]
        lo = [100 * cur[n][1] for n in ns]
        hi = [100 * cur[n][2] for n in ns]
        ax.fill_between(ns, lo, hi, color=c, alpha=0.15, linewidth=0)
        ax.plot(ns, m, color=c, linewidth=2, marker="o", markersize=5, label=jd.name)
        ax.annotate(jd.name, (ns[-1], m[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.axhline(80, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate("Flash-BoN, images: >80%", (2, 80), xytext=(0, 4), textcoords="offset points",
                fontsize=8, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16], ["2", "4", "8", "16"])
    ax.set_ylim(0, 100)
    ax.set_xlabel("candidates per task (N)", color=INK2, fontsize=9)
    ax.set_ylabel("tasks with a tie at the top (%)", color=INK2, fontsize=9)
    ax.set_title("How often the pointwise 8B judge ties at the top", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_accuracy_cost(rows: dict[str, list[tuple[str, float, float, float, float]]], out: Path):
    """rows[judge] = [(method, wall_s, acc, lo, hi), ...]; one panel per judge (small multiples)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(rows), figsize=(5.2 * len(rows), 3.8), dpi=200, sharey=True,
                             squeeze=False)
    for ax, (judge, pts), c in zip(axes[0], rows.items(), JUDGE_COLORS):
        for name, w, acc, lo, hi in pts:
            label, (dx, dy, ha) = SHORT.get(name, (name, (6, 4, "left")))
            ax.errorbar([w], [100 * acc], yerr=[[100 * (acc - lo)], [100 * (hi - acc)]], fmt="o",
                        color=c, markersize=6, elinewidth=1.2, capsize=0)
            ax.annotate(label, (w, 100 * acc), xytext=(dx, dy), textcoords="offset points",
                        fontsize=8, color=INK, ha=ha)
        ax.set_title(f"judge: {judge}", loc="left", fontsize=10, color=INK)
        ax.set_xlabel("measured judge wall-clock per task (s)", color=INK2, fontsize=9)
        _style(ax)
    axes[0][0].set_ylabel("selected program passes (%)", color=INK2, fontsize=9)
    fig.suptitle("Tasks whose top tie mixes passing and failing programs", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
