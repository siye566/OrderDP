"""Render captured console output as terminal-style screenshots.

Usage:
    python docs/make_terminal_shots.py
Reads:
    docs/logs/*.txt
Writes:
    docs/images/shot_<name>.png
"""
from __future__ import annotations

import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, "docs", "logs")
IMGS = os.path.join(ROOT, "docs", "images")
os.makedirs(IMGS, exist_ok=True)


def render(name: str, title: str, max_lines: int = 26) -> str:
    src = os.path.join(LOGS, name + ".txt")
    if not os.path.exists(src):
        raise FileNotFoundError(src)
    raw = open(src, encoding="utf-8").read().replace("\r", "").splitlines()
    lines = []
    for line in raw:
        if len(line) <= 118:
            lines.append(line)
        else:
            lines.extend(textwrap.wrap(line, 118) or [""])
    lines = lines[:max_lines]
    n = max(len(lines), 4)
    fig_h = 0.24 * n + 0.9
    fig, ax = plt.subplots(figsize=(13.2, fig_h), dpi=150)
    fig.patch.set_facecolor("#0C0C0C")
    ax.set_facecolor("#0C0C0C")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # window title bar
    ax.add_patch(plt.Rectangle((0, 0.92), 1, 0.08, color="#1F1F1F"))
    ax.text(0.01, 0.96, title, color="#D4D4D4", fontsize=9.5, va="center")
    for i, line in enumerate(lines):
        color = "#D4D4D4"
        if line.startswith("[agent]"):
            color = "#4FC1FF"
        elif "FINAL" in line or "ALL_FORMULA" in line or "saved:" in line:
            color = "#6A9955"
        elif "Warning" in line or "WARN" in line:
            color = "#DCDCAA"
        elif line.startswith("$") or line.startswith(">"):
            color = "#CE9178"
        y = 0.885 - i * (0.86 / max(n, 1))
        ax.text(0.012, y, line if line else " ", color=color, fontsize=8.6,
                family="sans-serif", va="top", ha="left")
    out = os.path.join(IMGS, f"shot_{name}.png")
    fig.savefig(out, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print("saved", out)
    return out


if __name__ == "__main__":
    render("verify_formula", "powershell - OrderDP formula verification")
    render("cifar10_compare", "powershell - OrderDP / SC-OrderDP CIFAR-10 CPU comparison")
    render("agent_run", "powershell - python -m agent.run")
