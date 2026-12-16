"""Generate result figures from JSON logs in results/pytorch/.

Usage:
    python docs/make_results_plots.py
Outputs:
    results/pytorch/curve_imbalanced.png
    results/pytorch/verify_formula.png
    results/pytorch/cifar10_compare.png (if CIFAR results exist)
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "pytorch")


def load(name):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def plot_curves():
    imbalanced = {
        "full-data baseline": load("imb10_full.json"),
        "OrderDP (s=0.5|D|, q=0.6s)": load("imb10_orderdp.json"),
        "SC-OrderDP (ours)": load("imb10_sc_orderdp.json"),
    }
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=170)
    # (a) accuracy
    ax = axes[0]
    for label, data in imbalanced.items():
        if not data: continue
        ep = [h["epoch"] for h in data["history"]]
        acc = [h["test_acc"] * 100 for h in data["history"]]
        ax.plot(ep, acc, marker="o", ms=4, label=label)
    ax.set_xlabel("epoch"); ax.set_ylabel("test accuracy (%)")
    ax.set_title("(a) 合成不平衡数据：测试精度 (10 epochs)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    # (b) worst-class accuracy
    ax = axes[1]
    for label, data in imbalanced.items():
        if not data: continue
        ep = [h["epoch"] for h in data["history"]]
        w = [h["worst_class_acc"] * 100 for h in data["history"]]
        ax.plot(ep, w, marker="s", ms=4, label=label)
    ax.set_xlabel("epoch"); ax.set_ylabel("worst-class accuracy (%)")
    ax.set_title("(b) 最差类精度")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    # (c) gradient norm stability
    ax = axes[2]
    for label, data in imbalanced.items():
        if not data: continue
        ep = [h["epoch"] for h in data["history"]]
        g = [h["grad_norm"] for h in data["history"]]
        ax.plot(ep, g, marker="^", ms=4, label=label)
    ax.set_xlabel("epoch"); ax.set_ylabel("mean grad norm")
    ax.set_title("(c) 训练梯度范数")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    out1 = os.path.join(RES, "curve_imbalanced.png")
    fig.savefig(out1, bbox_inches="tight")
    plt.close(fig)
    print("saved", out1)


def plot_formula():
    data = load("verify_formula.json")
    if not data:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), dpi=170)
    mc = data["monte_carlo_selection_probability"]
    ax = axes[0]
    j = np.arange(1, mc["n"] + 1)
    ax.plot(j, mc["gamma"], label=r"Eq.(3) $\gamma_j$ closed form", lw=2)
    ax.bar(j, mc["monte_carlo_prob"], alpha=0.45, label="Monte Carlo P((j)∈Q)")
    ax.set_xlabel("loss rank j"); ax.set_ylabel("selection probability")
    ax.set_title("式(3)权重与蒙特卡洛入选概率对照")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1]
    ub = data["unbiasedness_theorem1"]
    labels = [f"w{i}" for i in range(len(ub["grad_Lq"]))]
    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, ub["grad_full_L"], w, label="∇L (full data)")
    ax.bar(x, ub["grad_Lq"], w, label="∇L_q (Eq.3 surrogate)")
    ax.bar(x + w, ub["mc_mean_g_tilde"], w, label="E[g_tilde] (MC, 50000 trials)")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_title("Theorem 1：剪枝子梯度期望 = 替代目标梯度")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(RES, "verify_formula.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def plot_cifar():
    full = load("cifar10_full.json")
    od = load("cifar10_orderdp.json")
    sc = load("cifar10_sc_orderdp.json")
    if not (full or od or sc):
        return
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.3), dpi=170)
    pairs = [("full-data", full), ("OrderDP", od), ("SC-OrderDP", sc)]
    ax = axes[0]
    for label, d in pairs:
        if not d: continue
        ep = [h["epoch"] for h in d["history"]]
        ax.plot(ep, [h["test_acc"] * 100 for h in d["history"]], marker="o", label=label)
    ax.set_xlabel("epoch"); ax.set_ylabel("test accuracy (%)")
    ax.set_title("CIFAR-10 子集测试精度"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax = axes[1]
    names = [l for l, d in pairs if d]
    seen = [d["total_samples_processed"] for _, d in pairs if d]
    bars = ax.bar(names, seen, color=["#4472C4", "#ED7D31", "#70AD47"][:len(names)])
    for b, v in zip(bars, seen):
        ax.text(b.get_x() + b.get_width() / 2, v, str(v), ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("total forward samples processed")
    ax.set_title("同等 epoch 下的样本前向总量（剪枝加速依据）")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    out = os.path.join(RES, "cifar10_compare.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    plot_curves()
    plot_formula()
    plot_cifar()
