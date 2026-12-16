"""Draw the OrderDP paper method flowchart with innovation points marked.

Outputs:
    docs/images/orderdp_flowchart.png
    docs/images/orderdp_flowchart.svg
"""
from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")
os.makedirs(OUT, exist_ok=True)


def box(ax, x, y, w, h, text, fc="#FFFFFF", ec="#1f4e79", lw=1.8, fs=10, color="#111111",
        weight="normal", z=3, ls="-"):
    p = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                       linewidth=lw, edgecolor=ec, facecolor=fc, linestyle=ls, zorder=z)
    ax.add_patch(p)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=color, weight=weight,
            zorder=z + 1, linespacing=1.45)


def arrow(ax, x1, y1, x2, y2, text="", color="#1f4e79", lw=1.8, fs=9, rad=0.0,
          tpos=0.5, toff=(0, 0.22), ls="-"):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=15,
                        linewidth=lw, color=color, zorder=2, linestyle=ls,
                        connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(a)
    if text:
        xm = x1 + (x2 - x1) * tpos + toff[0]
        ym = y1 + (y2 - y1) * tpos + toff[1]
        ax.text(xm, ym, text, ha="center", va="center", fontsize=fs, color=color,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.95), zorder=5)


def main():
    fig, ax = plt.subplots(figsize=(17.2, 10.4), dpi=170)
    ax.set_xlim(0, 17.2)
    ax.set_ylim(0, 10.4)
    ax.axis("off")

    ax.text(8.6, 10.05, "OrderDP（ICLR 2026）方法流程图 与 创新点标注",
            ha="center", va="center", fontsize=19, weight="bold", color="#1f4e79")
    ax.text(8.6, 9.62,
            "蓝框/黑字 = 论文原方法（Algorithm 1 / Eq.3-6 / Fig.2）；红虚线框+金色标签 = Agent 查新后提出的改进点（SC-OrderDP，I1–I6）",
            ha="center", va="center", fontsize=10.5, color="#444444")

    # ---------- original OrderDP pipeline (y = 7.15) ----------
    y0 = 7.15
    box(ax, 1.55, y0, 2.25, 1.55,
        "完整训练集 D\n$|D|=n$\n初始评分 $H_1(\\theta_1,z_i)$\n(逐样本损失)", fc="#EAF1FB", fs=10.5)
    box(ax, 4.85, y0, 2.65, 1.55,
        "Step 1 有序选择\n(Algorithm 1 L3-5)\n均匀随机抽候选池\n$S_t\\subset D,\\ |S_t|=s$（探索）", fs=10)
    box(ax, 7.75, y0, 2.35, 1.55,
        "按评分排序取 Top-q\n(Algorithm 1 L4-5)\n$Q_t=\\arg\\max_{|Q|=q}\\sum_{i\\in Q}H_t$\n$|Q_t|=q$（利用）", fs=10)
    box(ax, 10.55, y0, 2.35, 1.55,
        "Step 2 动态训练\n(Algorithm 1 L7-9)\n$\\tilde g_t\\in\\partial L_{Q_t}(\\theta_t)$\n$=\\frac{1}{q}\\sum_{i\\in Q_t}\\nabla L_i$", fs=10)
    box(ax, 13.55, y0, 2.85, 1.55,
        "参数更新 + 评分刷新\n(Algorithm 1 L9,L11)\n$\\theta_{t+1}=\\theta_t-\\eta_t\\tilde g_t$\n仅 $i\\in Q_t$: $H_{t+1}=L_i$", fs=10)
    box(ax, 15.95, y0, 1.65, 1.55, "保留子集 $Q_t$\n用于本轮\n前向/反传", fc="#E2EFDA", fs=10)

    arrow(ax, 2.68, y0, 3.5, y0, "D", fs=9, toff=(0, 0.28))
    arrow(ax, 6.18, y0, 6.55, y0, "$H_t$", fs=9, toff=(0, 0.28))
    arrow(ax, 8.93, y0, 9.35, y0, "$L_{Q_t}$", fs=9, toff=(0, 0.28))
    arrow(ax, 11.73, y0, 12.1, y0, "", fs=9)
    arrow(ax, 14.98, y0, 15.1, y0, "", fs=9)

    # score-update feedback loop (from parameter-update box back to Step 1)
    ax.plot([13.55, 13.55], [y0 - 0.78, 5.55], color="#2E75B6", lw=1.8, zorder=2)
    ax.plot([13.55, 4.85], [5.55, 5.55], color="#2E75B6", lw=1.8, zorder=2)
    arrow(ax, 4.85, 5.55, 4.85, y0 - 0.78, "", color="#2E75B6", lw=1.8)
    ax.text(9.2, 5.13,
            "Score update（Algorithm 1 L11）：仅对保留样本 $i\\in Q_t$ 刷新评分 $H$；未入选样本评分保持陈旧 → 引出 I1–I3",
            ha="center", va="center", fontsize=9.5, color="#2E75B6")

    # ---------- innovation boxes on the top row (I4, I5) ----------
    box(ax, 4.85, 8.95, 3.05, 0.82,
        "I4 类条件分层候选池\n按类别分配 $s_c$（候选）与 $q_c$（保留）",
        fc="#FFF2CC", ec="#C00000", lw=1.5, fs=9, color="#7F3F00", ls="--")
    arrow(ax, 4.85, 8.53, 4.85, y0 + 0.80, "", color="#C00000", lw=1.5, ls="--")

    box(ax, 8.55, 8.95, 3.35, 0.82,
        "I5 类条件替代目标 $L_q^{(c)}$\n类内 $\\gamma_j^{(c)}$ 权重 + 入选概率重加权",
        fc="#FFF2CC", ec="#C00000", lw=1.5, fs=9, color="#7F3F00", ls="--")
    arrow(ax, 8.55, 8.53, 8.1, y0 + 0.80, "", color="#C00000", lw=1.5, ls="--")

    # ---------- innovation box for staleness (I1-I3) on the loop ----------
    box(ax, 13.2, 4.1, 6.7, 1.0,
        "I1 陈旧度年龄 $a_i$：距上次评分刷新的迭代数，逐轮 +1、入选清零\n"
        "I2 未入选样本轻量前向刷新（无梯度，每轮上限比例）：$H_i^{t}\\leftarrow L_i(\\theta_t)$\n"
        "I3 选样评分 $\\tilde H_i=H_i+\\beta\\sqrt{a_i}$：确定性探索补偿，防止样本饿死",
        fc="#FFF2CC", ec="#C00000", lw=1.5, fs=8.8, color="#7F3F00", ls="--")
    arrow(ax, 13.2, 4.62, 13.2, 5.47, "", color="#C00000", lw=1.5, ls="--")

    # ---------- innovation box for adaptive controller (I6) ----------
    box(ax, 10.55, 2.95, 5.2, 0.85,
        "I6 梯度范数/方差反馈自适应控制器\n"
        "在线调整 $\\rho=s/|D|$ 与 $\\kappa=q/s$：不稳定→增大 s,q；稳定后期→收紧预算",
        fc="#FFF2CC", ec="#C00000", lw=1.5, fs=8.8, color="#7F3F00", ls="--")
    arrow(ax, 10.55, 3.40, 10.55, y0 - 0.80, "", color="#C00000", lw=1.5, ls="--")

    # ---------- theory + contributions (paper, bottom) ----------
    box(ax, 3.9, 2.95, 4.6, 1.9,
        "理论分析（论文 §3）\n"
        "• Eq.(3) 替代损失 $L_q(\\theta)=\\frac{1}{q}\\sum_j\\gamma_j L_{(j)}(\\theta)$\n"
        "• Theorem 1 / Eq.(4)：$\\mathbb{E}[\\tilde g_t]\\in\\partial L_q$ 无偏\n"
        "• Theorem 3 / Eq.(6)：$O(1/\\sqrt{T})$ 收敛率\n"
        "• Theorem 4：泛化误差 = 剪枝偏差项 + 优化误差项",
        fc="#F2F2F2", fs=9, ec="#7F7F7F")
    arrow(ax, 4.85, 6.35, 4.0, 3.92, "", color="#7F7F7F", lw=1.3)

    box(ax, 7.55, 1.05, 5.4, 1.25,
        "论文原文贡献（保留）\n"
        "① 证明 OrderDP 是替代目标 $L_q$ 的无偏梯度估计（Theorem 1）\n"
        "② 建立收敛与泛化理论界（Theorems 3–4），刻画剪枝偏差\n"
        "③ CIFAR-10/100、ImageNet-1K 近无损，训练成本降低 40%+，剪枝比例 $1-q/n$ 精确可控",
        fc="#F2F2F2", fs=8.8, ec="#7F7F7F")
    arrow(ax, 8.9, y0 - 0.80, 8.3, 1.7, "", color="#7F7F7F", lw=1.3)

    box(ax, 14.15, 1.05, 5.4, 1.25,
        "Agent 查新结论（详见 agent产生的相关进展综述.md）\n"
        "• 检索 117 篇文献 + 76 条专利；最接近现有技术仅覆盖 20% 区别特征\n"
        "• 新颖性间隙 0.80、专利侧最高覆盖 0% → 满足发明专利“非显而易见”组合\n"
        "• 对比：RCAP(类感知配额)、LeDAS(陈旧度补偿)、LACS(自适应阈值) 均只解决单一侧面",
        fc="#FCE4D6", ec="#C00000", fs=8.8, color="#7F3F00")

    png = os.path.join(OUT, "orderdp_flowchart.png")
    svg = os.path.join(OUT, "orderdp_flowchart.svg")
    fig.savefig(png, bbox_inches="tight", dpi=170)
    fig.savefig(svg, bbox_inches="tight")
    plt.close(fig)
    print("saved", png)
    print("saved", svg)


if __name__ == "__main__":
    main()
