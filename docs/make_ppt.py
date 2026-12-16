"""Generate the course presentation PPTX (Chinese, plain academic style)."""
from __future__ import annotations

import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG = os.path.join(ROOT, "docs", "images")
RES = os.path.join(ROOT, "results", "pytorch")

NAVY = RGBColor(0x1F, 0x4E, 0x79)
DARK = RGBColor(0x26, 0x26, 0x26)
GREY = RGBColor(0x5A, 0x5A, 0x5A)
RED = RGBColor(0xC0, 0x00, 0x00)
LIGHT = RGBColor(0xF2, 0xF6, 0xFB)


def add_title(slide, text, sub=None):
    title = slide.shapes.title
    title.text = text
    title.text_frame.paragraphs[0].font.size = Pt(28)
    title.text_frame.paragraphs[0].font.bold = True
    title.text_frame.paragraphs[0].font.color.rgb = NAVY
    if sub:
        tb = slide.shapes.add_textbox(Inches(0.5), Inches(1.05), Inches(12.3), Inches(0.45))
        p = tb.text_frame.paragraphs[0]
        p.text = sub
        p.font.size = Pt(13)
        p.font.color.rgb = GREY


def add_bullets(slide, items, left=0.6, top=1.55, width=12.1, height=5.6, size=16):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    first = True
    for item in items:
        if isinstance(item, tuple):
            text, lvl = item
        else:
            text, lvl = item, 0
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.text = text
        p.level = lvl
        p.font.size = Pt(size - 2 * lvl)
        p.font.color.rgb = DARK if lvl == 0 else GREY
        p.space_after = Pt(5)


def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def add_image(slide, path, left, top, width=None, height=None):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    kw = {}
    if width:
        kw["width"] = Inches(width)
    if height:
        kw["height"] = Inches(height)
    return slide.shapes.add_picture(path, Inches(left), Inches(top), **kw)


def main():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    title_layout = prs.slide_layouts[5]

    # ---------- Slide 1 cover ----------
    s = prs.slides.add_slide(blank)
    bg = s.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(1.2))
    p = bg.text_frame.paragraphs[0]
    p.text = "OrderDP（ICLR 2026）开源项目扩展与课程汇报"
    p.font.size = Pt(34); p.font.bold = True; p.font.color.rgb = NAVY
    tb = s.shapes.add_textbox(Inches(0.8), Inches(3.2), Inches(11.7), Inches(2.6))
    tf = tb.text_frame; tf.word_wrap = True
    lines = [
        "人工智能开源软件开发与管理 2026 · 课程项目汇报",
        "所选项目：OrderDP: A Theoretically Guaranteed Lossless Dynamic Data Pruning Framework（ICLR 2026，CCF-A，论文 2026-06）",
        "论文：https://arxiv.org/abs/2606.08574  |  原始代码：https://github.com/shengze-xu/OrderDP",
        "Fork：https://github.com/siye566/OrderDP",
        "汇报人：魏子轩（2112635117）",
    ]
    for i, line in enumerate(lines):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.text = line
        para.font.size = Pt(16 if i < 3 else 18)
        para.font.color.rgb = DARK
        para.space_after = Pt(8)
    add_notes(s, "开场：本次汇报选择 OrderDP（ICLR 2026，CCF-A），论文 2026 年 6 月发布，在 12 个月内，且为本课程未选择过的项目。汇报包括论文总结、公式-代码对照、运行结果、与 Agent 配合寻找创新点的过程以及专利性论证。")

    # ---------- Slide 2 paper problem & innovation ----------
    s = prs.slides.add_slide(title_layout)
    add_title(s, "一、论文总结：困难 → 创新点",
              "OrderDP: A Theoretically Guaranteed Lossless Dynamic Data Pruning Framework (ICLR 2026)")
    add_bullets(s, [
        "困难（问题）1：动态数据剪枝按启发式重要性选样 → 相对全量训练存在梯度估计偏差（尺度+方向），偏差影响缺乏理论刻画",
        "困难（问题）2：极端剪枝比例下梯度方差/训练不稳定性放大，需要退火、校准比例搜索等稳定技巧，剪枝比例难精确控制",
        "论文观察：CIFAR-100 70% 剪枝下，梯度范数与精度线性相关 (R=-0.93)；InfoBatch 动态剪枝精度/梯度范数波动大",
        "创新点：OrderDP 即插即用动态剪枝框架 —— 每轮先均匀随机抽候选池 S_t（|S_t|=s，探索），再按损失评分取 Top-q 组成 Q_t（利用），只刷新入选样本评分",
        "理论核心：排序统计权重 γ_j = Σ_l C(j-1,l-1)C(n-j,s-l)/C(n,s) = P((j)∈Q_t)，证明 E[g̃_t]∈∂L_q(θ_t)：对替代损失 L_q 无偏（Theorem 1 / Eq.3-4）",
        "收敛与泛化：O(1/√T) 收敛率（Thm.3 / Eq.6）、泛化误差=剪枝偏差项+优化误差项（Thm.4）；精确剪枝比例 1-q/n，无需退火",
        "原文贡献（保留）：① 替代损失视角证明无偏；② 收敛与泛化理论分析；③ CIFAR-10/100、ImageNet-1K 近无损、训练成本降 40%+",
    ], top=1.55, size=15.5)
    add_notes(s, "论文的困难是两个：动态剪枝有偏且不稳定；创新点是随机探索+Top-q利用的排序统计框架，并用替代损失 L_q 重新解释偏差：虽然对原经验风险 L 有偏，但对 L_q 无偏。原文三点贡献必须保留。")

    # ---------- Slide 3 flowchart ----------
    s = prs.slides.add_slide(title_layout)
    add_title(s, "二、论文方法流程图（红框为创新点 I1–I6 标注位置）",
              "黑/蓝框 = 论文原方法（Algorithm 1 / Eq.3-6 / Fig.2）；红虚线框 = 本项目扩展 SC-OrderDP")
    add_image(s, os.path.join(IMG, "orderdp_flowchart.png"), 0.35, 1.35, width=12.65)
    add_notes(s, "流程图上方两个红框对应 Step1 的改进：I4 类条件分层候选池、I5 类条件替代目标与入选概率重加权；中间反馈回路上的红框对应 I1 陈旧度年龄、I2 未入选样本轻量前向刷新、I3 探索补偿；下方红框对应 I6 梯度范数反馈自适应控制器。蓝色是论文原方法：随机候选池 S_t -> Top-q Q_t -> 子梯度 g̃_t -> 参数更新并只对 Q_t 刷新评分。")

    # ---------- Slide 4 formula-code map ----------
    s = prs.slides.add_slide(title_layout)
    add_title(s, "三、论文公式 ↔ 程序代码文件名/行数对照表",
              "行号以 fork 中已加注释版本为准，完整表见 docs/formula_code_map.md")
    rows = [
        ("论文位置", "公式/算法", "代码文件 / 函数:行号"),
        ("Eq.(1)", "L(θ)=1/n Σ L_i；初始评分 H_1=L_i", "cifar/orderDP/orderDP.py · OrderDP.__init__: L143-150"),
        ("Alg.1 L3", "均匀随机抽候选池 S_t，|S_t|=s", "cifar/orderDP/orderDP.py · OrderDP.prune: L219-220"),
        ("Alg.1 L4-5", "Q_t=argmax Σ H_t（Top-q）", "cifar/orderDP/orderDP.py · OrderDP.prune: L221-228"),
        ("Eq.(3)", "γ_j 排序统计权重组合和", "cifar/orderDP/orderDP.py · orderdp_gamma_weights: L31-60"),
        ("Eq.(3)归一", "L_q=(1/q)Σγ_j L_(j)，Σγ_j/q=1", "cifar/orderDP/orderDP.py · normalized_surrogate_weights: L63-73"),
        ("Thm.1/Eq.(4)", "E[g̃_t]∈∂L_q(θ_t) 对替代目标无偏", "cifar/orderDP/orderDP.py · OrderDP.update: L158-197"),
        ("Alg.1 L7/L11", "子梯度=L_Q均值；仅保留样本刷新评分", "cifar/orderDP/orderDP.py · OrderDP.update: L190-197"),
        ("Eq.(6)/Thm.4", "O(1/√T) 收敛界；泛化误差分解", "orderDP.py · update/stop_prune/prune 注释 L158-268"),
        ("ImageNet", "同算法 ImageNet 实现", "imagenet/orderdp_dataloader.py · prune: L57-72; __setscore__: L45-48"),
        ("创新点 I1-I6", "SC-OrderDP 扩展", "cifar/orderDP/sc_orderdp.py · 见 formula_code_map.md §2"),
    ]
    tbl = s.shapes.add_table(len(rows), 3, Inches(0.4), Inches(1.45), Inches(12.5), Inches(5.6)).table
    tbl.columns[0].width = Inches(1.55)
    tbl.columns[1].width = Inches(4.35)
    tbl.columns[2].width = Inches(6.6)
    for r, (a, b, c) in enumerate(rows):
        for k, val in enumerate((a, b, c)):
            cell = tbl.cell(r, k)
            cell.text = val
            para = cell.text_frame.paragraphs[0]
            para.font.size = Pt(11 if r else 12)
            para.font.bold = (r == 0)
            para.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if r == 0 else DARK
            cell.fill.solid()
            cell.fill.fore_color.rgb = NAVY if r == 0 else (LIGHT if r % 2 == 0 else RGBColor(0xFF, 0xFF, 0xFF))
    add_notes(s, "这一页展示论文每个公式/算法行在代码中的确切位置。特别说明：原仓库把 Eq.(3) 的闭式 gamma_j 注释掉了只调用 torch.topk，我们新增了 orderdp_gamma_weights() 和 normalized_surrogate_weights() 并做数值验证；同时在 update()/prune() 里逐行标注 Algorithm 1 与 Theorem 1/4 的对应。")

    # ---------- Slide 5 setup & commands ----------
    s = prs.slides.add_slide(title_layout)
    add_title(s, "四、安装说明、数据集准备、依赖与运行命令")
    add_bullets(s, [
        "依赖：Python ≥3.9（实测 3.11.9）；pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu；pip install numpy matplotlib",
        "Agent 仅用标准库（urllib/xml/json），无需额外依赖；HTTP 响应缓存于 agent/cache/ 可离线复现",
        "CIFAR-10：torchvision 自动下载，或用 --data-dir 指向已下载的 cifar-10-python.tar.gz；ImageNet-1K 按原 README 准备 train/val",
        "合成不平衡数据：--dataset imbalanced --imbalance 12 自动生成（无需下载）",
        "① 公式验证：python cifar/verify_formula.py --out results/pytorch/verify_formula.json",
        "② 查新 Agent：python -m agent.run --out \"agent产生的相关进展综述.md\"",
        "③ CPU 对比：python examples/run_orderdp_cpu.py --dataset cifar10 --method {full|orderdp|sc_orderdp} --epochs 10 --train-size 2000 --test-size 500 --random-len-ratio 0.5 --top-q-ratio 0.6 [--adaptive]",
        "④ 修复：原版 IBSampler.__iter__ 在 PyTorch≥2.4 的 BatchSampler 下每 batch 重新 reset 导致死循环 → 改为返回 iter_obj（orderDP.py L304-310）",
    ], top=1.55, size=15.5)
    add_notes(s, "依赖只有 PyTorch/torchvision/numpy/matplotlib；Agent 只用 Python 标准库。数据准备支持 CIFAR-10 自动下载/手动放置、ImageNet、以及无需下载的合成不平衡数据。顺带报告一个真实踩坑：PyTorch 2.15 的 BatchSampler 每个 batch 调 iter(sampler)，原版 IBSampler.__iter__ 返回 self 并 reset，导致无限循环，已修复。")

    # ---------- Slide 6 results ----------
    s = prs.slides.add_slide(title_layout)
    add_title(s, "五、测试/运行结果截图与结果分析", "公式验证 + CIFAR-10 三模式对比 + 合成不平衡数据")
    add_image(s, os.path.join(IMG, "shot_verify_formula.png"), 0.35, 1.35, width=6.2)
    add_image(s, os.path.join(RES, "cifar10_compare.png"), 6.7, 1.35, width=6.3)
    add_bullets(s, [
        "公式验证：Σγ_j/q=1（误差<1e-9）；蒙特卡洛入选概率与 Eq.(3) γ_j 最大误差 0.0048；Thm.1 无偏性误差 0.0026 vs 全量梯度 0.302",
        "CIFAR-10 子集（train 2000 / test 500, SmallCNN 94,986 参数, 10 epochs, 3 seeds）：full 48.87%±3.93%（20000 前向）；OrderDP 33.27%±1.68%（6000 前向）；SC-OrderDP 30.60%±5.57%（5600 前向）",
        "等前向预算：full 3 epoch（6000 样本）=35.00% vs OrderDP 10 epoch（6000 样本）=35.20%",
        "如实说明：CPU 小规模短训练演示，不是论文 200 epoch ResNet-18/50 全量设定；SC-OrderDP 短训练下未显示稳定增益（见报告 §5.2/§8）",
    ], top=4.55, size=12.5)
    add_notes(s, "公式验证直接支持论文核心：估计量对替代目标 L_q 无偏（误差 0.0026），对全量梯度 L 有偏（误差 0.302）。CIFAR-10 是小规模 CPU 演示，绝对精度不能对标论文；但等前向预算对照显示 OrderDP 与全量训练持平（35.20% vs 35.00%），同时前向样本少 70%。SC-OrderDP 在短训练下没有稳定更好，我们如实报告。")

    # ---------- Slide 7 agent process ----------
    s = prs.slides.add_slide(title_layout)
    add_title(s, "六、与 Agent 配合寻找创新点的过程（仿 HW2 AIDE）",
              "李宏毅 ML 2026 春 HW2：AI Agent as an AI Engineer —— Research → Plan → Implement；AIDE 五模块迁移到文献查新")
    add_bullets(s, [
        "Agent 架构（agent/）：Evaluator（evaluator.py）+ Solution tree（schema.py/journal.json）+ Best-first search（search.py）+ Summarization/Coding 算子（operators.py）+ 真实工具源（sources.py）",
        "工具：arXiv Atom API、OpenAlex API、Google Patents XHR、GitHub API；缓存 agent/cache/，二次运行可离线复现",
        "过程：propose 3 个候选假设 → 9 个假设自动 refine/组合 → 最佳优先评估 → 独立对抗式审计（audit）",
        "结果：110 次检索 → 117 篇文献 + 76 条专利；最终 SC-OrderDP 综合分 0.859，最接近现有技术仅覆盖 20% 区别特征，专利侧 0%，新颖性间隙 0.80",
        "最近的现有工作：OrderDP(ICLR26)、RCAP(类感知概率动态剪枝)、LeDAS(学习动态+有界陈旧度)、LACS(分布敏感阈值)、Age of Learning、SLAP 等 —— 均只解决单一侧面",
        "创新点 I1–I6：陈旧度年龄/轻量前向刷新/√a 探索补偿 + 类条件分层配额/类条件 γ_j^(c) 重加权 + 梯度范数反馈自适应比例控制器",
    ], top=1.6, size=14.5)
    add_image(s, os.path.join(IMG, "shot_agent_run.png"), 8.15, 4.15, width=4.9)
    add_notes(s, "这一页讲如何用 Agent 找创新点：模仿 HW2 的 AIDE 思路，Agent 在 solution tree 上做最佳优先搜索，节点是候选假设，代码算子是真实文献/专利 API，评测器按区别技术特征覆盖度打分。Agent 自动检索 117 篇文献和 76 条专利，发现最接近的现有技术只覆盖 20% 的区别特征。综述、专利交底书草案和 journal.json 都在 fork 仓库里，一条命令可复现。")

    # ---------- Slide 8 patent argument ----------
    s = prs.slides.add_slide(title_layout)
    add_title(s, "七、专利性论证（三步法）", "为什么 SC-OrderDP 够发明专利水准")
    add_bullets(s, [
        "① 最接近现有技术：OrderDP (ICLR 2026) 公开随机候选池+Top-q 排序动态剪枝、全局替代损失 L_q 无偏梯度证明；但未公开类条件分层配额、评分陈旧度校正、自适应预算控制",
        "② 区别技术特征：I1 陈旧度年龄 a_i；I2 未入选样本轻量前向刷新；I3 评分 H_i+β√a_i 探索补偿；I4 类条件分层候选池与配额 s_c,q_c；I5 类条件替代目标 L_q^(c) 与入选概率重加权；I6 梯度反馈自适应比例控制器",
        "③ 技术效果：缓解长尾/不平衡下少数类被全局损失排序挤出；解决未入选样本评分冻结的“饿死”；自动平衡探索/利用并控制梯度方差",
        "非显而易见：RCAP 只做类感知概率配额、LeDAS 只做陈旧度补偿、LACS 只做自适应阈值、OrderDP 只做全局排序统计损失 → 无一公开上述全部特征组合",
        "Agent 结论：最大单篇特征覆盖 20%、专利侧最高覆盖 0%、新颖性间隙 0.80、专利性评分 0.975（启发式，非法律意见）",
        "产出：agent产生的相关进展综述.md（§4-§8）+ agent产生的专利交底书草案.md（含 10 项权利要求草案）",
    ], top=1.55, size=15)
    add_notes(s, "专利性用三步法：最接近现有技术是 OrderDP；区别特征是我们的 6 个点；技术效果是同时解决类别不平衡、评分陈旧、固定预算失配三个耦合问题。检索到的 RCAP、LeDAS、LACS 都只覆盖其中单一侧面，且没有采用 OrderDP 的排序统计替代损失和入选概率重加权，因此这个组合对本领域技术人员不是显而易见的。也说明 Agent 查新只是规则筛，正式申请前仍需专业机构检索。")

    # ---------- Slide 9 summary ----------
    s = prs.slides.add_slide(title_layout)
    add_title(s, "八、总结、局限与后续工作")
    add_bullets(s, [
        "已完成：CCF-A/12 个月内项目核验；论文精读与公式-代码逐行注释；公式数值验证；CPU 复现实验；AIDE 式文献查新 Agent 与可复现综述；专利交底书草案；流程图与结果截图",
        "产出物全部在 fork 仓库：report.md、agent产生的相关进展综述.md、agent产生的专利交底书草案.md、docs/formula_code_map.md、agent/、cifar/orderDP/sc_orderdp.py、examples/run_orderdp_cpu.py、results/pytorch/、docs/images/",
        "局限 1：CPU 小规模短训练（2000 图、10 epoch、小 CNN）不能替代论文 200 epoch ResNet-18/50/ImageNet 全量复现",
        "局限 2：SC-OrderDP 短训练下未显示稳定增益；自适应控制器在早期梯度波动时偏激进，需更平滑滞后与消融",
        "局限 3：类条件 γ_j^(c) 目前用类内配额+类均衡系数近似，尚未给出类条件替代目标的严格收敛/泛化证明",
        "局限 4：Agent 查新为透明规则筛（关键词覆盖度），非专利审查员级语义检索；部分专利查询 503 已做失败缓存",
        "后续：在 GPU 上跑论文全量 200 epoch 消融（I1-I6 逐项）、补类条件替代损失的理论证明、用 LLM 语义判定替代关键词规则做查新",
    ], top=1.55, size=14.5)
    add_notes(s, "总结：完成了课程要求的所有交付物。局限讲清楚三点：实验规模、SC-OrderDP 暂未稳定增益、查新是规则筛。后续在 GPU 上做全量消融并补类条件替代损失理论证明。")

    out = os.path.join(ROOT, "docs", "OrderDP_课程汇报.pptx")
    prs.save(out)
    print("saved", out)


if __name__ == "__main__":
    main()
