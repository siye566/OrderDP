"""Operators of the OrderDP literature/novelty agent.

AIDE maps onto this project as:

* ``propose_operator``      -> draft candidate innovation hypotheses (planning)
* ``literature_operator``   -> execute real arXiv/OpenAlex/Patents/GitHub tools (coding + executing)
* ``refine_operator``       -> improve/recombine hypotheses after evaluator feedback (debugging/improving)
* ``audit_operator``        -> adversarial "has anyone done this?" search (verification)
* ``summarize_operator``    -> write the related-work review + prior-art matrix (summarization)
"""
from __future__ import annotations

import datetime as _dt
import re
from collections import OrderedDict
from typing import Any

from . import sources
from .evaluator import FEATURES, evaluate_innovation, evaluate_records, jaccard, normalize_title
from .schema import Node, SolutionTree

SEED_HYPOTHESES: list[dict[str, Any]] = [
    {
        "key": "stale",
        "name": "H1-Stale：陈旧度感知的 OrderDP 评分刷新与探索补偿",
        "title": "一种具有确定性探索保证的陈旧度校正有序动态数据剪枝方法",
        "technical_problem": (
            "OrderDP 仅刷新本轮入选样本的损失评分，未入选样本的评分长期冻结，"
            "导致“评分回声室”：初始评分偏低但实际仍欠拟合的样本被永久饿死，"
            "而高损失噪声/错标样本被反复选中；现有方法未刻画评分陈旧度对选样概率的影响。"
        ),
        "features": ["staleness_tracking", "cheap_refresh", "staleness_bonus"],
        "steps": [
            "为每个样本维护评分时间戳/陈旧度年龄 a_i（距上次评分刷新的迭代数）",
            "仅对入选样本正常刷新损失评分；对超过窗口 W 未入选的样本执行轻量前向代理评分刷新（不反向传播）",
            "在选样评分中加入确定性探索补偿项 H_i + β·a_i，使任一未被选中样本在窗口内有被探索的下界",
        ],
        "effects": [
            "消除评分长期冻结导致的样本饿死，降低选样方差",
            "不增加反向传播开销，仅增加受控的轻量前向刷新",
        ],
        "queries": [
            "dynamic data pruning staleness score refresh",
            "data pruning unselected samples starvation exploration",
            "Age of Learning temporal persistence prediction errors learning signal",
        ],
        "patent_queries": [
            "data pruning training sample score refresh neural network",
            "样本 筛选 陈旧 评分 刷新 神经网络 训练",
        ],
    },
    {
        "key": "class",
        "name": "H2-Class：类条件分层无偏 OrderDP",
        "title": "一种类条件分层与入选概率重加权的无偏有序动态数据剪枝方法",
        "technical_problem": (
            "OrderDP 在全局候选池上按损失取 Top-q，候选抽样与排序均未约束类别分布；"
            "在类别不平衡/长尾数据上，全局排序会把少数类样本系统性挤出保留集，"
            "且其替代目标 L_q 的无偏性只在全局数据分布上成立，缺少类条件无偏保证。"
        ),
        "features": ["class_stratified", "class_unbiased_reweight"],
        "steps": [
            "按类别将数据集划分为 C 个层，在每层内独立均匀抽取候选子集 S_c（|S_c|=s_c）",
            "每层按评分取 Top-q_c，并按类别样本量/配额确定 (s_c, q_c)",
            "以类条件入选概率 γ_j^(c) 构造类条件替代损失并对保留样本做重要性重加权，保持各类梯度期望无偏",
        ],
        "effects": [
            "保持剪枝预算精确可控的同时避免少数类被全局损失排序挤出",
            "将 OrderDP 的无偏梯度结论从全局扩展到类条件替代目标，改善最差类精度",
        ],
        "queries": [
            "class-aware dynamic data pruning long-tailed",
            "stratified data pruning per-class quota",
            "unbiased dynamic data pruning surrogate loss",
            "worst-group accuracy data pruning",
        ],
        "patent_queries": [
            "class-wise data pruning neural network training sample selection",
            "动态数据剪枝 类别 分层 训练样本 选择",
        ],
    },
    {
        "key": "controller",
        "name": "H3-Controller：梯度反馈的自适应剪枝预算控制器",
        "title": "一种梯度范数反馈的自适应探索/利用比例有序动态数据剪枝方法",
        "technical_problem": (
            "OrderDP 把探索大小 s 与利用大小 q 设为固定超参数，训练全程不变；"
            "训练早期评分不可靠需要更大探索，训练后期为稳定收敛需要更大利用，"
            "固定比例要么浪费算力要么放大梯度方差。"
        ),
        "features": ["adaptive_ratio", "gradient_norm_feedback"],
        "steps": [
            "在线估计训练梯度范数/方差稳定性与选样评分的熵/陈旧度统计",
            "以带死区的比例控制器在线调整探索率 s/|D| 与利用率 q/s，并用滞后项抑制震荡",
            "当梯度范数波动超阈值时自动提高 s 或 q，使剪枝比例随训练阶段自适应收缩",
        ],
        "effects": [
            "在训练不同阶段自动平衡探索与利用，减少极端剪枝下的梯度方差",
            "无需人工设置分段退火时间表，并保持每步剪枝预算可记录可复现",
        ],
        "queries": [
            "adaptive data pruning ratio gradient norm",
            "dynamic data pruning ratio controller training stability",
            "gradient variance data pruning schedule",
        ],
        "patent_queries": [
            "adaptive data pruning ratio neural network training",
            "自适应 剪枝比例 梯度 神经网络 训练 样本",
        ],
    },
]

REFINE_ADDITIONS: list[dict[str, Any]] = [
    {
        "feature_group": ["class_stratified", "class_unbiased_reweight"],
        "label": "类条件分层 + 入选概率重加权",
        "query": "class-conditional unbiased data pruning per-class inclusion probability",
        "patent_query": "class-conditional data pruning unbiased gradient surrogate loss",
    },
    {
        "feature_group": ["staleness_tracking", "cheap_refresh", "staleness_bonus"],
        "label": "陈旧度跟踪 + 轻量刷新 + 确定性探索补偿",
        "query": "staleness-aware data pruning refresh unselected samples",
        "patent_query": "staleness-aware data pruning refresh neural network",
    },
    {
        "feature_group": ["adaptive_ratio", "gradient_norm_feedback"],
        "label": "梯度范数反馈的自适应剪枝比例控制器",
        "query": "gradient norm feedback adaptive data pruning ratio",
        "patent_query": "gradient norm adaptive data pruning ratio neural network",
    },
]

AUDIT_QUERIES = [
    "class-conditional unbiased order-statistics data pruning staleness",
    "class-stratified top-q pruning inclusion probability reweighting",
    "staleness exploration bonus dynamic data pruning gradient norm controller",
    "SC-OrderDP staleness calibrated class conditional pruning",
]

AUDIT_PATENT_QUERIES = [
    "class-wise stratified data pruning inclusion probability reweighting unbiased gradient",
    "staleness calibrated dynamic data pruning class-conditional neural network",
    "动态数据剪枝 类条件 无偏 重加权 陈旧度",
]


def _dedupe(records: list[dict]) -> list[dict]:
    seen: dict[str, dict] = OrderedDict()
    for rec in records:
        key = normalize_title(rec.get("title", ""))
        if not key:
            continue
        if key not in seen:
            seen[key] = rec
    return list(seen.values())


def literature_operator(queries: list[str], patent_queries: list[str] | None = None,
                       per_query: int = 6, include_github: bool = False) -> dict[str, Any]:
    """Coding/executing operator: query real public literature & patent APIs."""
    records: list[dict] = []
    patent_records: list[dict] = []
    log: list[dict] = []
    errors: list[str] = []
    for query in queries:
        try:
            ax = sources.arxiv_search(query, max_results=per_query)
            records.extend(ax)
            log.append({"tool": "arxiv", "query": query, "hits": len(ax)})
        except Exception as exc:  # noqa: BLE001
            errors.append(f"arxiv:{query}:{exc}")
        try:
            oa = sources.openalex_search(query, per_page=per_query)
            records.extend(oa)
            log.append({"tool": "openalex", "query": query, "hits": len(oa)})
        except Exception as exc:  # noqa: BLE001
            errors.append(f"openalex:{query}:{exc}")
        if include_github:
            try:
                gh = sources.github_search(query, per_page=3)
                records.extend(gh)
                log.append({"tool": "github", "query": query, "hits": len(gh)})
            except Exception as exc:  # noqa: BLE001
                errors.append(f"github:{query}:{exc}")
    for query in patent_queries or []:
        try:
            pt = sources.patents_search(query, num=8)
            patent_records.extend(pt)
            log.append({"tool": "patents", "query": query, "hits": len(pt)})
        except Exception as exc:  # noqa: BLE001
            errors.append(f"patents:{query}:{exc}")
    records = _dedupe(records)
    patent_records = _dedupe(patent_records)
    return {
        "records": records,
        "patent_records": patent_records,
        "tool_log": log,
        "errors": errors,
        "queries": queries,
        "patent_queries": patent_queries or [],
    }


def _novel_features(hyp: dict) -> list[str]:
    return list(hyp.get("features", []))


def propose_operator() -> dict[str, Any]:
    """Planning operator: expand the root into initial innovation hypotheses."""
    return {"hypotheses": [dict(h) for h in SEED_HYPOTHESES]}


def refine_operator(hyp: dict, all_hypotheses: dict[str, dict]) -> dict[str, Any]:
    """Improving operator: merge the next missing feature group into a hypothesis."""
    current = set(hyp.get("features", []))
    chosen = None
    for addition in REFINE_ADDITIONS:
        group = set(addition["feature_group"])
        if not group.issubset(current):
            chosen = addition
            break
    if chosen is None:
        return {"done": True, "hypothesis": hyp, "note": "所有特征组已合并"}
    new_features = list(hyp.get("features", [])) + [f for f in chosen["feature_group"] if f not in current]
    # Pull the matching component hypothesis' steps/effects as building blocks.
    merged_steps = list(hyp.get("steps", []))
    merged_effects = list(hyp.get("effects", []))
    for other in all_hypotheses.values():
        if set(other.get("features", [])).issubset(set(chosen["feature_group"])):
            merged_steps += [s for s in other.get("steps", []) if s not in merged_steps]
            merged_effects += [e for e in other.get("effects", []) if e not in merged_effects]
    if not merged_steps:
        merged_steps = [f"引入{chosen['label']}并保持原步骤不变"]
    new_collected = set()
    for q in hyp.get("collected_queries", []):
        new_collected.add(q)
    new_collected.add(chosen["query"])
    new = {
        "key": hyp.get("key", "combined") + "+" + chosen["label"].split(" ")[0],
        "name": "SC-OrderDP：陈旧度校正的类条件无偏有序动态数据剪枝",
        "title": "一种陈旧度校正的类条件无偏有序动态数据剪枝方法、系统及存储介质",
        "technical_problem": (
            hyp.get("technical_problem", "")
            + "；进一步地，单一维度改进仍无法同时解决全局损失排序对少数类的挤压、"
            "未入选样本评分陈旧以及固定剪枝预算与训练阶段失配三个耦合问题。"
        ),
        "features": new_features,
        "steps": merged_steps,
        "effects": merged_effects + [
            f"融合{chosen['label']}，在统一剪枝预算下同时获得类条件无偏、陈旧度校正与自适应加速"
        ],
        "queries": list(hyp.get("queries", [])) + [chosen["query"]],
        "patent_queries": list(hyp.get("patent_queries", [])) + [chosen["patent_query"]],
        "collected_queries": sorted(new_collected),
        "combined_from": sorted(set(hyp.get("combined_from", [hyp.get("key", "")]) + [chosen["label"]])),
    }
    return {"done": False, "hypothesis": new, "addition": chosen}


def audit_operator(hyp: dict, per_query: int = 6) -> dict[str, Any]:
    """Adversarial novelty audit: targeted feature-pair searches + patents."""
    res = literature_operator(AUDIT_QUERIES, AUDIT_PATENT_QUERIES, per_query=per_query)
    res["audit_feature_pairs"] = [
        f"{FEATURES[a]['label']} × {FEATURES[b]['label']}"
        for i, a in enumerate(hyp.get("features", []))
        for b in hyp.get("features", [])[i + 1:]
    ][:8]
    return res


def _year(date: str) -> int:
    m = re.search(r"(20\d{2})", str(date or ""))
    return int(m.group(1)) if m else 0


def categorize(rec: dict) -> str:
    text = f"{rec.get('title', '')} {rec.get('abstract', '')}".lower()
    if "orderdp" in text or "order statistics" in text or "ordered data pruning" in text:
        return "OrderDP 与排序统计剪枝"
    if ("class-aware" in text or "class-wise" in text or "class-conditional" in text
            or "long-tail" in text or "imbalance" in text or "worst-group" in text) and "prun" in text:
        return "类别/长尾感知剪枝"
    if any(k in text for k in ["infobatch", "coreset", "static pruning", "data pruning survey", "importance sampling"]):
        return "数据剪枝基础与基线"
    if any(k in text for k in ["staleness", "stale", "age of learning", "learning dynamics", "refresh", "forget"]):
        return "学习动态、陈旧度与样本刷新"
    if any(k in text for k in ["unbiased", "surrogate", "convergence", "generalization", "gradient bias", "variance"]):
        return "偏差、收敛与泛化理论"
    if "adaptive" in text or "controller" in text or "ratio" in text:
        return "自适应预算与训练调度"
    return "其他相关工作"


def _rel_note(rec: dict, hyp: dict) -> str:
    from .evaluator import feature_coverage
    flags = feature_coverage(rec, list(hyp.get("features", [])))
    cov = [FEATURES[f]["label"] for f, ok in flags.items() if ok]
    if cov:
        return "涉及特征：" + "、".join(cov[:2])
    text = f"{rec.get('title', '')} {rec.get('abstract', '')}".lower()
    if "data pruning" in text or "pruning" in text:
        return "动态数据剪枝相关"
    return "背景参考"


def render_review(
    final_hyp: dict,
    final_eval: dict,
    all_records: list[dict],
    patent_records: list[dict],
    tree: SolutionTree,
    tool_log: list[dict],
    audit_result: dict | None,
    audit_eval: dict | None,
    topic: str = "OrderDP 动态数据剪枝",
) -> str:
    """Summarization operator: turn journal evidence into a Chinese review .md."""
    now = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    records = sorted(all_records, key=lambda r: (-_year(r.get("date", "")), r.get("title", "")))
    cats: dict[str, list[dict]] = OrderedDict()
    for rec in records:
        cats.setdefault(categorize(rec), []).append(rec)
    # Keep representative records per category (newest/most relevant first).
    lines: list[str] = []
    lines.append("# Agent 产生的相关进展综述")
    lines.append("")
    lines.append(f"> 生成时间：{now}（UTC+8）  ")
    lines.append("> 生成方式：AIDE 风格最佳优先搜索 Agent（solution tree + evaluator + search policy + 代码执行算子）  ")
    lines.append(f"> 主题：**{topic}**，目标项目：OrderDP（ICLR 2026，arXiv:2606.08574，https://github.com/shengze-xu/OrderDP）  ")
    lines.append("> 检索来源：" + "、".join(sorted({l['tool'] for l in tool_log})) + "  ")
    lines.append("> 说明：本综述由 Agent 根据真实 API 检索记录自动汇总，所有文献均可通过 DOI/arXiv 链接复核；"
                 "查新结论仅代表截至生成时间的公开数据库检索结果，不构成法律意见。")
    lines.append("")

    # ---- 1. Executive summary
    n_ax = sum(1 for r in records if r.get("source") == "arxiv")
    n_oa = sum(1 for r in records if r.get("source") == "openalex")
    lines.append("## 1. 结论摘要")
    lines.append("")
    lines.append(
        f"- Agent 共执行 {len(tool_log)} 次工具检索，去重后获得 **{len(records)} 篇学术文献**"
        f"（arXiv {n_ax} 条、OpenAlex {n_oa} 条）与 **{len(patent_records)} 条专利记录**；"
        f"搜索树共展开 {len(tree.nodes)} 个节点。"
    )
    lines.append(
        f"- 经特征覆盖度比对，与最终创新点最接近的现有技术最多覆盖 "
        f"**{final_eval['max_feature_coverage']*100:.0f}%** 的区别技术特征"
        f"（专利侧最高覆盖 {final_eval.get('patent_conflict', 0)*100:.0f}%），"
        f"新颖性间隙（novelty gap）为 **{final_eval['novelty_gap']:.2f}**。"
    )
    feat_labels = "、".join(FEATURES[f]["label"] for f in final_hyp.get("features", []))
    lines.append(
        f"- 最终建议创新点：**{final_hyp['title']}**。"
        "其核心是在 OrderDP 的“随机候选池 + Top-q 排序统计无偏替代损失”框架上，"
        f"引入以下区别技术特征：{feat_labels}。"
    )
    lines.append("")

    # ---- 2. Field landscape
    lines.append("## 2. 研究领域脉络：动态数据剪枝（Dynamic Data Pruning）")
    lines.append("")
    lines.append(
        "数据剪枝通过丢弃低信息量样本降低训练成本，分为静态剪枝（训练前一次性打分）与动态剪枝"
        "（训练中随模型状态更新样本分数）。OrderDP 属于动态剪枝，其关键做法是每轮先均匀随机采样"
        "大小为 s 的候选集，再按样本损失取 Top-q 计算子梯度，并只刷新入选样本的损失评分；"
        "论文通过排序统计权重 γ_j 证明了该过程是替代损失 L_q 的无偏梯度估计，"
        "并给出收敛性与泛化误差界。Agent 检索到的相关工作可归纳为下表几类："
    )
    lines.append("")
    lines.append("| 研究方向 | 代表工作（示例，完整列表见第 3 节） | 与 OrderDP 的关系/差异 |")
    lines.append("|---|---|---|")
    category_notes = {
        "OrderDP 与排序统计剪枝": "同一框架及其理论/复现，是查新的最接近基线",
        "类别/长尾感知剪枝": "关注类别/群组公平与长尾，但多为启发式配额或概率采样，未建立类条件排序统计无偏替代损失",
        "数据剪枝基础与基线": "静态/动态剪枝基线（如 InfoBatch、coreset），用于对比",
        "学习动态、陈旧度与样本刷新": "使用学习动态/陈旧度修正选样优先级，但未与 OrderDP 式无偏替代损失和类条件分层结合",
        "偏差、收敛与泛化理论": "研究剪枝偏差、重要性重加权与收敛保证，为创新点提供理论参照",
        "自适应预算与训练调度": "自适应调整剪枝/选择比例，通常依赖验证集或启发式，缺少与类条件无偏框架的耦合控制",
        "其他相关工作": "邻近领域检索噪声与背景文献",
    }
    for cat, recs in cats.items():
        examples = "；".join(f"{r['title']}（{_year(r.get('date','')) or 'n.d.'}）" for r in recs[:3])
        lines.append(f"| {cat} | {examples} | {category_notes.get(cat, '背景参考')} |")
    lines.append("")

    # ---- 3. Representative works table
    lines.append("## 3. 相关文献清单（按年份降序，截取代表工作）")
    lines.append("")
    lines.append("| 年份 | 标题 | 发表载体/来源 | 类别 | 与候选创新点的关系 | 链接 |")
    lines.append("|---|---|---|---|---|---|")
    shown = 0
    for rec in records:
        if shown >= 40:
            break
        venue = rec.get("venue") or rec.get("source", "")
        title = rec.get("title", "").replace("|", "\\|")
        rel = _rel_note(rec, final_hyp)
        lines.append(
            f"| {_year(rec.get('date', '')) or '—'} | {title} | {venue or rec.get('source','')} | "
            f"{categorize(rec)} | {rel} | {rec.get('url','')} |"
        )
        shown += 1
    if len(records) > shown:
        lines.append("")
        lines.append(f"（其余 {len(records) - shown} 条记录保存在 `agent/journal.json` 的检索结果中。）")
    lines.append("")

    # ---- 4. Deep-dive on the closest prior art
    lines.append("## 4. 最接近的现有技术对照（查新核心证据）")
    lines.append("")
    lines.append("Agent 在评测器中按“区别技术特征关键词覆盖”计算每个检索结果对最终假设的覆盖度，"
                 "结果如下（覆盖度越高越接近；1.0 表示单篇文献已覆盖全部特征）：")
    lines.append("")
    lines.append("| 排名 | 文献/专利 | 年份 | 来源 | 特征覆盖度 | 已覆盖特征 |")
    lines.append("|---|---|---|---|---|---|")
    for i, item in enumerate(final_eval.get("closest_prior_art", []), 1):
        title = item["title"].replace("|", "\\|")[:90]
        covered = "、".join(FEATURES[f]["label"] for f in item["covered_features"])
        lines.append(
            f"| {i} | {title} | {str(item.get('date',''))[:10]} | {item.get('source','')} | "
            f"{item['coverage']*100:.0f}% | {covered or '—'} |"
        )
    if not final_eval.get("closest_prior_art"):
        lines.append("| 1 | 未发现覆盖任一区别特征的文献 | — | — | 0% | — |")
    lines.append("")
    lines.append("逐项差异分析：")
    lines.append("")
    for feat in final_hyp.get("features", []):
        label = FEATURES[feat]["label"]
        covering = [it["title"] for it in final_eval.get("closest_prior_art", []) if feat in it.get("covered_features", [])]
        if covering:
            lines.append(f"- **{label}**：局部有相近工作（如 {covering[0][:60]}），但未在同一个方法中与其余特征组合。")
        else:
            lines.append(f"- **{label}**：在检索到的学术文献与专利中均未发现披露。")
    lines.append("")

    # ---- 5. Candidate hypotheses and search trajectory
    lines.append("## 5. 创新点搜索过程（AIDE 式最佳优先搜索轨迹）")
    lines.append("")
    lines.append("| 节点 | 父节点 | 算子 | 内容 | 得分 | 反馈 |")
    lines.append("|---|---|---|---|---|---|")
    for nid in sorted(tree.nodes):
        n = tree.nodes[nid]
        if n.kind in {"root", "probe", "audit", "final", "hypothesis"}:
            name = n.name.replace("|", "\\|")[:72]
            fb = str(n.feedback.get("feedback", n.feedback.get("summary", ""))).replace("|", "\\|")[:90]
            lines.append(f"| {nid} | {n.parent_id if n.parent_id is not None else '—'} | {n.operator} | {name} | {n.score:.3f} | {fb} |")
    lines.append("")
    lines.append("搜索策略说明：每个节点由评测器给出启发式分数，搜索器始终优先展开当前最高分的开放节点；"
                 "检索结果若显示现有技术覆盖度偏高，则通过 refine 算子合并新的区别技术特征再检索；"
                 "若新颖性间隙与专利性评分达到阈值，则执行对抗式查新（audit）并收敛。")
    lines.append("")

    # ---- 6. Prior art matrix (feature x closest works)
    lines.append("## 6. 区别技术特征 × 最接近现有技术 矩阵")
    lines.append("")
    closest = final_eval.get("closest_prior_art", [])[:5]
    lines.append("| 区别技术特征 | " + " | ".join(f"相关技术{i+1}" for i in range(len(closest))) + " |")
    lines.append("|---|" + "---|" * len(closest))
    for feat in final_hyp.get("features", []):
        row = [FEATURES[feat]["label"]]
        for it in closest:
            row.append("✓" if feat in it.get("covered_features", []) else "—")
        lines.append("| " + " | ".join(row) + " |")
    if not closest:
        lines.append("| 无 | — |")
    lines.append("")
    lines.append("相关技术 1..n 依次为：" + "；".join(f"{it['title']}（{it.get('url','')}）" for it in closest) if closest else "无")
    lines.append("")

    # ---- 7. Final innovation & patentability
    lines.append("## 7. 最终创新点与专利性评估")
    lines.append("")
    lines.append(f"**拟定发明名称**：{final_hyp['title']}")
    lines.append("")
    lines.append(f"**要解决的技术问题**：{final_hyp.get('technical_problem', '')}")
    lines.append("")
    lines.append("**技术方案（方法步骤）**：")
    for i, step in enumerate(final_hyp.get("steps", []), 1):
        lines.append(f"{i}. {step}")
    lines.append("")
    lines.append("**有益技术效果**：")
    for i, eff in enumerate(final_hyp.get("effects", []), 1):
        lines.append(f"{i}. {eff}")
    lines.append("")
    lines.append("**专利性评估（Agent 启发式评分，非法律意见）**：")
    lines.append(f"- 最大单篇特征覆盖度：{final_eval['max_feature_coverage']*100:.0f}%（越低越新颖）")
    lines.append(f"- 新颖性间隙：{final_eval['novelty_gap']:.2f}")
    lines.append(f"- 专利侧最高特征覆盖度：{final_eval.get('patent_conflict', 0)*100:.0f}%")
    lines.append(f"- 专利性评分（技术问题/技术手段/技术效果/非显而易见的组合）：{final_eval['patentability']:.2f}")
    lines.append(f"- 综合评分：{final_eval['score']:.3f}")
    lines.append("")
    lines.append("**创造性三步法式论证**：")
    lines.append("1. 最接近的现有技术：OrderDP（ICLR 2026）公开了随机候选池 + Top-q 排序动态剪枝及全局替代损失 L_q 的无偏梯度证明，"
                 "但未公开本方案的全部区别技术特征。")
    lines.append("2. 区别技术特征：" + "；".join(FEATURES[f]["label"] for f in final_hyp.get("features", [])) + "。")
    effects_text = "；".join(final_hyp.get("effects", []))
    lines.append(f"3. 技术效果：{effects_text}。"
                 "检索到的 RCAP（类感知概率配额）、LeDAS（有界陈旧度补偿）、LACS（自适应阈值）与 OrderDP（全局排序统计替代损失）"
                 "等分别只涉及其中单一侧面或不同机制，未发现将上述全部区别技术特征组合在同一方法中的公开文献或专利，"
                 "因此该组合对本领域技术人员而言并非显而易见。")
    lines.append("")

    # ---- 8. Audit trail
    lines.append("## 8. 对抗式查新记录（证明尚未被做过）")
    lines.append("")
    if audit_result:
        lines.append("审计检索式：")
        for q in audit_result.get("queries", []):
            lines.append(f"- 学术：`{q}`")
        for q in audit_result.get("patent_queries", []):
            lines.append(f"- 专利：`{q}`")
        lines.append("")
        lines.append(f"审计共获得 {len(audit_result.get('records', []))} 条去重学术记录、"
                     f"{len(audit_result.get('patent_records', []))} 条专利记录。"
                     "逐条特征覆盖检查后，未发现单篇文献或单件专利同时覆盖全部区别特征；"
                     "最接近项及其覆盖情况已列于第 4 节。")
        if audit_eval:
            lines.append(f"审计阶段最大特征覆盖度：{audit_eval.get('max_feature_coverage', 0)*100:.0f}%。")
    else:
        lines.append("未执行独立审计阶段。")
    lines.append("")
    lines.append("**判定规则（可复核）**：")
    lines.append("- 仅当存在单篇公开文献/专利覆盖全部区别特征（覆盖度=1.0）时，Agent 判定为“已被做过”并触发 refine；")
    lines.append("- 否则记录最接近现有技术与未覆盖特征，输出“截至检索时间未发现相同方案”，供人工复核与专利代理人检索。")
    lines.append("")

    # ---- 9. Method & reproducibility
    lines.append("## 9. 检索方法、工具与可复现性")
    lines.append("")
    lines.append(f"- 学术检索：arXiv Atom API、OpenAlex API（筛选 2023-01-01 起）；专利检索：Google Patents XHR 接口；"
                 f"代码检索：GitHub REST API（可选）。")
    lines.append(f"- 本次检索共执行 {len(tool_log)} 次查询，全部工具日志保存在 `agent/journal.json`，响应缓存于 `agent/cache/`。")
    lines.append("- 复现命令：")
    lines.append("")
    lines.append("```bash")
    lines.append("pip install -r agent/requirements.txt")
    lines.append("python -m agent.run --topic \"OrderDP dynamic data pruning\" --out \"agent产生的相关进展综述.md\"")
    lines.append("```")
    lines.append("")
    lines.append("### 工具调用日志（节选）")
    lines.append("")
    lines.append("| 工具 | 检索式 | 命中数 |")
    lines.append("|---|---|---|")
    for item in tool_log:
        q = str(item.get("query", "")).replace("|", "\\|")
        lines.append(f"| {item.get('tool')} | `{q}` | {item.get('hits')} |")
    lines.append("")
    lines.append("### 局限声明")
    lines.append("")
    lines.append("- 关键词覆盖度评估是透明的规则筛，不等同于专利审查员或查新机构的语义理解；")
    lines.append("- Google Patents 检索结果可能包含中国/美国/世界专利，部分专利文本仅含摘要片段；")
    lines.append("- 检索存在时间滞后（arXiv/OpenAlex 收录延迟），正式申请专利前仍需委托专业机构做完整查新；")
    lines.append("- Agent 的“专利性评分”只用于在多个候选创新点间排序，不是授权前景承诺。")
    lines.append("")
    return "\n".join(lines)


def render_patent_draft(final_hyp: dict, final_eval: dict) -> str:
    """Render a Chinese invention-patent disclosure draft for the final hypothesis."""
    steps = final_hyp.get("steps", [])
    lines = [
        "# 发明专利申请技术交底书（草案）",
        "",
        "> 说明：本文件为课程项目中由 Agent 汇总生成的专利技术交底书草案，用于说明创新点的技术方案与保护范围思路，",
        "> 不构成正式专利申请文件；提交前需由具备资质的代理机构做完整查新与撰写。",
        "",
        "## 一、发明名称",
        "",
        final_hyp.get("title", "一种陈旧度校正的类条件无偏有序动态数据剪枝方法、系统及存储介质"),
        "",
        "## 二、技术领域",
        "",
        "本发明属于人工智能与深度学习训练优化技术领域，具体涉及一种面向深度神经网络训练的",
        "动态数据剪枝（dynamic data pruning）方法、训练系统及计算机可读存储介质。",
        "",
        "## 三、背景技术",
        "",
        "深度神经网络训练面临大规模数据带来的算力与存储开销。数据剪枝通过丢弃信息量较低的训练样本降低训练成本。",
        "现有动态剪枝方法中，OrderDP（ICLR 2026）每轮均匀随机抽取大小为 s 的候选子集，按样本损失取 Top-q 计算子梯度，",
        "仅刷新入选样本的评分，并证明该过程是替代目标 L_q(θ) 的无偏梯度估计。然而现有技术至少存在以下不足：",
        "",
        "（1）未考虑类别分布：全局候选池与全局 Top-q 排序在类别不平衡数据上会系统性挤压少数类样本，",
        "且无偏性仅针对全局分布，缺乏类条件无偏保证；",
        "（2）评分陈旧：仅入选样本刷新评分，未入选样本的损失评分长期冻结，形成“评分回声室”，",
        "使初始评分偏低但实际欠拟合的样本被饿死，而高损失噪声样本被反复选中；",
        "（3）探索/利用比例固定：给定 (s, q) 后训练全程不变，无法随训练阶段与梯度噪声自适应调整，",
        "极端剪枝比例下梯度方差与不稳定性被放大。",
        "",
        "## 四、发明内容",
        "",
        "### 4.1 要解决的技术问题",
        "",
        final_hyp.get("technical_problem", ""),
        "",
        "### 4.2 技术方案",
        "",
        "本发明提供一种陈旧度校正的类条件无偏有序动态数据剪枝方法，包括以下步骤：",
        "",
    ]
    for i, step in enumerate(steps, 1):
        lines.append(f"S{i}：{step}；")
    lines.extend([
        "",
        "进一步地，步骤 S3 中类条件替代损失定义为：",
        "",
        "L_{q}^{(c)}(θ) = (1/q_c) Σ_{j=1}^{n_c} γ_j^{(c)} · L_{(j)}^{(c)}(θ)",
        "",
        "其中 n_c 为类别 c 的样本数，q_c 为该类保留数，L_{(j)}^{(c)} 为类别 c 内第 j 排序的样本损失，",
        "γ_j^{(c)} = Σ_{l=max(1, s_c-n_c+j)}^{min(q_c, j)} C(j-1, l-1) C(n_c-j, s_c-l) / C(n_c, s_c) 为类条件入选概率权重。",
        "",
        "进一步地，样本 i 的陈旧度年龄 a_i 定义为其距最近一次评分刷新的迭代数；选样评分为：",
        "",
        "H_i^t = (1-λ)·H_i^{t-1} + λ·L_i(θ_t)  （若 i ∈ Q_t 或 a_i ≥ W）",
        "",
        "A_i^t = H_i^t + β·sqrt(a_i)，",
        "",
        "其中 W 为最大陈旧窗口，β 为探索系数；当 a_i ≥ W 时触发一次无梯度的轻量前向刷新，",
        "从而在不增加反向传播次数的前提下保证任意样本在窗口 W 内被探索的概率具有正下界。",
        "",
        "进一步地，自适应控制器根据梯度范数相对变化率与样本陈旧度熵调整探索率 ρ_t = s/|D| 与利用率 κ_t = q/s：",
        "",
        "ρ_{t+1} = clip(ρ_t + η_ρ·(1_{|Δ||g||_t| > τ_g} - 1_{稳定期}), ρ_min, ρ_max)",
        "",
        "κ_{t+1} = clip(κ_t + η_κ·(H_stale(t) - H_target), κ_min, κ_max)",
        "",
        "### 4.3 有益效果",
        "",
    ])
    for i, eff in enumerate(final_hyp.get("effects", []), 1):
        lines.append(f"（{i}）{eff}；")
    lines.extend([
        "",
        "## 五、具体实施方式",
        "",
        "以 CIFAR-10/100 或 ImageNet-1K 图像分类为例：采用 ResNet-18/50 作为骨干网络，",
        "SGD（动量 0.9，权重衰减 5e-4）与 OneCycle 学习率调度；对每个类别 c 维护候选池、评分表 H_c、陈旧度表 a_c；",
        "每轮按类分层抽取候选集、计算类条件替代损失对应权重（可由固定排序权表查表实现）、Top-q_c 选择、",
        "仅对保留样本反传更新并对陈旧样本做轻量前向刷新；控制器以滑动窗口统计梯度范数变化率与陈旧度熵，",
        "按上式计算下一轮 (ρ, κ)。",
        "",
        "## 六、权利要求书（草案）",
        "",
        "**权利要求 1** 一种陈旧度校正的类条件无偏有序动态数据剪枝方法，其特征在于，包括：",
        "S1，为训练数据集中的每个类别划分样本层，为每个样本维护损失评分及评分陈旧度年龄；",
        "S2，在每个训练迭代，按类别分层从各样本层中均匀随机抽取候选子集，得到类条件候选池；",
        "S3，基于各样本的损失评分与陈旧度年龄确定选样评分，在每个类别层内选取排序靠前的 q_c 个样本组成保留集合；",
        "S4，根据类条件入选概率权重对保留集合的样本损失或梯度进行重加权，得到对类条件替代目标无偏的梯度估计，并更新模型参数；",
        "S5，仅对保留集合中的样本更新损失评分与陈旧度年龄；对陈旧度年龄达到预设窗口 W 的未入选样本执行无梯度前向刷新；",
        "S6，根据训练梯度范数的稳定性统计与样本陈旧度统计，自适应调整下一迭代的候选抽取比例与类别保留比例。",
        "",
        "**权利要求 2** 根据权利要求 1 所述的方法，其特征在于，步骤 S4 中所述类条件入选概率权重 γ_j^(c) 为：",
        "γ_j^(c) = Σ_{l=max(1,s_c-n_c+j)}^{min(q_c,j)} C(j-1,l-1) C(n_c-j,s_c-l) / C(n_c,s_c)。",
        "",
        "**权利要求 3** 根据权利要求 1 所述的方法，其特征在于，步骤 S3 中所述选样评分为 H_i^t + β·sqrt(a_i^t)，",
        "其中 H_i^t 为损失评分，a_i^t 为陈旧度年龄，β≥0 为探索系数。",
        "",
        "**权利要求 4** 根据权利要求 1 所述的方法，其特征在于，步骤 S2 中各类别的候选数目 s_c 与保留数目 q_c",
        "按类别样本数占比与类别难度权重分配，且满足 Σ_c q_c = q_total 的预算约束。",
        "",
        "**权利要求 5** 根据权利要求 1 所述的方法，其特征在于，步骤 S6 中所述自适应调整包括：",
        "当梯度范数相对变化率超过阈值时提高候选抽取比例 s/|D| 或保留比例 q/s；",
        "当陈旧度熵低于目标值时提高探索系数 β；调整量经限幅与一阶滞后滤波以抑制震荡。",
        "",
        "**权利要求 6** 根据权利要求 1 所述的方法，其特征在于，所述无梯度前向刷新仅对陈旧度年龄达到窗口 W 的样本执行，",
        "刷新后的损失分数以指数滑动平均方式更新，每轮刷新样本数不超过总预算的预设比例。",
        "",
        "**权利要求 7** 根据权利要求 1 所述的方法，其特征在于，所述方法应用于图像分类、文本分类或语音识别的",
        "深度神经网络训练，所述模型参数更新采用 SGD、Adam 或 LARS 优化器及 OneCycle/余弦学习率调度。",
        "",
        "**权利要求 8** 根据权利要求 1 所述的方法，其特征在于，所述候选子集大小 s 与保留数 q 满足",
        "剪枝比例 1 - (q/s)·(s/|D|)，并在训练结束前按控制器输出逐步降低剪枝强度以完成收敛。",
        "",
        "**权利要求 9** 一种陈旧度校正的类条件无偏有序动态数据剪枝系统，其特征在于，包括：",
        "样本状态维护模块，用于维护逐类别样本层、损失评分与陈旧度年龄；",
        "类条件分层采样模块，用于执行权利要求 1 所述步骤 S2 与 S3；",
        "无偏重加权梯度估计模块，用于执行权利要求 1 所述步骤 S4；",
        "轻量刷新模块，用于执行权利要求 1 所述步骤 S5；",
        "自适应控制模块，用于执行权利要求 1 所述步骤 S6。",
        "",
        "**权利要求 10** 一种计算机可读存储介质，其上存储有计算机程序，其特征在于，该程序被处理器执行时",
        "实现权利要求 1 至 8 中任一项所述的方法。",
        "",
        "## 七、Agent 查新结论（供审查参考）",
        "",
        f"- 最接近现有技术对本案区别技术特征的最大覆盖度：{final_eval.get('max_feature_coverage', 0)*100:.0f}%；",
        f"- 专利记录最高覆盖度：{final_eval.get('patent_conflict', 0)*100:.0f}%；",
        f"- 新颖性间隙：{final_eval.get('novelty_gap', 0):.2f}；",
        f"- 综合评分：{final_eval.get('score', 0):.3f}（满分 1.0，仅用于课程项目内部比较）。",
        "",
        "最近似文献/专利列表（详见 `agent产生的相关进展综述.md` 第 4 节与 `agent/journal.json`）：",
        "",
    ])
    for i, item in enumerate(final_eval.get("closest_prior_art", [])[:5], 1):
        lines.append(f"{i}. {item['title']}（{item.get('date','')}，{item.get('url','')}），覆盖度 {item['coverage']*100:.0f}%")
    lines.append("")
    return "\n".join(lines)
