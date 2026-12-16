"""Heuristic evaluator for literature coverage and innovation novelty.

The evaluator plays the role of AIDE's ``evaluator`` on the solution tree:

* Literature nodes are scored by relevance, recency, source diversity and venue
  quality.
* Innovation nodes are scored by how well the *combination* of distinguishing
  technical features is NOT covered by the retrieved prior art (novelty gap),
  plus a patentability rubric (technical problem / technical means / technical
  effect / non-obvious combination).

The feature coverage check is deliberately transparent and conservative:
a prior work "covers" a feature only when its title/abstract matches one of the
documented regex patterns for that feature. The audit is a screening aid, not a
legal novelty opinion.
"""
from __future__ import annotations

import re
from typing import Any

# Distinguishing technical features of the proposed extension (SC-OrderDP).
FEATURES: dict[str, dict[str, Any]] = {
    "staleness_tracking": {
        "label": "样本评分陈旧度/年龄跟踪",
        "patterns": [
            r"\bstaleness\b",
            r"\bstale (score|loss|gradient|weight|sample)",
            r"\bscore age\b",
            r"\boutdated score",
            r"\bunrefreshed (score|sample)",
        ],
    },
    "cheap_refresh": {
        "label": "对未入选样本的廉价前瞻刷新",
        "patterns": [
            r"\bforward[- ]only (refresh|scoring|update)",
            r"\b(cheap|lightweight|periodic|light) (refresh|re-scor|rescor|recomput)",
            r"\brefresh(ing)? (the )?(score|loss|unselected|sample)",
            r"\brecomput(e|ing) (the )?(score|loss)",
            r"\bre-?scor(e|ing)\b",
        ],
    },
    "staleness_bonus": {
        "label": "陈旧度驱动的确定性探索补偿",
        "patterns": [
            r"\bexploration bonus\b",
            r"\bage bonus\b",
            r"\bstaleness bonus\b",
            r"\bsample starvation\b",
            r"\bstarved samples?\b",
            r"\bnot selected for (a long|extended|many)",
        ],
    },
    "class_stratified": {
        "label": "类条件分层候选池与各类配额",
        "patterns": [
            r"\bclass[- ]aware\b.{0,80}(prun|coreset|dataset|sample|selection)",
            r"(prun|coreset|dataset|sample|selection).{0,80}\bclass[- ]aware\b",
            r"\bclass[- ]wise\b.{0,80}(prun|subset|quota|fraction|allocation|sample|selection)",
            r"(prun|subset|quota|fraction|allocation|sample|selection).{0,80}\bclass[- ]wise\b",
            r"\bclass[- ]conditional\b.{0,80}(prun|subset|quota|sample|selection)",
            r"\bper[- ]class\b.{0,60}(prun|subset|quota|fraction|budget|selection)",
            r"\bclass[- ]stratified\b",
            r"\bstratified (sampling|pruning|selection)\b",
        ],
    },
    "class_unbiased_reweight": {
        "label": "类条件替代目标与入选概率重加权",
        "patterns": [
            r"\binclusion probability\b",
            r"\bimportance weight(s|ing)?\b",
            r"\bclass[- ]balanced (surrogate|weighting|loss)",
            r"\bclass[- ]conditional (surrogate|unbiased|reweight)",
            r"\bunbiased (reweight|gradient estimat).{0,60}(prun|subset|class)",
            r"(prun|subset|selected|retained).{0,60}\bunbiased\b",
            r"\bsurrogate (loss|objective)\b.{0,60}(reweight|weight|prun)",
        ],
    },
    "adaptive_ratio": {
        "label": "剪枝比例自适应控制器",
        "patterns": [
            r"\badaptive (data |dynamic )?pruning ratio\b",
            r"\b(dynamic|adaptively adjust|adaptive) (pruning|selection|retention) (ratio|rate|budget|fraction)\b",
            r"\badapt(ive|ively)?\b.{0,60}(pruning ratio|prune ratio|retention ratio|selection ratio)",
            r"\bpruning ratio\b.{0,60}(adapt|controller|schedul)",
        ],
    },
    "gradient_norm_feedback": {
        "label": "梯度范数/方差反馈控制",
        "patterns": [
            r"(gradient norm|gradient variance|gradient stability|gradient noise).{0,80}(feedback|control|adapt|adjust|schedul|ratio|prun)",
            r"(feedback|control|adapt|adjust|schedul|ratio|prun).{0,80}(gradient norm|gradient variance|gradient stability)",
        ],
    },
}

# CCF-A venue keywords (2026 CCF recommended list) used for venue quality score.
CCF_A_STRICT = [
    "cvpr", "iccv", "neurips", "nips", "icml", "iclr", "aaai", "acl", "acm mm",
    "sigkdd", "kdd", "siggraph", "vldb", "sigmod", "www",
]


def _text(record: dict) -> str:
    return " ".join(
        str(record.get(k, "") or "")
        for k in ("title", "abstract", "venue", "extra")
    ).lower()


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", title.lower()).strip()


def feature_coverage(record: dict, features: list[str]) -> dict[str, bool]:
    """Return which distinguishing features a prior record appears to disclose.

    Matching uses the documented regex patterns of each feature (see FEATURES).
    """
    text = _text(record)
    cov = {}
    for feat in features:
        patterns = FEATURES[feat]["patterns"]
        cov[feat] = any(re.search(p, text, flags=re.S) for p in patterns)
    return cov


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{2,}|[\u4e00-\u9fff]{2}", text.lower()))


def jaccard(a: str, b: str) -> float:
    ta, tb = _tokenize(a), _tokenize(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def is_recent(date: str, cutoff_year: int = 2024) -> bool:
    m = re.search(r"(20\d{2})", str(date or ""))
    return bool(m and int(m.group(1)) >= cutoff_year)


def venue_is_ccf_a(venue: str) -> bool:
    v = (venue or "").lower()
    return any(k in v for k in CCF_A_STRICT)


def evaluate_records(records: list[dict], query: str) -> dict[str, Any]:
    """Evaluate a literature retrieval result set."""
    if not records:
        return {"score": 0.0, "count": 0, "feedback": "没有检索到记录（需要调整检索式）"}
    q_tokens = _tokenize(query)
    rels = []
    for r in records:
        text = f"{r.get('title', '')} {r.get('abstract', '')}"
        overlap = len(q_tokens & _tokenize(text)) / max(1, len(q_tokens))
        rels.append(overlap)
    relevance = sum(rels) / len(rels)
    recent = sum(1 for r in records if is_recent(r.get("date"))) / len(records)
    ccf_a = sum(1 for r in records if venue_is_ccf_a(r.get("venue", ""))) / len(records)
    sources = len({r.get("source") for r in records})
    diversity = min(1.0, sources / 3)
    score = 0.45 * relevance + 0.25 * recent + 0.15 * ccf_a + 0.15 * diversity
    return {
        "score": round(score, 4),
        "count": len(records),
        "relevance": round(relevance, 4),
        "recent_ratio": round(recent, 4),
        "ccf_a_ratio": round(ccf_a, 4),
        "source_diversity": round(diversity, 4),
        "feedback": (
            f"检索命中 {len(records)} 条；相关度 {relevance:.2f}，近两年占比 {recent:.2f}，"
            f"CCF-A 占比 {ccf_a:.2f}，来源数 {sources}"
        ),
    }


def evaluate_innovation(
    hypothesis: dict,
    records: list[dict],
    patent_records: list[dict] | None = None,
    field_records: list[dict] | None = None,
) -> dict[str, Any]:
    """Score an innovation hypothesis against retrieved prior art.

    Returns a conservative novelty/patentability assessment that the search
    policy and the final review both use.
    """
    features: list[str] = list(hypothesis.get("features", []))
    all_records = list(records) + list(patent_records or [])
    if not features:
        return {"score": 0.0, "feedback": "假设缺少技术特征定义"}

    # 1) Coverage: for each prior record, how many of the hypothesis' features
    #    does it appear to disclose?
    per_record = []
    max_cov = 0.0
    max_record = None
    for rec in all_records:
        cov = feature_coverage(rec, features)
        ratio = sum(cov.values()) / len(features)
        per_record.append((ratio, cov, rec))
        if ratio > max_cov:
            max_cov, max_record = ratio, rec
    per_record.sort(key=lambda x: -x[0])
    closest = [
        {
            "title": rec.get("title", ""),
            "id": rec.get("id", ""),
            "url": rec.get("url", ""),
            "source": rec.get("source", ""),
            "date": rec.get("date", ""),
            "coverage": ratio,
            "covered_features": [f for f, ok in cov.items() if ok],
        }
        for ratio, cov, rec in per_record[:5]
        if ratio > 0
    ]

    conflict = max_cov  # 1.0 => a single prior work covers every feature
    novelty_gap = 1.0 - conflict

    # Freshness: share of nearest prior art that is recent (i.e. active field).
    recent = sum(1 for r in all_records if is_recent(r.get("date"))) / max(1, len(all_records))
    patents = [r for r in (patent_records or []) if r.get("source") == "patent"]
    patent_conflict = 0.0
    for rec in patents:
        ratio = sum(feature_coverage(rec, features).values()) / len(features)
        patent_conflict = max(patent_conflict, ratio)

    # 2) Patentability rubric (0..1 each): specific technical problem, stepwise
    #    technical means, measurable technical effect, non-obvious combination.
    problem = 0.9 if hypothesis.get("technical_problem") else 0.2
    means = min(1.0, 0.25 * len(hypothesis.get("steps", [])))
    effect = min(1.0, 0.34 * len(hypothesis.get("effects", [])))
    combination = 1.0 if len(features) >= 4 and conflict < 0.85 else 0.5
    patentability = round((problem + means + effect + combination) / 4, 4)

    # 3) Combined heuristic score used by best-first search.
    score = (
        0.45 * novelty_gap
        + 0.15 * recent
        + 0.15 * patentability
        + 0.15 * min(1.0, len(all_records) / 10)
        + 0.10 * (1.0 - patent_conflict)
    )
    # Penalise hypotheses that are already fully covered.
    if conflict >= 0.99:
        score *= 0.35
    feedback = {
        "max_feature_coverage": round(conflict, 4),
        "novelty_gap": round(novelty_gap, 4),
        "patent_conflict": round(patent_conflict, 4),
        "patentability": patentability,
        "recent_prior_art_ratio": round(recent, 4),
        "closest_prior_art": closest,
    }
    return {"score": round(score, 4), **feedback}
