"""Best-first search policy driving the OrderDP research agent.

Follows the AIDE heuristic best-first search loop used in ML 2026 HW2:

    draft -> evaluate -> (best node) -> debug/improve -> ... -> check -> stop

Here "code execution" is replaced by real literature/patent tool calls and
"evaluation" is the heuristic novelty/coverage evaluator in evaluator.py.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from . import operators
from .evaluator import evaluate_innovation, evaluate_records
from .operators import _dedupe
from .schema import Node, SolutionTree

DEFAULT_OUT_REVIEW = "agent产生的相关进展综述.md"
DEFAULT_OUT_PATENT = "agent产生的专利交底书草案.md"


def _log(msg: str) -> None:
    print(f"[agent] {msg}", flush=True)


class ResearchAgent:
    def __init__(self, topic: str = "OrderDP dynamic data pruning", max_steps: int = 30,
                 per_query: int = 6, verbose: bool = True) -> None:
        self.topic = topic
        self.max_steps = max_steps
        self.per_query = per_query
        self.verbose = verbose
        self.tree = SolutionTree()
        # bookkeeping outside the tree
        self.hypotheses: dict[str, dict] = {}
        self.records_by_key: dict[str, list[dict]] = {}
        self.patents_by_key: dict[str, list[dict]] = {}
        self.tool_log: list[dict] = []
        self.all_records: list[dict] = []
        self.all_patents: list[dict] = []
        self.open_heap: list[tuple[float, int]] = []  # negative score for max-heap via sorted pop
        self.audit_result: dict | None = None
        self.audit_eval: dict | None = None
        self.final_hyp: dict | None = None
        self.final_eval: dict | None = None
        self.final_node_id: int | None = None

    # ------------------------------------------------------------------ utils
    def _say(self, msg: str) -> None:
        if self.verbose:
            _log(msg)

    def _accumulate(self, res: dict) -> None:
        self.all_records.extend(res.get("records", []))
        self.all_patents.extend(res.get("patent_records", []))
        self.tool_log.extend(res.get("tool_log", []))
        for err in res.get("errors", []):
            self._say(f"WARN tool error: {err}")

    def _new_node(self, parent: int | None, kind: str, name: str, operator: str, plan: str,
                  code: str, inp: dict, result: dict, feedback: dict, score: float) -> Node:
        node = Node(
            id=0, parent_id=parent, kind=kind, name=name, operator=operator,
            plan=plan, code=code, input=inp,
            result=self._strip_records(result),
            feedback=feedback, score=score, status="expanded",
        )
        self.tree.add(node)
        return node

    @staticmethod
    def _strip_records(result: dict) -> dict:
        """Keep journal compact: store record IDs/titles, full records kept separately."""
        out: dict[str, Any] = {}
        for k, v in result.items():
            if k in {"records", "patent_records"} and isinstance(v, list):
                out[k] = [
                    {"id": r.get("id"), "title": r.get("title"), "date": r.get("date"),
                     "source": r.get("source"), "url": r.get("url")}
                    for r in v[:60]
                ]
            else:
                out[k] = v
        return out

    # --------------------------------------------------------- tree operators
    def run(self, out_review: str = DEFAULT_OUT_REVIEW, out_patent: str = DEFAULT_OUT_PATENT,
            journal_path: str = "agent/journal.json", verbose: bool | None = None) -> dict:
        if verbose is not None:
            self.verbose = verbose
        self._say(f"topic={self.topic!r} max_steps={self.max_steps} per_query={self.per_query}")

        # Root node
        root = self._new_node(
            None, "root", f"主题：{self.topic}", "root",
            "拆解研究领域：OrderDP 动态数据剪枝及其理论、变体与相邻方法",
            "root()", {"topic": self.topic}, {"topic": self.topic},
            {"feedback": "初始化搜索树"}, 0.0,
        )
        root.status = "expanded"

        # ---- proposal operator
        proposal = operators.propose_operator()
        hyps = {h["key"]: h for h in proposal["hypotheses"]}
        self.hypotheses.update(hyps)
        self._say(f"propose operator generated {len(hyps)} candidate hypotheses: {list(hyps)}")
        for key, hyp in hyps.items():
            code = json.dumps({"queries": hyp["queries"], "patent_queries": hyp["patent_queries"]},
                              ensure_ascii=False)
            node = self._new_node(
                root.id, "hypothesis", hyp["name"], "propose",
                f"提出候选创新假设 {key}：{hyp['title']}",
                code, {"hypothesis_key": key}, {"hypothesis": hyp},
                {"feedback": "待检索评估"}, 0.0,
            )
            # seed probe child for each candidate hypothesis
            probe = self._new_node(
                node.id, "probe", f"literature_operator:{key}", "coding+executing",
                f"对候选假设 {key} 执行真实文献与专利检索",
                json.dumps({"queries": hyp["queries"], "patent_queries": hyp["patent_queries"]}, ensure_ascii=False),
                {"hypothesis_key": key}, {}, {"feedback": "待执行"}, 0.0,
            )
            self.open_heap.append((0.0, probe.id))

        # ---- best-first loop
        steps = 0
        while self.open_heap and steps < self.max_steps:
            self.open_heap.sort(key=lambda x: (-x[0], x[1]))
            prio, node_id = self.open_heap.pop(0)
            node = self.tree.get(node_id)
            steps += 1

            if node.kind == "probe":
                hyp_key = node.input["hypothesis_key"]
                hyp = self.hypotheses[hyp_key]
                res = operators.literature_operator(
                    hyp["queries"], hyp.get("patent_queries"), per_query=self.per_query,
                )
                self._accumulate(res)
                lits = evaluate_records(res["records"], " ".join(hyp["queries"]))
                # The evaluator sees the whole evidence base collected so far
                # (every retrieved record from all expanded nodes), not only the
                # latest query's hits.
                ev = evaluate_innovation(hyp, _dedupe(self.all_records), _dedupe(self.all_patents))
                node.code = json.dumps({"queries": res["queries"], "patent_queries": res["patent_queries"]},
                                       ensure_ascii=False)
                node.result = self._strip_records(res)
                node.feedback = {"literature": lits, **ev}
                node.score = ev["score"]
                node.status = "expanded"
                self._say(
                    f"step {steps}: evaluated {hyp_key}: score={ev['score']:.3f} "
                    f"max_cov={ev['max_feature_coverage']:.2f} records={len(res['records'])} "
                    f"patents={len(res['patent_records'])}"
                )
                # update parent hypothesis node
                parent = self.tree.get(node.parent_id)
                parent.score = ev["score"]
                parent.feedback = {"score": ev["score"], "max_feature_coverage": ev["max_feature_coverage"]}
                parent.status = "accepted" if ev["max_feature_coverage"] < 0.85 else "rejected"
                self.hypotheses[hyp_key]["_eval"] = ev
                self.hypotheses[hyp_key]["_records"] = res["records"]
                self.hypotheses[hyp_key]["_patents"] = res["patent_records"]

                # If the hypothesis is too close to prior art, enqueue a refine probe
                if ev["max_feature_coverage"] >= 0.85:
                    ref = operators.refine_operator(hyp, self.hypotheses)
                    if not ref["done"]:
                        new_hyp = ref["hypothesis"]
                        self.hypotheses[new_hyp["key"]] = new_hyp
                        rnode = self._new_node(
                            parent.id, "hypothesis", new_hyp["name"], "refine",
                            f"现有技术覆盖度 {ev['max_feature_coverage']:.2f} 偏高，合并新特征组：{ref['addition']['label']}",
                            json.dumps(new_hyp["queries"], ensure_ascii=False),
                            {"hypothesis_key": new_hyp["key"]}, {"hypothesis": new_hyp},
                            {"feedback": "由 refine 算子生成"}, 0.0,
                        )
                        for q in new_hyp["queries"][-1:]:
                            p2 = self._new_node(
                                rnode.id, "probe", f"literature_operator:{new_hyp['key']}", "coding+executing",
                                f"检索 refine 后假设 {new_hyp['key']}",
                                json.dumps(q, ensure_ascii=False),
                                {"hypothesis_key": new_hyp["key"]}, {}, {"feedback": "待执行"}, 0.0,
                            )
                            self.open_heap.append((0.0, p2.id))
                elif ev["score"] >= 0.55:
                    # promising: enqueue a refine node to test the merged (stronger) hypothesis
                    ref = operators.refine_operator(hyp, self.hypotheses)
                    if not ref["done"]:
                        new_hyp = ref["hypothesis"]
                        # Only register if it is new
                        if new_hyp["key"] not in self.hypotheses:
                            self.hypotheses[new_hyp["key"]] = new_hyp
                            rnode = self._new_node(
                                parent.id, "hypothesis", new_hyp["name"], "refine",
                                "单点假设通过初步检索，继续合并下一特征组以构造更强的组合创新点",
                                json.dumps(new_hyp["queries"], ensure_ascii=False),
                                {"hypothesis_key": new_hyp["key"]}, {"hypothesis": new_hyp},
                                {"feedback": "由 refine 算子合并生成"}, 0.0,
                            )
                            p2 = self._new_node(
                                rnode.id, "probe", f"literature_operator:{new_hyp['key']}", "coding+executing",
                                f"检索组合假设 {new_hyp['key']}",
                                json.dumps(new_hyp["queries"], ensure_ascii=False),
                                {"hypothesis_key": new_hyp["key"]}, {}, {"feedback": "待执行"}, 0.0,
                            )
                            self.open_heap.append((ev["score"], p2.id))

            elif node.kind == "audit":
                hyp = self.final_hyp or self.hypotheses[node.input["hypothesis_key"]]
                res = operators.audit_operator(hyp, per_query=self.per_query)
                self._accumulate(res)
                self.audit_result = res
                audit_eval = evaluate_innovation(hyp, _dedupe(res["records"] + self.all_records),
                                                 _dedupe(res["patent_records"] + self.all_patents))
                self.audit_eval = audit_eval
                node.result = self._strip_records(res)
                node.feedback = audit_eval
                node.score = audit_eval["score"]
                node.status = "expanded"
                self._say(
                    f"step {steps}: audit score={audit_eval['score']:.3f} "
                    f"max_cov={audit_eval['max_feature_coverage']:.2f} "
                    f"patent_cov={audit_eval['patent_conflict']:.2f} "
                    f"records={len(res['records'])} patents={len(res['patent_records'])}"
                )

        # ---- pick final hypothesis
        ranked = sorted(
            [h for h in self.hypotheses.values() if "_eval" in h],
            key=lambda h: (-h["_eval"]["score"], -len(h.get("features", []))),
        )
        if not ranked:
            raise RuntimeError("agent did not evaluate any hypothesis")
        self.final_hyp = ranked[0]
        self.final_eval = self.final_hyp["_eval"]
        # Merge all collected records for the review
        final_node = self._new_node(
            root.id, "final", f"最终方案：{self.final_hyp['name']}", "select",
            "按评测器综合分选择最终创新点，并执行独立对抗式查新",
            json.dumps({"key": self.final_hyp["key"]}, ensure_ascii=False),
            {"hypothesis_key": self.final_hyp["key"]},
            {"hypothesis": self.final_hyp, "eval": self.final_eval},
            {"feedback": "当前最佳节点"}, self.final_eval["score"],
        )
        self.final_node_id = final_node.id

        # ---- independent adversarial audit node (child of final)
        audit_node = self._new_node(
            final_node.id, "audit", "对抗式查新（证明尚未被做过）", "audit",
            "用独立检索式与专利库对最终区别技术特征做覆盖度审计",
            json.dumps({"queries": operators.AUDIT_QUERIES, "patent_queries": operators.AUDIT_PATENT_QUERIES},
                       ensure_ascii=False),
            {"hypothesis_key": self.final_hyp["key"]}, {}, {"feedback": "待执行"}, 0.0,
        )
        res = operators.audit_operator(self.final_hyp, per_query=self.per_query)
        self._accumulate(res)
        self.audit_result = res
        self.audit_eval = evaluate_innovation(self.final_hyp, _dedupe(res["records"] + self.all_records),
                                              _dedupe(res["patent_records"] + self.all_patents))
        # Closest prior art in the review is reported over the full evidence base.
        self.final_eval = evaluate_innovation(self.final_hyp, _dedupe(self.all_records),
                                              _dedupe(self.all_patents))
        final_node.score = self.final_eval["score"]
        final_node.feedback = {"feedback": "当前最佳节点", **{k: v for k, v in self.final_eval.items() if k != "closest_prior_art"}}
        final_node.result = {"hypothesis_key": self.final_hyp["key"], "hypothesis": self.final_hyp,
                             "eval_summary": final_node.feedback}
        self.audit_eval = evaluate_innovation(self.final_hyp, _dedupe(res["records"] + self.all_records),
                                              _dedupe(res["patent_records"] + self.all_patents))
        audit_node.score = self.audit_eval["score"]
        audit_node.feedback = self.audit_eval
        audit_node.result = self._strip_records(res)
        audit_node.feedback = self.audit_eval
        audit_node.score = self.audit_eval["score"]
        audit_node.status = "expanded"
        self._say(
            f"audit score={self.audit_eval['score']:.3f} "
            f"max_cov={self.audit_eval['max_feature_coverage']:.2f} "
            f"patent_cov={self.audit_eval['patent_conflict']:.2f}"
        )

        # ---- summarization operator -> review + patent draft
        # Deduplicate records across all hypotheses for the final review.
        review_records = _dedupe(self.all_records)
        review_patents = _dedupe(self.all_patents)
        review = operators.render_review(
            self.final_hyp, self.final_eval, review_records, review_patents,
            self.tree, self.tool_log, self.audit_result, self.audit_eval, topic=self.topic,
        )
        patent = operators.render_patent_draft(self.final_hyp, self.final_eval)

        Path(out_review).write_text(review, encoding="utf-8")
        Path(out_patent).write_text(patent, encoding="utf-8")

        journal = {
            "topic": self.topic,
            "tree": self.tree.to_dict(),
            "final_hypothesis": {k: v for k, v in self.final_hyp.items() if not k.startswith("_")},
            "final_eval": self.final_eval,
            "audit_eval": self.audit_eval,
            "tool_log": self.tool_log,
            "records": review_records,
            "patent_records": review_patents,
            "hypotheses_evaluated": {
                k: {
                    "score": h["_eval"]["score"],
                    "max_feature_coverage": h["_eval"]["max_feature_coverage"],
                    "novelty_gap": h["_eval"]["novelty_gap"],
                    "patentability": h["_eval"]["patentability"],
                }
                for k, h in self.hypotheses.items() if "_eval" in h
            },
        }
        Path(journal_path).parent.mkdir(parents=True, exist_ok=True)
        Path(journal_path).write_text(json.dumps(journal, ensure_ascii=False, indent=2, default=str),
                                      encoding="utf-8")
        self._say(f"review written to {out_review} ({len(review)} chars), patent draft to {out_patent}")
        self._say(f"journal written to {journal_path} ({len(self.tree.nodes)} nodes, "
                  f"{len(review_records)} records, {len(review_patents)} patents)")
        self._say(
            f"FINAL: {self.final_hyp['key']} score={self.final_eval['score']:.3f} "
            f"max_cov={self.final_eval['max_feature_coverage']:.2f} "
            f"novelty_gap={self.final_eval['novelty_gap']:.2f}"
        )
        return journal
