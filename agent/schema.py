"""Solution-tree data structures (AIDE-style journal).

The agent borrows the four core modules of AIDE (Heuristic Best-First Search over
a solution tree, Jiang et al., 2025, arXiv:2502.13138) described in Hung-yi
Lee's ML 2026 Spring HW2:

1. evaluator          -> agent/evaluator.py
2. solution tree      -> Node / SolutionTree in this file
3. search policy      -> agent/search.py (best-first by heuristic score)
4. summarization      -> agent/operators.py (propose / refine / summarize operators)
   + coding/search    -> agent/operators.py (tool-executing operator)

Each node keeps the plan, executed code/query, execution result, evaluator
feedback and a content hash, so the whole search is replayable from the journal.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def content_hash(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass
class Node:
    id: int
    parent_id: int | None
    kind: str                      # root | hypothesis | probe | audit | final
    name: str
    operator: str
    plan: str
    code: str                      # executed query / command (journal "code" artifact)
    input: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] = field(default_factory=dict)
    feedback: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0
    status: str = "open"           # open | expanded | accepted | rejected
    children: list[int] = field(default_factory=list)
    created_at: str = field(default_factory=_utc_now)

    def digest(self) -> str:
        return content_hash(
            {
                "id": self.id,
                "parent_id": self.parent_id,
                "name": self.name,
                "operator": self.operator,
                "input": self.input,
                "result": {k: v for k, v in self.result.items() if k not in {"records"}},
                "feedback": self.feedback,
                "score": self.score,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["digest"] = self.digest()
        return data


class SolutionTree:
    """Append-only solution tree persisted as ``journal.json``."""

    def __init__(self) -> None:
        self.nodes: dict[int, Node] = {}
        self.next_id = 1
        self.root_id: int | None = None

    def add(self, node: Node) -> Node:
        if node.id == 0:
            node.id = self.next_id
            self.next_id += 1
        self.nodes[node.id] = node
        if node.parent_id is not None and node.parent_id in self.nodes:
            self.nodes[node.parent_id].children.append(node.id)
        if self.root_id is None:
            self.root_id = node.id
        return node

    def get(self, node_id: int) -> Node:
        return self.nodes[node_id]

    def children(self, node_id: int) -> list[Node]:
        return [self.nodes[c] for c in self.nodes[node_id].children]

    def leaves(self) -> list[Node]:
        return [n for n in self.nodes.values() if not n.children]

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_id": self.root_id,
            "next_id": self.next_id,
            "nodes": [self.nodes[i].to_dict() for i in sorted(self.nodes)],
        }

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2, default=str)
