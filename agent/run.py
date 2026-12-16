"""Command line entry point: python -m agent.run --out ..."""
from __future__ import annotations

import argparse
import os
import sys

from .search import DEFAULT_OUT_PATENT, DEFAULT_OUT_REVIEW, ResearchAgent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="OrderDP literature & innovation-novelty agent (AIDE-style best-first search)"
    )
    parser.add_argument("--topic", default="OrderDP dynamic data pruning", help="research topic")
    parser.add_argument("--out", default=DEFAULT_OUT_REVIEW, help="output review markdown path")
    parser.add_argument("--patent-out", default=DEFAULT_OUT_PATENT, help="output patent draft path")
    parser.add_argument("--journal", default="agent/journal.json", help="output solution-tree journal")
    parser.add_argument("--max-steps", type=int, default=30, help="max best-first expansions")
    parser.add_argument("--per-query", type=int, default=6, help="results per query per source")
    parser.add_argument("--quiet", action="store_true", help="suppress progress logs")
    args = parser.parse_args(argv)

    agent = ResearchAgent(topic=args.topic, max_steps=args.max_steps, per_query=args.per_query,
                          verbose=not args.quiet)
    agent.run(out_review=args.out, out_patent=args.patent_out, journal_path=args.journal)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
