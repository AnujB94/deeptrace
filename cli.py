#!/usr/bin/env python3
"""
Semantic Research Engine — CLI
Usage:
    python cli.py "how to get into quant finance in mumbai"
    python cli.py --json "best way to learn Rust as a Python dev"
"""

import argparse
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from engine import run_pipeline


PLATFORM_ICONS = {
    "reddit": "🟠",
    "twitter": "🐦",
    "medium": "📝",
    "quora": "🔵",
}


def print_result(result, as_json: bool = False):
    if as_json:
        output = {
            "query": result.query,
            "intent": result.intent,
            "summary": result.summary,
            "patterns": result.patterns,
            "posts": [
                {
                    "platform": p.platform,
                    "url": p.url,
                    "relevance": p.relevance_score,
                    "extracted": p.extracted,
                }
                for p in result.posts
            ],
        }
        print(json.dumps(output, indent=2))
        return

    # Pretty-print
    W = 70
    print("\n" + "═" * W)
    print(f"  🔍  {result.query}")
    print("═" * W)

    # Intent
    intent = result.intent
    print(f"\n  Topic    : {intent.get('topic', '-')}")
    print(f"  Location : {intent.get('location', '-')}")
    print(f"  Intent   : {intent.get('intent', '-')}")

    # Summary
    print("\n" + "─" * W)
    print("  SUMMARY")
    print("─" * W)
    for line in result.summary.split("\n"):
        print(f"  {line}")

    # Patterns
    if result.patterns:
        print("\n" + "─" * W)
        print("  PATTERNS DISCOVERED")
        print("─" * W)
        for p in result.patterns:
            pct = p.get("percentage", "?")
            label = p.get("label", "?")
            desc = p.get("description", "")
            print(f"\n  [{pct}%] {label}")
            if desc:
                print(f"        {desc}")
            steps = p.get("key_steps", [])
            if steps:
                print(f"        → {' → '.join(steps)}")

    # Top sources
    if result.posts:
        print("\n" + "─" * W)
        print("  TOP SOURCES")
        print("─" * W)
        for i, post in enumerate(result.posts[:8], 1):
            icon = PLATFORM_ICONS.get(post.platform, "🔗")
            score = f"{post.relevance_score:.0%}"
            print(f"\n  {i}. {icon} {post.platform.upper()}  [{score}]")
            snippet = post.text[:200].replace("\n", " ")
            print(f"     {snippet}...")
            if post.url:
                print(f"     🔗 {post.url}")

    print("\n" + "═" * W + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Semantic Research Engine — find real experiences on the internet"
    )
    parser.add_argument("query", help="Your research query in natural language")
    parser.add_argument(
        "--json", action="store_true", dest="as_json", help="Output raw JSON"
    )
    args = parser.parse_args()

    if not os.getenv("GROQ_API_KEY"):
        print("❌  GROQ_API_KEY not set. Run: export GROQ_API_KEY=sk-...")
        sys.exit(1)

    result = asyncio.run(run_pipeline(args.query))
    print_result(result, as_json=args.as_json)


if __name__ == "__main__":
    main()
