"""
run.py
------
CLI entry point to run the research agent directly (without API).
Great for testing and demos.

Usage:
    python run.py "What is the impact of AI on healthcare?"
    python run.py  # Uses default query
"""

import asyncio
import sys
from dotenv import load_dotenv
from graph.builder import build_graph
from graph.state import ResearchState

load_dotenv()

DEFAULT_QUERY = "What are the latest developments in large language models in 2024?"


async def main(query: str):
    print("\n" + "═" * 60)
    print("  🤖 LangGraph Multi-Agent Research System")
    print("═" * 60)
    print(f"  Query: {query}")
    print("═" * 60 + "\n")

    graph = build_graph(use_checkpointing=False)

    initial_state: ResearchState = {
        "query": query,
        "sub_tasks": [],
        "research_results": [],
        "critique": None,
        "confidence_score": 0.0,
        "iteration": 0,
        "final_report": None,
        "messages": [],
        "sources": [],
        "status": "planning",
    }

    print("🔄 Starting graph execution...\n")

    async for event in graph.astream(initial_state):
        for node_name, output in event.items():
            status = output.get("status", "") if isinstance(output, dict) else ""
            icon = {
                "researching": "🔍",
                "critiquing": "🧐",
                "writing": "✍️",
                "done": "✅",
            }.get(status, "📍")
            print(f"  {icon} Node '{node_name}' completed → status: {status}")

            if node_name == "critic" and isinstance(output, dict):
                score = output.get("confidence_score", 0)
                print(f"     Confidence: {score:.0%}")

    # Get final state
    final_state = await graph.ainvoke(initial_state)

    print("\n" + "═" * 60)
    print("  📄 FINAL REPORT")
    print("═" * 60)
    print(final_state.get("final_report", "No report generated"))
    print("\n" + "═" * 60)
    print(f"  Sources: {len(final_state.get('sources', []))}")
    print(f"  Confidence: {final_state.get('confidence_score', 0):.0%}")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else DEFAULT_QUERY
    asyncio.run(main(query))
