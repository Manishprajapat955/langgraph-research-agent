"""
agents/planner.py
-----------------
The Planner Agent breaks the user's query into focused sub-tasks
that the Researcher can tackle one by one.
"""

import json
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from graph.state import ResearchState
from utils.logger import get_logger

logger = get_logger("PlannerAgent")

PLANNER_SYSTEM_PROMPT = """You are a Research Planner. Your job is to decompose a complex research question 
into 3-5 focused, non-overlapping sub-questions that together answer the original query.

Rules:
- Each sub-question should be independently researchable
- Be specific and concrete
- Cover different aspects: background, current state, implications, examples
- Return ONLY a JSON array of strings, no other text

Example output:
["What is quantum computing and how does it work?", "What are the latest breakthroughs in 2024?", "Which companies are leading quantum research?"]
"""


def planner_node(state: ResearchState) -> dict:
    """
    Takes the user's query and returns a list of sub-tasks.
    This is the ENTRY POINT of the graph.
    """
    logger.info(f"📋 Planner starting for query: {state['query'][:80]}...")

    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=f"Research query: {state['query']}")
    ]

    response = llm.invoke(messages)

    try:
        # Parse the JSON array of sub-tasks
        raw = response.content.strip()
        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        sub_tasks = json.loads(raw.strip())
    except (json.JSONDecodeError, IndexError):
        # Fallback: treat whole response as a single task
        logger.warning("Failed to parse planner JSON, using query as single task")
        sub_tasks = [state["query"]]

    logger.info(f"✅ Planner generated {len(sub_tasks)} sub-tasks")
    for i, task in enumerate(sub_tasks, 1):
        logger.info(f"  {i}. {task}")

    return {
        "sub_tasks": sub_tasks,
        "status": "researching",
        "messages": [response],
        "iteration": 0,
        "confidence_score": 0.0,
        "research_results": [],
        "sources": [],
    }
