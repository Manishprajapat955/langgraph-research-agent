"""
agents/researcher.py
--------------------
The Researcher Agent searches the web for each sub-task and
collects findings + source URLs.
"""

import os
from typing import List
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from graph.state import ResearchState
from utils.logger import get_logger

logger = get_logger("ResearcherAgent")

RESEARCHER_SYSTEM_PROMPT = """You are a meticulous Research Analyst. For the given sub-question, 
analyze the provided search results and extract the most relevant, accurate information.

Your response must be a structured summary covering:
1. Direct answer to the sub-question
2. Key facts and data points
3. Any conflicting information or caveats
4. Confidence level (low/medium/high) based on source quality

Be factual and cite which results support your claims.
"""


def _get_tools():
    """Initialize search tools."""
    tools = []

    # Tavily search (best for recent info)
    tavily_key = os.getenv("TAVILY_API_KEY")
    if tavily_key:
        tavily = TavilySearchResults(max_results=3)
        tools.append(("tavily", tavily))
    else:
        logger.warning("TAVILY_API_KEY not set — Tavily search disabled")

    # Wikipedia (good for background/factual info)
    wiki = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=2))
    tools.append(("wikipedia", wiki))

    return tools


def _search_for_task(task: str, tools: list) -> tuple[str, List[str]]:
    """
    Run all available tools for a sub-task and aggregate results.
    Returns (combined_results_text, list_of_sources)
    """
    all_results = []
    sources = []

    for tool_name, tool in tools:
        try:
            result = tool.invoke(task)

            if tool_name == "tavily" and isinstance(result, list):
                for item in result:
                    if isinstance(item, dict):
                        all_results.append(f"[{tool_name}] {item.get('content', '')}")
                        url = item.get("url", "")
                        if url:
                            sources.append(url)
            else:
                all_results.append(f"[{tool_name}] {str(result)[:1500]}")

        except Exception as e:
            logger.warning(f"Tool {tool_name} failed for task '{task[:50]}': {e}")

    combined = "\n\n".join(all_results) if all_results else "No search results found."
    return combined, sources


def researcher_node(state: ResearchState) -> dict:
    """
    Iterates through all sub-tasks, searches for each, and summarizes findings.
    On retry loops (iteration > 0), re-researches tasks flagged by the Critic.
    """
    iteration = state.get("iteration", 0)
    logger.info(f"🔍 Researcher starting (iteration {iteration})")

    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2)
    tools = _get_tools()

    sub_tasks = state["sub_tasks"]
    existing_results = state.get("research_results", [])
    all_sources = list(state.get("sources", []))

    new_results = []
    new_messages = []

    for task in sub_tasks:
        logger.info(f"  🔎 Researching: {task[:60]}...")

        # Search
        raw_results, task_sources = _search_for_task(task, tools)
        all_sources.extend(task_sources)

        # Summarize with LLM
        messages = [
            SystemMessage(content=RESEARCHER_SYSTEM_PROMPT),
            HumanMessage(content=f"Sub-question: {task}\n\nSearch Results:\n{raw_results[:3000]}")
        ]

        response = llm.invoke(messages)
        new_messages.append(response)

        new_results.append({
            "sub_task": task,
            "findings": response.content,
            "sources": task_sources,
        })
        logger.info(f"  ✅ Done: {task[:40]}")

    # Deduplicate sources
    unique_sources = list(dict.fromkeys(all_sources))

    return {
        "research_results": new_results,
        "sources": unique_sources,
        "iteration": iteration + 1,
        "status": "critiquing",
        "messages": new_messages,
    }
