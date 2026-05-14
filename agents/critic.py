"""
agents/critic.py
----------------
The Critic Agent fact-checks the research, assigns a confidence score,
and decides whether to send back for more research or proceed to writing.
"""

import json
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from graph.state import ResearchState
from utils.logger import get_logger

logger = get_logger("CriticAgent")

CRITIC_SYSTEM_PROMPT = """You are a rigorous Research Critic and Fact-Checker.

Evaluate the research findings below and return a JSON object with exactly these fields:
{
  "confidence_score": <float 0.0-1.0>,
  "critique": "<string: what's missing, weak, or needs improvement>",
  "approved": <boolean: true if confidence >= 0.75, else false>,
  "missing_aspects": ["<aspect 1>", "<aspect 2>"]
}

Scoring guide:
- 0.9-1.0: Comprehensive, well-sourced, covers all aspects
- 0.75-0.89: Good coverage, minor gaps, proceed to writing
- 0.5-0.74: Significant gaps, needs another research pass
- 0.0-0.49: Very poor, critical information missing

Return ONLY the JSON object, no other text.
"""


def critic_node(state: ResearchState) -> dict:
    """
    Evaluates research quality and sets confidence_score.
    The routing function uses this score to decide next step.
    """
    logger.info("🧐 Critic evaluating research quality...")

    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)  # Use smarter model for critique

    # Format research for review
    research_summary = f"Original Query: {state['query']}\n\n"
    for i, result in enumerate(state["research_results"], 1):
        research_summary += f"--- Sub-task {i}: {result['sub_task']} ---\n"
        research_summary += f"{result['findings'][:800]}\n\n"

    messages = [
        SystemMessage(content=CRITIC_SYSTEM_PROMPT),
        HumanMessage(content=f"Research to evaluate:\n\n{research_summary}")
    ]

    response = llm.invoke(messages)

    # Parse critic response
    try:
        raw = response.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        critic_data = json.loads(raw.strip())

        confidence = float(critic_data.get("confidence_score", 0.5))
        critique = critic_data.get("critique", "No critique provided")
        approved = critic_data.get("approved", confidence >= 0.75)

    except (json.JSONDecodeError, KeyError, ValueError) as e:
        logger.warning(f"Failed to parse critic JSON: {e}. Defaulting to 0.6")
        confidence = 0.6
        critique = response.content
        approved = False

    logger.info(f"  📊 Confidence Score: {confidence:.2f} | Approved: {approved}")
    if not approved:
        logger.info(f"  🔁 Sending back for more research: {critique[:100]}")

    return {
        "confidence_score": confidence,
        "critique": critique,
        "status": "writing" if approved else "researching",
        "messages": [response],
    }


def route_after_critic(state: ResearchState) -> str:
    """
    Conditional edge function: decides whether to loop back to researcher
    or proceed to the writer.

    Returns:
        "researcher" — if confidence is low and we haven't hit max iterations
        "writer"     — if confidence is high enough OR we've hit max iterations
    """
    max_iterations = int(__import__("os").getenv("MAX_RESEARCH_ITERATIONS", "3"))
    threshold = float(__import__("os").getenv("CONFIDENCE_THRESHOLD", "0.75"))

    confidence = state.get("confidence_score", 0.0)
    iteration = state.get("iteration", 0)

    if confidence >= threshold:
        logger.info(f"✅ Confidence {confidence:.2f} >= {threshold} → Writing report")
        return "writer"
    elif iteration >= max_iterations:
        logger.warning(f"⚠️ Max iterations ({max_iterations}) reached → Forcing write")
        return "writer"
    else:
        logger.info(f"🔁 Confidence {confidence:.2f} < {threshold} → More research needed")
        return "researcher"
