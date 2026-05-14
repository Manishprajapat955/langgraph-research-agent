"""
agents/writer.py
----------------
The Writer Agent synthesizes all research findings into a clean,
structured markdown report ready for the user.
"""

from datetime import datetime
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from graph.state import ResearchState
from utils.logger import get_logger

logger = get_logger("WriterAgent")

WRITER_SYSTEM_PROMPT = """You are a professional Research Report Writer.

Synthesize the provided research into a clear, well-structured markdown report.

The report must include:
1. **Executive Summary** (2-3 sentences)
2. **Key Findings** (bullet points with the most important facts)
3. **Detailed Analysis** (one section per research sub-task)
4. **Conclusion** (synthesized takeaway)
5. **Sources** (numbered list)

Guidelines:
- Use clear, professional language
- Include specific data points and statistics where available
- Note confidence levels for key claims if there's uncertainty
- Keep the report factual and objective
- Format cleanly in Markdown
"""


def writer_node(state: ResearchState) -> dict:
    """
    Generates the final polished research report.
    This is the TERMINAL NODE of the graph.
    """
    logger.info("✍️  Writer generating final report...")

    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.3)

    # Compile all research for the writer
    research_block = f"# Research Query\n{state['query']}\n\n"
    research_block += f"# Confidence Score: {state.get('confidence_score', 0):.0%}\n\n"

    if state.get("critique"):
        research_block += f"# Critic Notes\n{state['critique']}\n\n"

    research_block += "# Research Findings\n"
    for i, result in enumerate(state["research_results"], 1):
        research_block += f"\n## Sub-task {i}: {result['sub_task']}\n"
        research_block += f"{result['findings']}\n"

    if state.get("sources"):
        research_block += "\n# Raw Sources Collected\n"
        for url in state["sources"]:
            research_block += f"- {url}\n"

    messages = [
        SystemMessage(content=WRITER_SYSTEM_PROMPT),
        HumanMessage(content=research_block)
    ]

    response = llm.invoke(messages)

    # Add metadata header to the report
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M UTC")
    metadata_header = f"""---
**Research Report** | Generated: {timestamp}  
**Confidence Score:** {state.get('confidence_score', 0):.0%} | **Sources:** {len(state.get('sources', []))}
---

"""
    final_report = metadata_header + response.content

    logger.info("✅ Writer complete — final report ready")

    return {
        "final_report": final_report,
        "status": "done",
        "messages": [response],
    }
