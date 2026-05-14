"""
graph/builder.py
----------------
Constructs and compiles the LangGraph StateGraph.

This is the HEART of the project — where all agents are wired together
into a stateful, conditional workflow.
"""

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from graph.state import ResearchState
from agents.planner import planner_node
from agents.researcher import researcher_node
from agents.critic import critic_node, route_after_critic
from agents.writer import writer_node
from utils.logger import get_logger

logger = get_logger("GraphBuilder")


def build_graph(use_checkpointing: bool = True):
    """
    Builds and compiles the research agent graph.

    Graph topology:
    
        START
          │
          ▼
       planner ──────────────────────────────────►┐
          │                                       │
          ▼                                       │
      researcher ◄──────────────────────────────┐ │
          │                                     │ │
          ▼                                     │ │
        critic ──(confidence < 0.75 & iter<3)──┘ │
          │                                       │
          └──(confidence >= 0.75 OR max iter)──► writer
                                                   │
                                                   ▼
                                                  END

    Args:
        use_checkpointing: If True, uses SQLite to persist state
                           (enables resuming interrupted runs)
    
    Returns:
        Compiled LangGraph app
    """

    # 1. Create the graph with our state schema
    workflow = StateGraph(ResearchState)

    # 2. Add all agent nodes
    workflow.add_node("planner",    planner_node)
    workflow.add_node("researcher", researcher_node)
    workflow.add_node("critic",     critic_node)
    workflow.add_node("writer",     writer_node)

    # 3. Set entry point
    workflow.set_entry_point("planner")

    # 4. Add standard edges (always go from A → B)
    workflow.add_edge("planner",    "researcher")
    workflow.add_edge("researcher", "critic")
    workflow.add_edge("writer",     END)

    # 5. Add conditional edge from critic
    #    route_after_critic() returns "researcher" or "writer"
    workflow.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "researcher": "researcher",   # Loop: needs more research
            "writer":     "writer",       # Proceed: confident enough
        }
    )

    # 6. Compile with optional checkpointing (persistence)
    if use_checkpointing:
        memory = MemorySaver()
        app = workflow.compile(checkpointer=memory)
        logger.info("✅ Graph compiled WITH checkpointing (MemorySaver)")
    else:
        app = workflow.compile()
        logger.info("✅ Graph compiled WITHOUT checkpointing")

    return app


def get_graph_diagram(app) -> str:
    """Returns ASCII diagram of the graph (useful for debugging)."""
    try:
        return app.get_graph().draw_ascii()
    except Exception:
        return "Graph diagram unavailable"
