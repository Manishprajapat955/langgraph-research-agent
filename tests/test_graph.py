"""
tests/test_graph.py
-------------------
Unit and integration tests for the research agent pipeline.
"""

import pytest
from unittest.mock import patch, MagicMock
from langchain_core.messages import AIMessage

from graph.state import ResearchState
from agents.planner import planner_node
from agents.critic import route_after_critic


# ─── Unit Tests ───────────────────────────────────────────────────────────────

class TestPlannerNode:

    @patch("agents.planner.ChatOpenAI")
    def test_returns_sub_tasks(self, mock_llm_class):
        """Planner should parse and return sub-tasks."""
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(
            content='["What is X?", "How does Y work?", "What are examples of Z?"]'
        )
        mock_llm_class.return_value = mock_llm

        state: ResearchState = {
            "query": "Test query about AI",
            "sub_tasks": [], "research_results": [], "critique": None,
            "confidence_score": 0.0, "iteration": 0, "final_report": None,
            "messages": [], "sources": [], "status": "planning",
        }

        result = planner_node(state)

        assert "sub_tasks" in result
        assert len(result["sub_tasks"]) == 3
        assert result["status"] == "researching"
        assert result["iteration"] == 0

    @patch("agents.planner.ChatOpenAI")
    def test_fallback_on_bad_json(self, mock_llm_class):
        """Planner should fall back to using query as single task if JSON invalid."""
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = AIMessage(content="Not valid JSON at all!")
        mock_llm_class.return_value = mock_llm

        state: ResearchState = {
            "query": "My query",
            "sub_tasks": [], "research_results": [], "critique": None,
            "confidence_score": 0.0, "iteration": 0, "final_report": None,
            "messages": [], "sources": [], "status": "planning",
        }

        result = planner_node(state)
        assert result["sub_tasks"] == ["My query"]


class TestCriticRouting:

    def _state(self, confidence: float, iteration: int) -> ResearchState:
        return {
            "query": "test", "sub_tasks": [], "research_results": [],
            "critique": "test critique", "confidence_score": confidence,
            "iteration": iteration, "final_report": None,
            "messages": [], "sources": [], "status": "critiquing",
        }

    def test_routes_to_writer_when_confident(self):
        state = self._state(confidence=0.85, iteration=1)
        assert route_after_critic(state) == "writer"

    def test_routes_to_researcher_when_low_confidence(self):
        state = self._state(confidence=0.50, iteration=1)
        assert route_after_critic(state) == "researcher"

    def test_forces_writer_at_max_iterations(self):
        """Even low confidence should go to writer if max iterations reached."""
        state = self._state(confidence=0.30, iteration=3)
        assert route_after_critic(state) == "writer"

    def test_exactly_at_threshold_proceeds(self):
        state = self._state(confidence=0.75, iteration=1)
        assert route_after_critic(state) == "writer"


# ─── Integration Test (requires API keys) ────────────────────────────────────

@pytest.mark.integration
@pytest.mark.asyncio
async def test_full_pipeline():
    """
    Full end-to-end integration test.
    Requires: OPENAI_API_KEY and TAVILY_API_KEY set in environment.
    Run with: pytest tests/ -m integration -v
    """
    from graph.builder import build_graph
    from graph.state import ResearchState

    graph = build_graph(use_checkpointing=False)

    initial_state: ResearchState = {
        "query": "What is LangGraph and how does it differ from LangChain?",
        "sub_tasks": [], "research_results": [], "critique": None,
        "confidence_score": 0.0, "iteration": 0, "final_report": None,
        "messages": [], "sources": [], "status": "planning",
    }

    final_state = await graph.ainvoke(initial_state)

    assert final_state["final_report"] is not None
    assert len(final_state["final_report"]) > 100
    assert final_state["status"] == "done"
    assert final_state["confidence_score"] > 0
