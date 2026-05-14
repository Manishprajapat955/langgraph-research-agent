"""
api/main.py
-----------
FastAPI application exposing the LangGraph research agent via REST API.
Supports both synchronous and streaming (SSE) responses.
"""

import uuid
import asyncio
import json
from typing import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse
from dotenv import load_dotenv

from api.schemas import ResearchRequest, ResearchResponse, StatusResponse
from graph.builder import build_graph
from graph.state import ResearchState
from utils.logger import get_logger

load_dotenv()
logger = get_logger("API")

# In-memory store for active runs (use Redis in production)
active_runs: dict[str, dict] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the graph once at startup."""
    logger.info("🚀 Building LangGraph research pipeline...")
    app.state.graph = build_graph(use_checkpointing=True)
    logger.info("✅ Graph ready")
    yield
    logger.info("👋 Shutting down")


app = FastAPI(
    title="LangGraph Research Agent API",
    description="Multi-agent research pipeline powered by LangGraph",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root():
    return FileResponse("frontend/index.html")


@app.post("/research", response_model=ResearchResponse, status_code=202)
async def start_research(request: ResearchRequest, background_tasks: BackgroundTasks):
    """
    Start a new research run.
    Returns a run_id to poll or stream results.
    """
    run_id = str(uuid.uuid4())

    active_runs[run_id] = {
        "run_id": run_id,
        "query": request.query,
        "status": "queued",
        "events": [],
        "final_report": None,
        "sources": [],
        "confidence_score": 0.0,
    }

    background_tasks.add_task(_run_graph, run_id, request.query)

    logger.info(f"📬 Research queued: {run_id} | Query: {request.query[:60]}")
    return ResearchResponse(run_id=run_id, status="queued")


@app.get("/research/{run_id}/status", response_model=StatusResponse)
async def get_status(run_id: str):
    """Get current status of a research run."""
    run = _get_run(run_id)
    return StatusResponse(
        run_id=run_id,
        status=run["status"],
        confidence_score=run.get("confidence_score", 0.0),
    )


@app.get("/research/{run_id}/report")
async def get_report(run_id: str):
    """Get the final report once the run is complete."""
    run = _get_run(run_id)

    if run["status"] != "done":
        raise HTTPException(status_code=202, detail=f"Run not complete. Status: {run['status']}")

    return {
        "run_id": run_id,
        "query": run["query"],
        "report": run["final_report"],
        "sources": run["sources"],
        "confidence_score": run["confidence_score"],
    }


@app.get("/research/{run_id}/stream")
async def stream_events(run_id: str):
    """
    Server-Sent Events (SSE) stream — emits events as the graph progresses.
    
    Events emitted:
    - status_update: {status, message}
    - node_complete: {node, output_keys}
    - report_ready:  {report}
    - error:         {error}
    """
    _get_run(run_id)  # Validate run exists

    async def event_generator() -> AsyncGenerator[dict, None]:
        last_index = 0
        while True:
            run = active_runs.get(run_id, {})
            events = run.get("events", [])

            # Emit any new events
            for event in events[last_index:]:
                yield {"event": event["type"], "data": json.dumps(event["data"])}
                last_index += 1

            # If done, emit final and stop
            if run.get("status") in ("done", "error"):
                if run.get("status") == "done":
                    yield {
                        "event": "report_ready",
                        "data": json.dumps({"report": run.get("final_report")})
                    }
                break

            await asyncio.sleep(0.5)

    return EventSourceResponse(event_generator())


@app.get("/runs")
async def list_runs():
    """List all research runs."""
    return [
        {
            "run_id": k,
            "query": v["query"][:80],
            "status": v["status"],
            "confidence_score": v.get("confidence_score", 0),
        }
        for k, v in active_runs.items()
    ]


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _get_run(run_id: str) -> dict:
    if run_id not in active_runs:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    return active_runs[run_id]


async def _run_graph(run_id: str, query: str):
    """
    Background task: streams the LangGraph execution and updates active_runs.
    """
    run = active_runs[run_id]
    graph = app.state.graph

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

    config = {"configurable": {"thread_id": run_id}}

    try:
        run["status"] = "running"
        run["events"].append({
            "type": "status_update",
            "data": {"status": "running", "message": "Graph execution started"}
        })

        # Stream graph execution node by node
        async for event in graph.astream(initial_state, config=config):
            for node_name, node_output in event.items():
                logger.info(f"  📍 Node completed: {node_name}")

                # Update run state from node output
                if isinstance(node_output, dict):
                    if "status" in node_output:
                        run["status"] = node_output["status"]
                    if "final_report" in node_output and node_output["final_report"]:
                        run["final_report"] = node_output["final_report"]
                    if "sources" in node_output:
                        run["sources"] = node_output["sources"]
                    if "confidence_score" in node_output:
                        run["confidence_score"] = node_output["confidence_score"]

                run["events"].append({
                    "type": "node_complete",
                    "data": {
                        "node": node_name,
                        "status": run["status"],
                        "output_keys": list(node_output.keys()) if isinstance(node_output, dict) else [],
                    }
                })

        run["status"] = "done"
        logger.info(f"✅ Run {run_id} complete")

    except Exception as e:
        logger.error(f"❌ Run {run_id} failed: {e}")
        run["status"] = "error"
        run["events"].append({
            "type": "error",
            "data": {"error": str(e)}
        })
