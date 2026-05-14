# 🤖 Multi-Agent Research Assistant — LangGraph

> An agentic AI system that autonomously researches topics, verifies facts, and generates structured reports using LangGraph's stateful multi-agent orchestration.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-green)
![LangChain](https://img.shields.io/badge/LangChain-0.3+-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-red)

---

## 🏗️ Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────┐
│        LangGraph Orchestrator        │
│  ┌──────────┐    ┌───────────────┐  │
│  │ Planner  │───►│  Researcher   │  │
│  │  Agent   │    │    Agent      │  │
│  └──────────┘    └───────┬───────┘  │
│                          │          │
│  ┌──────────┐    ┌───────▼───────┐  │
│  │  Writer  │◄───│   Critic /    │  │
│  │  Agent   │    │ Fact Checker  │  │
│  └────┬─────┘    └───────────────┘  │
│       │                             │
└───────┼─────────────────────────────┘
        │
        ▼
   Final Report (Markdown / JSON)
```

### Agents
| Agent | Role |
|-------|------|
| **Planner** | Breaks the user query into sub-tasks |
| **Researcher** | Searches the web / tools for each sub-task |
| **Critic** | Fact-checks and scores confidence |
| **Writer** | Synthesizes findings into a clean report |

---

## 🚀 Features

- ✅ **Stateful Graph Execution** — LangGraph manages agent state across nodes
- ✅ **Conditional Routing** — Critic can send research back for another pass
- ✅ **Tool Use** — Web search, Wikipedia, ArXiv, Calculator
- ✅ **Human-in-the-Loop** — Optional approval step before final report
- ✅ **FastAPI Backend** — REST API to trigger and stream agent runs
- ✅ **Streaming Support** — Real-time token streaming via SSE
- ✅ **Checkpointing** — Resume interrupted runs (LangGraph persistence)

---

## 📁 Project Structure

```
langgraph-research-agent/
├── agents/
│   ├── planner.py        # Breaks query into sub-tasks
│   ├── researcher.py     # Searches & gathers info
│   ├── critic.py         # Fact-checks, scores confidence
│   └── writer.py         # Synthesizes final report
├── tools/
│   ├── web_search.py     # Tavily / DuckDuckGo search
│   ├── wikipedia.py      # Wikipedia tool wrapper
│   └── calculator.py     # Math tool
├── graph/
│   ├── state.py          # AgentState TypedDict
│   ├── nodes.py          # Node functions
│   └── builder.py        # Graph construction & compilation
├── api/
│   ├── main.py           # FastAPI app
│   └── schemas.py        # Pydantic models
├── frontend/
│   └── index.html        # Simple UI to interact with the agent
├── utils/
│   └── logger.py         # Colored logging
├── .env.example
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/langgraph-research-agent.git
cd langgraph-research-agent

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Environment Variables

```bash
cp .env.example .env
# Fill in your keys in .env
```

Required keys:
```
OPENAI_API_KEY=sk-...
TAVILY_API_KEY=tvly-...       # Free at tavily.com
LANGCHAIN_API_KEY=...          # Optional: for LangSmith tracing
LANGCHAIN_TRACING_V2=true      # Optional
```

### 3. Run the API

```bash
uvicorn api.main:app --reload --port 8000
```

### 4. Open the Frontend

Open `frontend/index.html` in your browser, or go to:
```
http://localhost:8000/docs   # Swagger UI
```

---

## 📡 API Usage

### Start a Research Run

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the latest advancements in quantum computing in 2024?"}'
```

Response:
```json
{
  "run_id": "abc-123",
  "status": "started"
}
```

### Stream Results (SSE)

```bash
curl http://localhost:8000/research/abc-123/stream
```

### Get Final Report

```bash
curl http://localhost:8000/research/abc-123/report
```

---

## 🔄 LangGraph Flow

```python
# The graph has 4 nodes with conditional edges:

graph.add_node("planner",    planner_node)
graph.add_node("researcher", researcher_node)
graph.add_node("critic",     critic_node)
graph.add_node("writer",     writer_node)

# Flow: planner → researcher → critic → (loop back OR writer) → END
graph.add_conditional_edges(
    "critic",
    route_after_critic,          # Returns "researcher" or "writer"
    {"researcher": "researcher", "writer": "writer"}
)
```

The **Critic** can route back to Researcher up to `MAX_ITERATIONS` (default: 3) times if confidence score is below threshold.

---

## 🧪 Run Tests

```bash
pytest tests/ -v
```

---

## 📊 Example Output

**Query:** *"Explain the impact of LLMs on software engineering jobs"*

```
📋 RESEARCH REPORT
==================
Topic: Impact of LLMs on Software Engineering Jobs
Confidence Score: 87%
Sources: 5

## Summary
Large Language Models (LLMs) are reshaping software engineering...

## Key Findings
1. Code generation tools (Copilot, Cursor) increase developer productivity by 30-55%
2. Junior dev roles seeing highest disruption; senior/architect roles growing
3. New roles emerging: Prompt Engineer, AI Integration Specialist
...

## Sources
- [1] GitHub Copilot Impact Study 2024
- [2] Stack Overflow Developer Survey 2024
...
```

---

## 🛠️ Tech Stack

| Layer | Tech |
|-------|------|
| Agent Orchestration | **LangGraph 0.2** |
| LLM | **OpenAI GPT-4o** |
| Tools | **Tavily Search, Wikipedia** |
| Backend | **FastAPI** |
| Streaming | **Server-Sent Events (SSE)** |
| Persistence | **LangGraph SQLite Checkpointer** |
| Observability | **LangSmith** (optional) |

---

## 📚 Key Concepts Demonstrated

- **LangGraph StateGraph** — Building stateful multi-step agent workflows
- **Conditional Edges** — Dynamic routing based on agent output
- **Tool Calling** — Binding tools to LLM agents
- **Human-in-the-Loop** — `interrupt_before` for approval gates
- **Streaming** — Real-time output with `graph.stream()`
- **Checkpointing** — Fault-tolerant runs with persistence

---

## 🤝 Contributing

PRs welcome! Open an issue first for major changes.

---

## 📄 License

MIT
