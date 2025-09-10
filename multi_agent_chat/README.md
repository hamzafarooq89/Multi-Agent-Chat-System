# Simple Multi‑Agent Chat System

A minimal Python prototype demonstrating a **Manager/Coordinator** agent orchestrating three worker agents (Research, Analysis, Memory) with a structured **memory layer** and a lightweight **vector search** (TF‑IDF + cosine, no external deps).

## Features

- **Coordinator** plan/route/merge + basic complexity analysis, retries & confidence scoring.
- **ResearchAgent**: mock web retrieval + re-use of prior KnowledgeBase facts.
- **AnalysisAgent**: simple domain reasoning (transformers, RL, optimizers, NNs).
- **MemoryAgent**: persists synthesized findings with topic, provenance, confidence.
- **Memory Layer**: conversation history, knowledge base with vector search, agent state memory.
- **Traceable outputs**: printed JSON-like event trace per request.
- **Outputs folder**: sample runs for 5 scenarios are written to `outputs/` via the test runner.

## Architecture Overview

```
User
  ↓
Coordinator (Planner/Orchestrator)
  ├─ ResearchAgent  (KB lookup + mock web search)
  ├─ AnalysisAgent  (reason/compare/summarize)
  └─ MemoryAgent    (store/retrieve facts/findings)
  
MemoryLayer
  ├─ ConversationMemory  (history + timestamps)
  ├─ KnowledgeBase       (vector store over facts with metadata/provenance)
  └─ AgentStateMemory    (per-task agent traces and outcomes)
```

### Sequence Flow (typical complex query)

1. Coordinator receives query → assigns `task_id`, logs conversation.
2. Plans sequence (`research → analysis`) using keywords + complexity heuristic.
3. ResearchAgent searches KB then mock web; returns results + confidence.
4. AnalysisAgent consumes research results, returns structured analysis + confidence.
5. Coordinator synthesizes final answer, computes overall confidence, stores a fact via MemoryAgent (topic, provenance, score).
6. Conversation and agent state are recorded for future adaptation.
7. Trace of agent calls is printed and persisted (in tests).

## Memory Design

- **KnowledgeBase** uses an in-memory TF‑IDF vectorizer with cosine similarity.
  - Store item fields: `text`, `topic`, `source`, `agent`, `confidence`, `timestamp`.
- **ConversationMemory** stores role, content, timestamps, and optional metadata.
- **AgentStateMemory** records per-task agent metrics (latency, counts, etc.).
- **Prior-context hinting**: Coordinator asks memory for a quick similarity check to avoid redundant work.

## Requirements

- Python 3.9+
- No external libraries required.

## Running (Console)

```bash
python -m src.main
```

Example:
```
User> What are the main types of neural networks?
```

## Running Tests & Generating Outputs

```bash
python tests/run_scenarios.py
```

This writes five sample outputs into `outputs/`:
- `simple_query.txt`
- `complex_query.txt`
- `memory_test.txt`
- `multi_step.txt`
- `collaborative.txt`

## Containerization

### Dockerfile

```
# syntax=docker/dockerfile:1
FROM python:3.11-slim
WORKDIR /app
COPY . /app
CMD ["python", "-m", "src.main"]
```

### docker-compose.yaml

```
version: "3.8"
services:
  multi-agent-chat:
    build: .
    image: multi-agent-chat:latest
    container_name: multi-agent-chat
    tty: true
```

Build & run:

```bash
docker compose build
docker compose run --rm multi-agent-chat
```

## Design Notes

- The vector search is intentionally minimal to keep the prototype self-contained; it can be swapped for FAISS/Chroma via an adapter without changing agent interfaces.
- Confidence scoring is heuristic; Coordinator combines research and analysis confidences.
- Error handling: the Coordinator wraps the whole plan and degrades gracefully with a conservative message on exception.
- Extensibility: add more worker agents (e.g., ToolUse, Math), richer planners, and real web/LLM backends behind the same interfaces.
