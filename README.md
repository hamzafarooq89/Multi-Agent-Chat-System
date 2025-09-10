# Simple Multi-Agent Chat System

This project is a minimal multi-agent system prototype where a **Coordinator (Manager)** agent orchestrates three worker agents (**ResearchAgent, AnalysisAgent, MemoryAgent**) to collaboratively answer natural-language user questions.  

It demonstrates **role separation, inter-agent coordination, structured memory, and adaptive decision-making**.  

---


### Sequence Flow
1. **Coordinator** receives query → assigns `task_id`.
2. **Planner** decides complexity and agent sequence.
3. **ResearchAgent** retrieves from KnowledgeBase and mock sources.
4. **AnalysisAgent** performs reasoning and generates structured insights.
5. **Coordinator** synthesizes and produces final answer.
6. **MemoryAgent** stores result in KnowledgeBase with topic, provenance, and confidence.
7. Conversation + agent state are logged for future reuse and adaptive decisions.

---

## 🚀 How to Run Tests and the Service

### Prerequisites
- Python 3.9+
- No external dependencies (pure standard library).
- (Optional) Docker & Docker Compose for containerized runs.

### Run the interactive console
```bash
python -m src.main

User> What are the main types of neural networks?
---- TRACE ----
{...agent events...}
---- ANSWER ----
Question: What are the main types of neural networks?
 - Feedforward (MLP), CNNs, RNNs, Transformers
(confidence=0.68)
python tests/run_scenarios.py
docker compose build
docker compose run --rm multi-agent-chat






