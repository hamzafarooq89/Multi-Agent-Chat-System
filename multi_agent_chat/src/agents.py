import time
from typing import Dict, Any, List
from .memory import MemoryLayer

MOCK_WEB = [
    {
        "title": "Neural Networks Overview",
        "content": "Main types include feedforward networks (MLP), convolutional neural networks (CNN), recurrent neural networks (RNN), transformers. Each serves different data modalities.",
        "source": "mock://encyclopedia/nn_overview"
    },
    {
        "title": "Transformer Architectures",
        "content": "Transformers rely on self-attention. Variants include Encoder-only (BERT), Decoder-only (GPT), and Encoder-Decoder (T5). Efficiency depends on attention complexity, sequence length, and hardware.",
        "source": "mock://papers/transformers_101"
    },
    {
        "title": "Optimization Techniques",
        "content": "Gradient Descent, SGD, Momentum, RMSProp, Adam, AdamW, Adagrad. Adam/AdamW often converge faster; SGD with momentum strong for large-scale vision tasks.",
        "source": "mock://blog/optimizers"
    },
    {
        "title": "Reinforcement Learning Papers 2024-2025",
        "content": "Recent RL focuses on sample efficiency, offline RL, model-based RL, safety constraints, and exploration strategies.",
        "source": "mock://papers/recent_rl"
    },
]

class ResearchAgent:
    def __init__(self, memory: MemoryLayer):
        self.memory = memory

    def handle(self, task_id: str, query: str) -> Dict[str, Any]:
        start = time.time()
        # Look in KB first
        kb_hits = self.memory.search_knowledge(query, top_k=3)
        results = []
        for h in kb_hits:
            results.append({
                "title": f"[KB] {h.get('topic', 'fact')}",
                "content": h["text"],
                "source": h["source"],
                "confidence": h["confidence"] * 0.95,
                "provenance": "knowledge_base",
                "similarity": h["similarity"],
            })
        # Mock web search next
        for doc in MOCK_WEB:
            if any(tok in doc["content"].lower() for tok in query.lower().split()):
                results.append({
                    "title": doc["title"],
                    "content": doc["content"],
                    "source": doc["source"],
                    "confidence": 0.7,
                    "provenance": "mock_web",
                    "similarity": 0.3
                })
        if not results:
            # fallback: return the most general doc
            results.append({
                "title": MOCK_WEB[0]["title"],
                "content": MOCK_WEB[0]["content"],
                "source": MOCK_WEB[0]["source"],
                "confidence": 0.5,
                "provenance": "mock_web_fallback",
                "similarity": 0.1
            })
        latency = time.time() - start
        self.memory.record_agent_state(task_id, "ResearchAgent", {
            "query": query,
            "num_results": len(results),
            "latency_s": latency,
        })
        return {"results": results, "confidence": min(0.9, 0.5 + 0.1 * len(results))}


class AnalysisAgent:
    def __init__(self, memory: MemoryLayer):
        self.memory = memory

    def handle(self, task_id: str, instruction: str, research_payload: Dict[str, Any]) -> Dict[str, Any]:
        start = time.time()
        summaries = []
        texts = [r["content"] for r in research_payload.get("results", [])]
        joined = " ".join(texts).lower()

        if "transformer" in joined or "transformers" in instruction.lower():
            analysis = (
                "Transformer efficiency hinges on attention complexity (quadratic in sequence length for vanilla attention), "
                "parallelism opportunities, and memory bandwidth. Encoder-only (BERT) excels at bidirectional understanding; "
                "decoder-only (GPT) is strong for generation; encoder-decoder (T5) suits seq2seq. "
                "Trade-offs: accuracy vs. compute/memory; long-context demands sparse/linear attention; "
                "hardware utilization (TPUs/GPUs) affects throughput/latency."
            )
            score = 0.8
        elif "reinforcement learning" in instruction.lower() or "rl" in instruction.lower():
            analysis = (
                "Common RL challenges: sample inefficiency, instability, reward design, safety constraints, and sim-to-real gaps. "
                "Recent methods emphasize offline RL, better exploration, and model-based planning to reduce samples."
            )
            score = 0.75
        elif "optimizer" in instruction.lower() or "optimization" in instruction.lower():
            analysis = (
                "Adam/AdamW typically converge faster and handle noisy gradients; SGD with momentum may yield better generalization "
                "in vision tasks; RMSProp useful for non-stationary objectives. Choice depends on dataset, architecture, and compute budget."
            )
            score = 0.7
        elif "neural network" in instruction.lower():
            analysis = (
                "Main NN families: Feedforward (MLP) for tabular/simple signals; CNNs for images/spatial data; RNNs for sequences; "
                "Transformers for long-range dependencies with attention. Selection is driven by data modality and context length."
            )
            score = 0.65
        else:
            analysis = "Based on retrieved info, approaches differ in speed, accuracy, and complexity; prefer methods aligned with data and constraints."
            score = 0.6

        result = {
            "analysis": analysis,
            "bullets": [
                "Speed vs. accuracy trade-offs",
                "Data modality alignment",
                "Compute/memory constraints",
                "Maturity and tooling ecosystem",
            ],
            "confidence": score
        }
        latency = time.time() - start
        self.memory.record_agent_state(task_id, "AnalysisAgent", {
            "instruction": instruction,
            "latency_s": latency,
            "score": score
        })
        return result


class MemoryAgent:
    def __init__(self, memory: MemoryLayer):
        self.memory = memory

    def store_finding(self, task_id: str, text: str, topic: str, source: str, agent: str, confidence: float) -> str:
        doc_id = self.memory.add_fact(text=text, topic=topic, source=source, agent=agent, confidence=confidence)
        self.memory.record_agent_state(task_id, "MemoryAgent", {
            "stored_doc_id": doc_id,
            "topic": topic,
            "confidence": confidence
        })
        return doc_id

    def retrieve(self, query: str, top_k: int = 5) -> List[dict]:
        return self.memory.search_knowledge(query, top_k=top_k)
