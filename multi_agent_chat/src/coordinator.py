import time
import uuid
from typing import Dict, Any, List
from .memory import MemoryLayer
from .agents import ResearchAgent, AnalysisAgent, MemoryAgent

class Coordinator:
    def __init__(self, memory: MemoryLayer):
        self.memory = memory
        self.research = ResearchAgent(memory)
        self.analysis = AnalysisAgent(memory)
        self.memagent = MemoryAgent(memory)

    def _complexity(self, query: str) -> str:
        q = query.lower()
        score = 0
        for kw in ["analyze", "compare", "trade-off", "tradeoffs", "efficiency", "summarize", "research"]:
            if kw in q:
                score += 1
        return "complex" if score >= 1 else "simple"

    def _plan(self, query: str) -> List[str]:
        q = query.lower()
        if "what did we learn" in q or "earlier" in q or "retrieve" in q:
            return ["memory_only"]
        plan = []
        if "research" in q or "find" in q or "recent" in q:
            plan.append("research")
        if "analyze" in q or "compare" in q or "trade-off" in q or "tradeoffs" in q or "summarize" in q:
            plan.append("analysis")
        if not plan:
            # default simple plan: research -> analysis (lightweight)
            plan = ["research", "analysis"]
        return plan

    def handle(self, user_query: str) -> Dict[str, Any]:
        self.memory.add_conversation("user", user_query)
        task_id = str(uuid.uuid4())[:8]
        trace = []
        plan = self._plan(user_query)
        complexity = self._complexity(user_query)
        hint = self.memory.prior_context_hint(user_query)
        trace.append({"event": "plan", "plan": plan, "complexity": complexity, "prior_context": hint})

        final = {}
        try:
            if plan == ["memory_only"]:
                hits = self.memagent.retrieve(user_query, top_k=5)
                conf = hits[0]["confidence"] if hits else 0.5
                final = {"answer": "Here's what we learned earlier:", "memory_hits": hits, "confidence": min(0.9, 0.5 + 0.5*conf)}
                trace.append({"event": "memory.retrieve", "hits": len(hits)})
            else:
                research_payload = None
                if "research" in plan:
                    research_payload = self.research.handle(task_id, user_query)
                    trace.append({"event": "research.done", "num_results": len(research_payload["results"])})
                if "analysis" in plan:
                    analysis_input = "Perform analysis"
                    if "transformer" in user_query.lower():
                        analysis_input = "Analyze transformer architectures: efficiency and trade-offs"
                    elif "reinforcement learning" in user_query.lower() or "rl" in user_query.lower():
                        analysis_input = "Analyze reinforcement learning methodologies and challenges"
                    elif "optimizer" in user_query.lower() or "optimization" in user_query.lower():
                        analysis_input = "Analyze optimizers' effectiveness"
                    elif "neural network" in user_query.lower():
                        analysis_input = "Summarize types of neural networks"
                    analysis_payload = self.analysis.handle(task_id, analysis_input, research_payload or {"results": []})
                    trace.append({"event": "analysis.done", "summary": analysis_payload["analysis"][:120] + "..."})
                else:
                    analysis_payload = {"analysis": "", "bullets": [], "confidence": 0.0}

                # Synthesis
                answer = self._synthesize(user_query, research_payload, analysis_payload)
                final = {
                    "answer": answer,
                    "confidence": min(0.95, (research_payload or {"confidence":0.5})["confidence"] * 0.5 + analysis_payload["confidence"] * 0.5)
                }
                # Store learning
                self.memagent.store_finding(
                    task_id=task_id,
                    text=answer,
                    topic=self._topic_from_query(user_query),
                    source="synthesis",
                    agent="Coordinator",
                    confidence=final["confidence"]
                )
        except Exception as e:
            trace.append({"event": "error", "error": str(e)})
            final = {"answer": "I encountered an error but recovered. Here's a conservative response based on prior knowledge.", "confidence": 0.4}
        self.memory.add_conversation("assistant", final["answer"], {"task_id": task_id, "plan": plan})
        return {"task_id": task_id, "trace": trace, "final": final}

    def _topic_from_query(self, q: str) -> str:
        if "neural" in q.lower():
            return "neural_networks"
        if "transformer" in q.lower():
            return "transformers"
        if "reinforcement learning" in q.lower() or "rl" in q.lower():
            return "reinforcement_learning"
        if "optimiz" in q.lower():
            return "optimizers"
        return "general_ml"

    def _synthesize(self, query: str, research: Dict[str, Any], analysis: Dict[str, Any]) -> str:
        lines = []
        lines.append(f"Question: {query}")
        if research:
            lines.append("Key findings:")
            for r in research["results"][:3]:
                lines.append(f" - {r['title']}: {r['content']} (src={r['source']})")
        if analysis and analysis.get("analysis"):
            lines.append("Analysis:")
            lines.append(analysis["analysis"])
            if analysis.get("bullets"):
                lines.append("Considerations: " + "; ".join(analysis["bullets"]))
        return "\n".join(lines)
