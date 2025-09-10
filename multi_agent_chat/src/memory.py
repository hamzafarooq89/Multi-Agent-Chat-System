import math
import time
from collections import defaultdict
from typing import List, Dict, Any, Tuple

def _tokenize(text: str) -> List[str]:
    text = text.lower()
    # very simple tokenization
    toks = []
    cur = []
    for ch in text:
        if ch.isalnum() or ch in ["#", "+"]:
            cur.append(ch)
        else:
            if cur:
                toks.append("".join(cur))
                cur = []
    if cur:
        toks.append("".join(cur))
    return toks

class InMemoryVectorStore:
    """
    Ultra-light TF-IDF vector store with cosine similarity.
    No external deps.
    """
    def __init__(self):
        self.docs: Dict[str, Dict[str, Any]] = {}          # id -> {"text": str, "meta": dict}
        self.df: defaultdict = defaultdict(int)            # term -> doc freq
        self.tfidf_cache: Dict[str, Dict[str, float]] = {} # id -> {term: tfidf}
        self.N = 0

    def add_document(self, doc_id: str, text: str, metadata: Dict[str, Any]) -> None:
        if doc_id in self.docs:
            # update doc
            self.remove_document(doc_id)
        self.docs[doc_id] = {"text": text, "meta": metadata}
        self.N += 1
        # update DF
        seen = set(_tokenize(text))
        for term in seen:
            self.df[term] += 1
        # compute cached tfidf for this doc
        self.tfidf_cache[doc_id] = self._tfidf_vector(text)

    def remove_document(self, doc_id: str) -> None:
        if doc_id not in self.docs:
            return
        # decrement df counts
        seen = set(_tokenize(self.docs[doc_id]["text"]))
        for term in seen:
            self.df[term] = max(0, self.df[term] - 1)
            if self.df[term] == 0:
                del self.df[term]
        del self.docs[doc_id]
        self.N = max(0, self.N - 1)
        self.tfidf_cache.pop(doc_id, None)

    def _tfidf_vector(self, text: str) -> Dict[str, float]:
        tokens = _tokenize(text)
        tf: defaultdict = defaultdict(int)
        for t in tokens:
            tf[t] += 1
        vec = {}
        for t, c in tf.items():
            idf = math.log((1 + self.N) / (1 + self.df.get(t, 0))) + 1.0
            vec[t] = (c / max(1, len(tokens))) * idf
        return vec

    @staticmethod
    def _cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        dot = 0.0
        for k, v in a.items():
            dot += v * b.get(k, 0.0)
        na = math.sqrt(sum(v*v for v in a.values()))
        nb = math.sqrt(sum(v*v for v in b.values()))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float, Dict[str, Any]]]:
        qvec = self._tfidf_vector(query)
        scored = []
        for doc_id, vec in self.tfidf_cache.items():
            score = self._cosine(qvec, vec)
            scored.append((doc_id, score, self.docs[doc_id]["meta"]))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


class ConversationMemory:
    def __init__(self):
        self.history: List[Dict[str, Any]] = []

    def add(self, role: str, content: str, meta: Dict[str, Any] = None) -> None:
        self.history.append({
            "ts": time.time(),
            "role": role,
            "content": content,
            "meta": meta or {}
        })

    def get(self) -> List[Dict[str, Any]]:
        return list(self.history)


class KnowledgeBase:
    def __init__(self):
        self.vs = InMemoryVectorStore()
        self.counter = 0

    def add_fact(self, text: str, topic: str, source: str, agent: str, confidence: float) -> str:
        self.counter += 1
        doc_id = f"kb_{self.counter}"
        meta = {
            "topic": topic,
            "source": source,
            "agent": agent,
            "confidence": confidence,
            "timestamp": time.time(),
            "text": text,
        }
        self.vs.add_document(doc_id, text + " " + topic, meta)
        return doc_id

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        hits = self.vs.search(query, top_k=top_k)
        results = []
        for doc_id, score, meta in hits:
            r = dict(meta)
            r["doc_id"] = doc_id
            r["similarity"] = score
            results.append(r)
        return results


class AgentStateMemory:
    def __init__(self):
        # task_id -> list of entries
        self.state: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    def record(self, task_id: str, agent: str, info: Dict[str, Any]) -> None:
        info = dict(info)
        info["timestamp"] = time.time()
        info["agent"] = agent
        self.state[task_id].append(info)

    def get(self, task_id: str) -> List[Dict[str, Any]]:
        return self.state.get(task_id, [])


class MemoryLayer:
    def __init__(self):
        self.conversation = ConversationMemory()
        self.knowledge = KnowledgeBase()
        self.agent_state = AgentStateMemory()

    def add_conversation(self, role: str, content: str, meta: Dict[str, Any] = None) -> None:
        self.conversation.add(role, content, meta)

    def add_fact(self, text: str, topic: str, source: str, agent: str, confidence: float) -> str:
        return self.knowledge.add_fact(text, topic, source, agent, confidence)

    def search_knowledge(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        return self.knowledge.search(query, top_k=top_k)

    def record_agent_state(self, task_id: str, agent: str, info: Dict[str, Any]) -> None:
        self.agent_state.record(task_id, agent, info)

    def prior_context_hint(self, query: str) -> str:
        """
        A tiny heuristic: if similar facts are found, return a hint to the coordinator.
        """
        hits = self.search_knowledge(query, top_k=1)
        if hits and hits[0]["similarity"] > 0.2:
            return "related_knowledge_present"
        return "no_similar_knowledge"
