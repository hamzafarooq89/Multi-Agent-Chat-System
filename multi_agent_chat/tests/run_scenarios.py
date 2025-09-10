import os
from datetime import datetime
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.memory import MemoryLayer
from src.coordinator import Coordinator

OUTDIR = os.path.join(os.path.dirname(__file__), "..", "outputs")

SCENARIOS = [
    ("simple_query.txt", "What are the main types of neural networks?"),
    ("complex_query.txt", "Research transformer architectures, analyze their computational efficiency, and summarize key trade-offs."),
    ("memory_test.txt", "What did we discuss about neural networks earlier?"),
    ("multi_step.txt", "Find recent papers on reinforcement learning, analyze their methodologies, and identify common challenges."),
    ("collaborative.txt", "Compare two machine-learning approaches and recommend which is better for our use case."),
]

def run():
    mem = MemoryLayer()
    coord = Coordinator(mem)

    for fname, q in SCENARIOS:
        res = coord.handle(q)
        path = os.path.join(OUTDIR, fname)
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"Timestamp: {datetime.utcnow().isoformat()}Z\n")
            f.write(f"Task ID: {res['task_id']}\n")
            f.write("TRACE:\n")
            for ev in res["trace"]:
                f.write(str(ev) + "\n")
            f.write("\nFINAL:\n")
            f.write(res["final"]["answer"] + "\n")
            f.write(f"\nCONFIDENCE: {res['final']['confidence']:.2f}\n")

if __name__ == "__main__":
    run()
