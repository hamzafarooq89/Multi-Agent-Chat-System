import sys
from .memory import MemoryLayer
from .coordinator import Coordinator

def main():
    mem = MemoryLayer()
    coord = Coordinator(mem)
    print("Simple Multi-Agent Chat System (type 'exit' to quit)")
    while True:
        try:
            q = input("User> ").strip()
        except EOFError:
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit"):
            break
        result = coord.handle(q)
        print("---- TRACE ----")
        for ev in result["trace"]:
            print(ev)
        print("---- ANSWER ----")
        print(result["final"]["answer"])
        print(f"(confidence={result['final']['confidence']:.2f})")
        print()
    print("Bye.")

if __name__ == "__main__":
    main()
