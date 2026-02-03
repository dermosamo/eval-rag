import argparse
from .rag import QdrantRAG

def main():
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--k", type=int, default=None)
    args = p.parse_args()

    rag = QdrantRAG()
    out = rag.answer(args.question, k=args.k)

    print(out["answer"])
    print("\n---\nContexts:")
    for i, c in enumerate(out["contexts"], 1):
        print(f"\n[{i}] {c[:350]}")

if __name__ == "__main__":
    main()
