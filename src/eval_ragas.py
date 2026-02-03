import json
import argparse
from pathlib import Path
from tqdm import tqdm

from datasets import Dataset

from ragas import evaluate
from ragas.metrics import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    AnswerCorrectness,
)

from langchain_huggingface import HuggingFaceEmbeddings
from ragas.llms import LangchainLLMWrapper
from langchain_openai import ChatOpenAI

from .rag import QdrantRAG
from .utils import load_env


DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--k", type=int, default=8)
    args = parser.parse_args()

    cfg = load_env()

    qa_path = DATA_DIR / "wixqa_expertwritten.jsonl"
    if not qa_path.exists():
        raise RuntimeError("Missing data/wixqa_expertwritten.jsonl. Run: python -m src.load_wixqa")

    qa_data = list(load_jsonl(qa_path))[: args.limit]

    # RAG
    rag = QdrantRAG()

    rows = []
    print("Running RAG on QA:")
    for qa in tqdm(qa_data):
        question = qa["question"]
        ground_truth = qa.get("answer", "")

        out = rag.answer(question, k=args.k)
        answer = out["answer"]
        contexts = out["contexts"]

        # IMPORTANT: RAGAS schema uses retrieved_contexts
        rows.append(
            {
                "user_input": question,
                "response": answer,
                "retrieved_contexts": contexts,  # must be List[str]
                "reference": ground_truth,
            }
        )

    dataset = Dataset.from_list(rows)

    # Embeddings (local)
    hf_embeddings = HuggingFaceEmbeddings(model_name=cfg["LOCAL_EMBED_MODEL"])

    # Judge LLM (OpenAI-compatible endpoint)
    judge_llm = ChatOpenAI(
        model=cfg["OPENAI_CHAT_MODEL"],
        temperature=0,
        api_key=cfg["OPENAI_API_KEY"],
        base_url=cfg["OPENAI_API_BASE"],
    )
    llm_wrapper = LangchainLLMWrapper(judge_llm)

    print("\nRunning RAGAS evaluation...\n")

    scores = evaluate(
        dataset,
        metrics=[
            Faithfulness(),
            AnswerRelevancy(),
            ContextPrecision(),
            ContextRecall(),
            AnswerCorrectness(),
        ],
        llm=llm_wrapper,
        embeddings=hf_embeddings,
    )
    print(scores)

    out_path = RESULTS_DIR / "ragas_results.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n✅ Results saved to {out_path}")


if __name__ == "__main__":
    main()
