import argparse, json
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit_kb", type=int, default=2000)
    p.add_argument("--limit_qa", type=int, default=200)
    p.add_argument("--split", type=str, default="train")
    args = p.parse_args()

    kb = load_dataset("Wix/WixQA", "wix_kb_corpus", split="train")
    kb_out = DATA_DIR / "wixqa_kb.jsonl"
    with kb_out.open("w", encoding="utf-8") as f:
        for i, row in enumerate(tqdm(kb, desc="Saving KB")):
            if i >= args.limit_kb:
                break
            f.write(json.dumps({"id": row.get("id"), "contents": row.get("contents",""), "url": row.get("url","")}, ensure_ascii=False) + "\n")

    qa = load_dataset("Wix/WixQA", "wixqa_expertwritten", split=args.split)
    qa_out = DATA_DIR / "wixqa_expertwritten.jsonl"
    with qa_out.open("w", encoding="utf-8") as f:
        for i, row in enumerate(tqdm(qa, desc="Saving QA")):
            if i >= args.limit_qa:
                break
            f.write(json.dumps({"question": row.get("question"), "answer": row.get("answer"), "article_ids": row.get("article_ids", [])}, ensure_ascii=False) + "\n")

    print(f"Saved: {kb_out} and {qa_out}")

if __name__ == "__main__":
    main()
