import json
import uuid
from pathlib import Path
from tqdm import tqdm

from .utils import load_env, require
from .embeddings_local import embed_texts
from .qdrant_store import get_client, ensure_collection, upsert_points

DATA_DIR = Path("data")


def stream_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main():
    cfg = load_env()
    require(cfg["LOCAL_EMBED_MODEL"], "LOCAL_EMBED_MODEL")

    kb_path = DATA_DIR / "wixqa_kb.jsonl"
    if not kb_path.exists():
        raise RuntimeError("Missing data/wixqa_kb.jsonl. Run: python -m src.load_wixqa")

    docs = list(stream_jsonl(kb_path))
    if not docs:
        raise RuntimeError("KB is empty")

    qdrant = get_client(cfg["QDRANT_LOCAL_PATH"])
    collection = cfg["QDRANT_COLLECTION"]

    # Determine vector size once
    first_vec = embed_texts(cfg["LOCAL_EMBED_MODEL"], [docs[0]["contents"][:1000]])[0]
    ensure_collection(qdrant, collection, vector_size=len(first_vec))

    batch_size = 128
    points = []

    for i in tqdm(range(0, len(docs), batch_size), desc="Indexing KB"):
        batch = docs[i : i + batch_size]
        texts = [d.get("contents", "")[:8000] for d in batch]
        vecs = embed_texts(cfg["LOCAL_EMBED_MODEL"], texts)

        for d, v in zip(batch, vecs):
            raw_id = str(d.get("id"))
            # Qdrant local requires UUID or int -> use stable UUID derived from raw id
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, raw_id))

            points.append(
                {
                    "id": point_id,
                    "vector": v,
                    "payload": {
                        "text": d.get("contents", ""),
                        "url": d.get("url", ""),
                        "source_id": raw_id,
                    },
                }
            )

        if len(points) >= 1000:
            upsert_points(qdrant, collection, points)
            points = []

    if points:
        upsert_points(qdrant, collection, points)

    print(f"✅ Indexed {len(docs)} docs into local Qdrant collection '{collection}' at {cfg['QDRANT_LOCAL_PATH']}")


if __name__ == "__main__":
    main()