from typing import List, Dict, Any
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm


def get_client(local_path: str) -> QdrantClient:
    # Qdrant local mode (no Docker)
    return QdrantClient(path=local_path)


def ensure_collection(client: QdrantClient, collection: str, vector_size: int) -> None:
    existing = [c.name for c in client.get_collections().collections]
    if collection in existing:
        return

    client.create_collection(
        collection_name=collection,
        vectors_config=qm.VectorParams(size=vector_size, distance=qm.Distance.COSINE),
    )


def upsert_points(client: QdrantClient, collection: str, points: List[Dict[str, Any]]) -> None:
    client.upsert(
        collection_name=collection,
        points=[
            qm.PointStruct(id=p["id"], vector=p["vector"], payload=p["payload"])
            for p in points
        ],
    )


def search(client: QdrantClient, collection: str, query_vector: List[float], k: int):
    """
    qdrant-client 1.16+ local mode uses query_points().
    Keep name `search()` so rag.py doesn't need changes.
    """
    res = client.query_points(
        collection_name=collection,
        query=query_vector,
        limit=k,
        with_payload=True,
    )
    return res.points