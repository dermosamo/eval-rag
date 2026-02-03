from typing import List
from sentence_transformers import SentenceTransformer

_embedder = None

def get_embedder(model_name: str) -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(model_name)
    return _embedder

def embed_texts(model_name: str, texts: List[str]) -> List[List[float]]:
    emb = get_embedder(model_name)
    vecs = emb.encode(texts, normalize_embeddings=True)
    return [v.tolist() for v in vecs]