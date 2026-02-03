from typing import List
from openai import OpenAI
from sentence_transformers import SentenceTransformer

_embedder = None

def get_embedder(model_name: str):
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(model_name)
    return _embedder

def make_client(api_key: str, base_url: str):
    return OpenAI(api_key=api_key, base_url=base_url)

def embed_texts_local(model_name: str, texts: List[str]) -> List[List[float]]:
    emb = get_embedder(model_name)
    vecs = emb.encode(texts, normalize_embeddings=True)
    return [v.tolist() for v in vecs]

def chat_complete(client: OpenAI, model: str, prompt: str) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[{'role': 'user', 'content': prompt}],
        temperature=0,
    )
    return resp.choices[0].message.content
