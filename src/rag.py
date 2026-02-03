from typing import List, Dict, Any
from .utils import load_env, require
from .embeddings_local import embed_texts
from .llm_chat import make_client, chat_complete
from .qdrant_store import get_client, search

SYSTEM_PROMPT = """Tu es un assistant.
Réponds uniquement à partir du CONTEXTE fourni.
Si l'information n’est pas présente dans le contexte, réponds : Je ne sais pas.
"""

class QdrantRAG:
    def __init__(self):
        cfg = load_env()
        require(cfg["OPENAI_API_KEY"], "OPENAI_API_KEY")
        self.cfg = cfg
        self.oai = make_client(cfg["OPENAI_API_KEY"], cfg["OPENAI_API_BASE"])
        self.qdrant = get_client(cfg["QDRANT_LOCAL_PATH"])
        self.collection = cfg["QDRANT_COLLECTION"]

    def retrieve(self, question: str, k: int) -> List[str]:
        qvec = embed_texts(self.cfg["LOCAL_EMBED_MODEL"], [question])[0]
        hits = search(self.qdrant, self.collection, qvec, k=k)
        return [ (h.payload or {}).get("text","") for h in hits if (h.payload or {}).get("text","") ]

    def answer(self, question: str, k: int = None) -> Dict[str, Any]:
        k = k or self.cfg["RAG_TOP_K"]
        contexts = self.retrieve(question, k=k)
        context_block = "\n\n---\n\n".join([c[:3500] for c in contexts])
        prompt = f"""{SYSTEM_PROMPT}

CONTEXTE:
{context_block}

QUESTION:
{question}

RÉPONSE:"""
        ans = chat_complete(self.oai, self.cfg["OPENAI_CHAT_MODEL"], prompt)
        return {"answer": ans, "contexts": contexts}
