import os
from dotenv import load_dotenv

def load_env():
    load_dotenv()
    return {
        "OPENAI_API_BASE": os.getenv("OPENAI_API_BASE", ""),
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY", ""),
        "OPENAI_CHAT_MODEL": os.getenv("OPENAI_CHAT_MODEL", "ai-chat"),
        "LOCAL_EMBED_MODEL": os.getenv("LOCAL_EMBED_MODEL", "BAAI/bge-m3"),
        "QDRANT_LOCAL_PATH": os.getenv("QDRANT_LOCAL_PATH", ".qdrant"),
        "QDRANT_COLLECTION": os.getenv("QDRANT_COLLECTION", "wixqa_kb"),
        "RAG_TOP_K": int(os.getenv("RAG_TOP_K", "8")),
    }

def require(v: str, name: str):
    if not v:
        raise RuntimeError(f"Missing required env var: {name}")
    return v
