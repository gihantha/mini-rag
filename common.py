"""common.py — හැම step එකකම පාවිච්චි කරන shared කොටස්.

- Embedding model එක load කරන එක
- Chroma vector DB එකට connect වෙන එක
- LLM client එක
"""
import os
from dotenv import load_dotenv

load_dotenv()  # .env file එකේ තියෙන ANTHROPIC_API_KEY load කරනවා

# සිංහල + English දෙකම තේරෙන (multilingual) embedding model එකක්.
# පළමු පාරට ~470MB download වෙනවා, ඊට පස්සේ cache එකෙන්.
EMBED_MODEL_NAME = "intfloat/multilingual-e5-small"
LLM_MODEL = "claude-haiku-5-5"   # ලාභ, වේගවත් model එකක්. ඕනි නම් වෙනස් කරන්න.
HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "chroma_db")   # vector DB එක save වෙන folder එක
COLLECTION = "koombiyo_faq"

_model = None


def get_embedder():
    """Embedding model එක එක පාරක් විතරක් load කරනවා (load වෙන්න තත්පර කිහිපයක් යනවා)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBED_MODEL_NAME)
    return _model


def embed_passages(texts):
    """Documents / chunks embed කරන්න. e5 model එකට 'passage: ' prefix එක ඕනි."""
    model = get_embedder()
    return model.encode(["passage: " + t for t in texts], normalize_embeddings=True).tolist()


def embed_query(text):
    """User ප්‍රශ්නය embed කරන්න. e5 model එකට 'query: ' prefix එක ඕනි."""
    model = get_embedder()
    return model.encode(["query: " + text], normalize_embeddings=True)[0].tolist()


def get_collection():
    """Chroma DB එකේ collection එක (SQL එකේ table එකක් වගේ) ගන්නවා."""
    import chromadb
    client = chromadb.PersistentClient(path=DB_PATH)
    # cosine = vectors අතර කෝණය අනුව "ළඟද" කියලා මනිනවා
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def get_llm():
    from anthropic import Anthropic
    return Anthropic()  # ANTHROPIC_API_KEY env variable එකෙන් key එක ගන්නවා

def get_text(resp):
    """LLM response එකෙන් text කොටස විතරක් ගන්නවා (thinking blocks අතහරිනවා)."""
    return "".join(b.text for b in resp.content if b.type == "text")
