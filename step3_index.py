"""Step 3 — Indexing: chunks → embeddings → Chroma vector DB.
FAQ file එක වෙනස් කළොත් ආයෙ run කරන්න.

Run:  python step3_index.py
"""
from common import embed_passages, get_collection
from step1_chunk import chunk_faq

chunks = chunk_faq()
collection = get_collection()

collection.upsert(                      # upsert = තියෙනවා නම් update, නැත්නම් insert
    ids=[c["id"] for c in chunks],
    documents=[c["text"] for c in chunks],
    metadatas=[c["metadata"] for c in chunks],
    embeddings=embed_passages([c["text"] for c in chunks]),
)
print(f"Chunks {collection.count()}ක් vector DB එකේ තියෙනවා. (folder: chroma_db/)")
