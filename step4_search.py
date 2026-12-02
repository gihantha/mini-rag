"""Step 4 — Retrieval: ප්‍රශ්නයකට ළඟම chunks (top-k) හොයනවා. LLM තවම නෑ!

Run:  python step4_search.py "parcel එක return කරන්න පුළුවන්ද?"
"""
import sys
from common import embed_query, get_collection


def search(question, k=3):
    results = get_collection().query(query_embeddings=[embed_query(question)], n_results=k)
    hits = []
    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
        # Chroma දෙන්නේ distance එක (0 = සමානමයි). similarity = 1 - distance
        hits.append({"text": doc, "question": meta["question"], "score": round(1 - dist, 3)})
    return hits


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "parcel එක return කරන්න පුළුවන්ද?"
    print("ප්‍රශ්නය:", q, "\n")
    for h in search(q):
        print(f"[{h['score']}] {h['question']}")
