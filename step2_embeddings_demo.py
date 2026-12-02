"""Step 2 — Embeddings ඇස් දෙකෙන්ම දකිමු.

Run:  python step2_embeddings_demo.py
"""
import numpy as np
from common import embed_query, embed_passages

sentences = [
    "මගේ parcel එක කොහෙද?",
    "Where is my order?",
    "COD charges කීයද?",
    "අද කාලගුණය කොහොමද?",
    "parcel eka koheda",          # Singlish
"මම බත් කෑවා",                # කිසිම සම්බන්ධයක් නැති එකක්

]

vectors = [np.array(embed_passages([s])[0]) for s in sentences]
print("එක vector එකක දිග (dimensions):", len(vectors[0]))
print("පළමු ඉලක්කම් 5:", np.round(vectors[0][:5], 3), "\n")


def cosine(a, b):
    # normalize කරලා තියෙන නිසා dot product එක = cosine similarity
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


base = vectors[0]
print(f"'{sentences[0]}' එක්ක සමානකම:")
for s, v in zip(sentences[1:], vectors[1:]):
    print(f"  {cosine(base, v):.3f}  ←  {s}")
print("\nඉහළ අගය = තේරුම ළඟයි. භාෂාව වෙනස් වුණත් 'Where is my order?' ඉහළින් එන්න ඕනි.")
