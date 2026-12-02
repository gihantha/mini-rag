"""Step 1 — Chunking: FAQ file එක කැබලිවලට කඩනවා.

Run:  python step1_chunk.py
"""
import os
import re

FAQ_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "faq.md")


def chunk_faq(path=FAQ_PATH):
    """FAQ එකක් නිසා, '## ' heading එකකින් පටන් ගන්න හැම ප්‍රශ්නයක්ම + උත්තරේ එක chunk එකක්.
    මේකට 'structure-based chunking' කියනවා — තේරුම කැඩෙන්නේ නෑ."""
    text = open(path, encoding="utf-8").read()
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)  # comments අයින් කරනවා
    parts = text.split("\n## ")[1:]                       # පළමු කොටස (title) අතහරිනවා
    chunks = []
    for i, part in enumerate(parts):
        question, _, answer = part.partition("\n")
        chunks.append({
            "id": f"faq-{i}",
            "text": f"{question.strip()}\n{answer.strip()}",
            "metadata": {"source": "faq.md", "question": question.strip()},
        })
    return chunks


def chunk_by_size(text, size=500, overlap=100):
    """දිග documents (PDF, policy) වලට: අකුරු `size` ගානේ කඩනවා, `overlap` ප්‍රමාණයක් පොදුවේ තියාගෙන.
    (මේ project එකේ පාවිච්චි කරන්නේ නෑ — තේරුම් ගන්න විතරයි.)"""
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


if __name__ == "__main__":
    chunks = chunk_faq()
    print(f"Chunks {len(chunks)}ක් හැදුණා.\n")
    for c in chunks[:3]:
        print(c["id"], "→", c["text"][:80].replace("\n", " | "), "...")
    print("\nSize-based උදාහරණය:", [len(c) for c in chunk_by_size("x" * 1200)])
