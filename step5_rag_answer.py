"""Step 5 — සම්පූර්ණ RAG: Retrieve → Augment (prompt) → Generate.

Run:  python step5_rag_answer.py "COD සල්ලි මට ලැබෙන්නේ කවද්ද?"
"""
import sys
from common import get_llm, LLM_MODEL
from step4_search import search
from common import get_llm, get_text, LLM_MODEL


SYSTEM_PROMPT = """You are the customer support assistant for Koombiyo Delivery, a Sri Lankan courier.
Rules:
- Answer ONLY using the information inside <context>. Do not use outside knowledge.
- If the answer is not in the context, say you don't know and offer to connect the customer to a human agent.
- Reply in the language and script of the customer's LATEST message:
  Sinhala script → Sinhala script, English → English, Singlish (Sinhala in English letters) → Singlish.
- Keep answers short and friendly.
- You cannot transfer to an agent. If a human is needed, tell the customer to call the Koombiyo hotline.
- If the customer asks about "my parcel" without a number, confirm which tracking number they mean before calling track_parcel.
"""


def build_context(hits):
    """Augment: හොයාගත්ත chunks ටික prompt එකට දාන්න පුළුවන් text එකක් කරනවා."""
    return "\n\n".join(f"[source {i + 1}] {h['text']}" for i, h in enumerate(hits))


def answer(question, k=3, verbose=True):
    hits = search(question, k=k)                                   # 1. Retrieve
    user_msg = f"<context>\n{build_context(hits)}\n</context>\n\nQuestion: {question}"  # 2. Augment
    if verbose:
        print("---- LLM එකට යන prompt එක ----\n" + user_msg + "\n------------------------------\n")
    resp = get_llm().messages.create(                              # 3. Generate
        model=LLM_MODEL, max_tokens=1500, system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    )
    return get_text(resp), hits


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "රටට parcel යවන්න පුළුවන්ද?"
    text, _ = answer(q)
    print("Bot:", text)

