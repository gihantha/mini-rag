"""Step 6 — Chat loop: conversation history එක්ක කතා කරන bot එකක්.

Run:  python step6_chat.py      (නවත්වන්න: exit)
"""
from common import get_llm, get_text, LLM_MODEL
from step4_search import search
from step5_rag_answer import SYSTEM_PROMPT, build_context

history = []  # [{"role": "user"/"assistant", "content": "..."}]  — LLM එකට "මතකයක්" නෑ, අපි හැම පාරම යවනවා


def chat(question):
    # Follow-up ප්‍රශ්න ("ඒකට කීයද?") හරියට search වෙන්න කලින් ප්‍රශ්නයත් එකතු කරනවා
    last_user = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
    search_text = (last_user.split("Question:")[-1].strip() + " " + question).strip()
    hits = search(search_text, k=3)

        # DEBUG: search එකට ගියේ මොකක්ද, ආවේ මොනවද (Step 7 test එකෙන් පස්සේ අයින් කරන්න)
    print(f"[search] {search_text}")
    for h in hits:
        print(f"   [{h['score']:.2f}] {h['text'].splitlines()[0]}")
        
    history.append({"role": "user",
                    "content": f"<context>\n{build_context(hits)}\n</context>\n\nQuestion: {question}"})
    resp = get_llm().messages.create(model=LLM_MODEL, max_tokens=1500,
                                     system=SYSTEM_PROMPT, messages=history[-10:])  # අන්තිම messages 10 විතරයි
    reply = get_text(resp)
    history.append({"role": "assistant", "content": reply})
    return reply


if __name__ == "__main__":
    print("Koombiyo support bot (exit ලියලා නවත්වන්න)\n")
    while (q := input("ඔයා: ").strip()) and q.lower() != "exit":
        print("Bot:", chat(q), "\n")