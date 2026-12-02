"""Step 7 — Tool calling: RAG (FAQ වලට) + tools (live data වලට) එකට.

LLM එකට tools දෙකක් දෙනවා:
  - search_faq      → අපේ vector DB එකෙන් policy/FAQ හොයනවා (RAG එක tool එකක් විදිහට!)
  - track_parcel    → tracking number එකකින් parcel තත්ත්වය (දැනට fake data, පස්සේ ඔයාගේ API එක)
LLM එක තීරණය කරනවා කවදා මොන tool එක call කරන්නද කියලා.

Run:  python step7_tools_chat.py
"""
import json
from common import get_llm, LLM_MODEL
from step4_search import search

# ---- 1. ඇත්ත functions (Python) ----
FAKE_PARCELS = {  # පස්සේ මේක ඔයාගේ Koombiyo API call එකකින් replace කරන්න
    "KD12345": {"status": "out for delivery", "city": "Kandy", "eta": "today"},
    "KD67890": {"status": "delivered", "city": "Colombo 05", "delivered_at": "2026-11-28 14:20"},
}


def track_parcel(tracking_number):
    data = FAKE_PARCELS.get(tracking_number.strip().upper())
    return data or {"error": "Tracking number not found"}


def search_faq(query):
    return [{"text": h["text"], "score": h["score"]} for h in search(query, k=3)]


TOOL_FUNCTIONS = {"track_parcel": track_parcel, "search_faq": search_faq}

# ---- 2. LLM එකට tools විස්තර කරන "menu" එක (JSON schema) ----
TOOLS = [
    {
        "name": "track_parcel",
        "description": "Get the live status of a parcel by its tracking number (e.g. KD12345).",
        "input_schema": {"type": "object",
                         "properties": {"tracking_number": {"type": "string"}},
                         "required": ["tracking_number"]},
    },
    {
        "name": "search_faq",
        "description": "Search Koombiyo's FAQ and policies: rates, COD, returns, damages, pickups, hours.",
        "input_schema": {"type": "object",
                         "properties": {"query": {"type": "string"}},
                         "required": ["query"]},
    },
]

SYSTEM = """You are Koombiyo Delivery's support assistant.
- For policy, price or how-to questions, call search_faq and answer only from its results.
- For a specific parcel's status, call track_parcel. If no tracking number is given, ask for it.
- If the tools don't have the answer, say so and offer a human agent.
- Reply in the customer's language. Keep it short."""

messages = []


def run_turn(user_text):
    messages.append({"role": "user", "content": user_text})
    while True:  # ---- 3. Agent loop: LLM → tool → LLM → ... → අවසාන උත්තරේ ----
        resp = get_llm().messages.create(model=LLM_MODEL, max_tokens=800,
                                         system=SYSTEM, tools=TOOLS, messages=messages)
        messages.append({"role": "assistant", "content": resp.content})

        if resp.stop_reason != "tool_use":          # tool එකක් ඕනි නෑ → උත්තරේ ලැස්තියි
            return "".join(b.text for b in resp.content if b.type == "text")

        results = []
        for block in resp.content:
            if block.type == "tool_use":
                print(f"   [tool] {block.name}({block.input})")
                output = TOOL_FUNCTIONS[block.name](**block.input)
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": json.dumps(output, ensure_ascii=False)})
        messages.append({"role": "user", "content": results})  # tool ප්‍රතිඵල ආපහු LLM එකට


if __name__ == "__main__":
    print("Koombiyo support bot + tools (exit ලියලා නවත්වන්න)")
    print("උදා: 'KD12345 කොහෙද?'  හෝ  'return charge එක කීයද?'\n")
    while (q := input("ඔයා: ").strip()) and q.lower() != "exit":
        print("Bot:", run_turn(q), "\n")
