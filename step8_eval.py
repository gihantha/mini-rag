"""Step 8 — Evaluation: retrieval එක හරි chunk එක හොයනවද කියලා මනිනවා.

හැම ප්‍රශ්නයකටම "හරි උත්තරේ තියෙන්න ඕනි FAQ එකේ" id එක ලියනවා.
Top-3 ඇතුළේ ඒක ආවොත් = hit.  Hit rate = hits / මුළු ප්‍රශ්න.

Run:  python step8_eval.py
"""
from common import embed_query, get_collection

TEST_SET = [  # (ප්‍රශ්නය, බලාපොරොත්තු වන chunk id) — ඇත්ත customer ප්‍රශ්න වලින් 30-50ක් හදන්න
    ("Colombo ට parcel එකක් යවන්න කීයක් යනවද?", "faq-0"),
    ("how many days for delivery to Jaffna", "faq-1"),
    ("cash on delivery salli kawadda labenne", "faq-2"),   # Singlish!
    ("customer parcel eka ganne nathnam mokada wenne", "faq-3"),
    ("Where is my parcel KD12345", "faq-4"),
    ("can I send a gas cylinder", "faq-5"),
    ("බඩුව කැඩිලා ආවා", "faq-6"),
    ("seller account එකක් හදන්නේ කොහොමද", "faq-7"),
    ("rider ව එවන්න ඕනි බඩු ගන්න", "faq-8"),
    ("ඉරිදා call කරන්න පුළුවන්ද", "faq-9"),
    ("parcel eka kadila awoth mokada karanne", "faq-6"),   # damage
    ("badu eka awe na thama", "faq-1"),                     # delivery time                                
]


def evaluate(k=3):
    col, hits = get_collection(), 0
    for q, expected in TEST_SET:
        got = col.query(query_embeddings=[embed_query(q)], n_results=k)["ids"][0]
        ok = expected in got
        hits += ok
        print(f"{'✅' if ok else '❌'}  {q:45s} → {got}")
    print(f"\nHit rate @top-{k}: {hits}/{len(TEST_SET)} = {hits / len(TEST_SET):.0%}")


if __name__ == "__main__":
    evaluate()
