"""Retrieval check: python eval.py"""
import app

FACTS = [
    ("Refunds are issued within 14 days of cancellation.", "How long do refunds take?"),
    ("The office is closed on every second Saturday.", "When is the office shut?"),
    ("Passwords must contain at least twelve characters.", "What is the password length rule?"),
    ("Error code E42 means the printer tray is empty.", "What does E42 mean?"),
    ("Interns receive one paid leave day per month.", "How much leave do interns get?"),
]
doc = app.index([{"page": i, "text": t} for i, (t, _) in enumerate(FACTS, 1)])
hits = sum(app.retrieve(doc, q, k=1)[0]["page"] == i for i, (_, q) in enumerate(FACTS, 1))
print(f"hit@1: {hits}/{len(FACTS)}")
