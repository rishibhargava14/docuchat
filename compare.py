"""python compare.py file.pdf questions.json  ->  hit@3 and speed for each search method"""
import json, sys, time
from pypdf import PdfReader
import app

MARK = sys.argv[4] if len(sys.argv) > 4 else "results"

pdf, questions = sys.argv[1], json.load(open(sys.argv[2]))
if pdf.endswith(".txt"):
    pages = [(1, open(pdf).read())]
else:
    pages = [(n, p.extract_text() or "") for n, p in enumerate(PdfReader(pdf).pages, 1)]
size = int(sys.argv[3]) if len(sys.argv) > 3 else 180
doc = app.index(app.chunk(pages, size=size, overlap=size // 5))
app.retrieve(doc, "warm up", mode="rerank")
flat = lambda t: " ".join(t.lower().split())
rows = [f"{len(questions)} questions, {len(app.docs[doc]['chunks'])} passages", "", "| method | hit@3 | MRR@3 | ms/question |", "|---|---|---|---|"]
for mode in ("bm25", "vector", "hybrid", "weighted", "rerank"):
    start, hits, mrr = time.perf_counter(), 0, 0.0
    for item in questions:
        found = app.retrieve(doc, item["q"], k=3, mode=mode)
        rank = next((n for n, c in enumerate(found, 1) if flat(item["expect"]) in flat(c["text"])), 0)
        hits += rank > 0
        mrr += 1 / rank if rank else 0
    rows.append(f"| {mode} | {hits / len(questions):.0%} | {mrr / len(questions):.2f} | {(time.perf_counter() - start) * 1000 / len(questions):.0f} |")
app.store.delete(doc)
table = "\n".join(rows)
print(table)
head, _, rest = open("README.md").read().partition(f"<!-- {MARK} -->")
tail = rest.partition(f"<!-- /{MARK} -->")[2]
if rest:
    open("README.md", "w").write(f"{head}<!-- {MARK} -->\n{table}\n<!-- /{MARK} -->{tail}")
