"""Turning PDF pages and tables into searchable passages."""
import io, re

import pdfplumber


def tokens(text):
    return re.findall(r"\w+", text.lower())


def sections(text):
    """Split a page at heading-like lines: short, capitalised, no end punctuation."""
    out, head, body = [], "", []
    for line in text.split("\n"):
        words = line.split()
        if 0 < len(words) <= 7 and words[0][0].isupper() and line.strip()[-1] not in ".,;:!?" and sum(w[0].isupper() for w in words) * 2 >= len(words):
            if body:
                out.append((head, "\n".join(body)))
            head, body = ", ".join(filter(None, [head if not body else "", " ".join(words)])), []
        else:
            body.append(line)
    out.append((head, "\n".join(body)))
    return [(h, b) if b.strip() else ("", h) for h, b in out if h or b.strip()]


def chunk(pages, size=180, overlap=40):
    return [{"page": p["page"], "text": f"{head}: {p['text']}" if head else p["text"]}
            for number, text in pages for head, body in sections(text)
            for p in split_words([(number, body)], size, overlap)]


def split_words(pages, size, overlap):
    """Group whole sentences up to `size` words, repeating up to `overlap` words."""
    out = []
    for number, text in pages:
        current = []
        for sentence in re.split(r"(?<=[.!?])\s+|\n\s*\n", text):
            words = sentence.split()
            # a very long "sentence" (tables, lists) is cut by words
            for piece in (words[i:i + size] for i in range(0, len(words), size)):
                if current and sum(map(len, current)) + len(piece) > size:
                    out.append({"page": number, "text": " ".join(w for s in current for w in s)})
                    while current and sum(map(len, current)) > overlap:
                        current.pop(0)
                    if sum(map(len, current)) + len(piece) > size:
                        current = []
                current.append(piece)
        if current:
            out.append({"page": number, "text": " ".join(w for s in current for w in s)})
    return out


def table_chunks(data, max_pages=30):
    """Each table row as "Header: value" pairs, so numbers keep their meaning."""
    out = []
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for number, page in enumerate(pdf.pages[:max_pages], 1):
                for table in page.extract_tables():
                    head = table[0]
                    for row in table[1:]:
                        pairs = "; ".join(f"{h}: {v}" for h, v in zip(head, row) if h and v)
                        if pairs:
                            out.append({"page": number, "text": "Table row: " + pairs})
    except Exception as error:
        print("table reading skipped:", type(error).__name__)
    return out
