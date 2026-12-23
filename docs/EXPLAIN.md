# Interview notes: how DocuChat finds an answer
1. **Split** (`textsplit.py`): whole sentences, about 180 words, with the page heading kept. Table rows become "Header: value".
2. **Two searches** (`retrieve`): BM25 matches words; vector search matches meaning.
3. **Merge**: reciprocal rank fusion adds 1/(60+rank) from each list, so scores on different scales can be combined.
4. **Re-rank**: a cross-encoder reads question and passage together. Slower but sharper, so it sees only the top 12.
5. **Name guard** (`name_matches`): on 100 near-identical pages the ranking lost the right branch. A passage holding a rare two-word name from the question now always gets through.
6. **Answer**: Gemini sees only those passages and must cite them.

**Be ready for:** Why not only vectors? What does re-ranking cost? What still fails? (Single-word names, very large tables, questions that need counting.)
