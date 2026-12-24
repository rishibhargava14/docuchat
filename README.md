# DocuChat
Ask questions about PDFs and get answers with citations you can check on the page.

**Live demo:** https://docuchat-geyy.onrender.com (free hosting: the first load can take a minute). Click **Try a sample PDF**.

![DocuChat screenshot](docs/screenshot.png)

## The problem
Answers from long documents are only useful if you can check them. DocuChat shows the exact page behind each answer.

## A bug worth reading about
On a 100-page file of look-alike pages, search lost the right branch. See [docs/EXPLAIN.md](docs/EXPLAIN.md).

## What it does
- Hybrid search (BM25 + vectors), rank fusion, cross-encoder re-ranking, Gemini answers
- Click a citation to see the passage highlighted on the PDF page
- Search across up to 4 documents; scanned PDFs are transcribed by Gemini (10 pages)
- Accounts, private workspaces, account deletion, rate limits
- Postgres with pgvector, or SQLite when no database is set

## Run
    pip install -r requirements.txt
    export GEMINI_API_KEY=your-key
    uvicorn app:app --reload

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Required |
| `DATABASE_URL` | Postgres; without it data is lost on redeploy |
| `SECRET_KEY` | Keeps logins valid across restarts |
| `ADMIN_KEY` | Unlocks stats (open the site with `?admin`) |

## Quality
`pip install pytest reportlab && pytest` runs the tests. `answers.py` checks real Gemini answers.
Retrieval results on a synthetic 50-question set (filled by the **evaluate** workflow):

<!-- results -->
50 questions, 15 passages

| method | hit@3 | MRR@3 | ms/question |
|---|---|---|---|
| bm25 | 30% | 0.24 | 11 |
| vector | 92% | 0.76 | 11 |
| hybrid | 66% | 0.54 | 11 |
| weighted | 84% | 0.68 | 11 |
| rerank | 88% | 0.73 | 119 |
<!-- /results -->

Exact name and code lookups (40 questions):

<!-- lookups -->
40 questions, 40 passages

| method | hit@3 | MRR@3 | ms/question |
|---|---|---|---|
| bm25 | 100% | 1.00 | 12 |
| vector | 95% | 0.82 | 11 |
| hybrid | 100% | 1.00 | 12 |
| weighted | 100% | 1.00 | 11 |
| rerank | 100% | 1.00 | 85 |
<!-- /lookups -->

**What I learned:** on reworded questions, vector search alone found the right passage more often than equal-weight hybrid search. `weighted` trusts vectors three times more; set `VECTOR_WEIGHT=3` only if it wins on both tables. Both test sets are small and made up.

## Known limits
Only simple ruled tables are read, on the first 30 pages. Password reset needs the recovery code. Uploads interrupted by a restart must be repeated.
Gemini's free tier may use prompts for training, so do not upload private files.
