# DocuChat
Ask questions about PDFs and get answers with citations you can check on the page.

**Live demo:** https://docuchat-geyy.onrender.com (free hosting: the first load can take a minute). Click **Try a sample PDF**.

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
_Not measured yet._
<!-- /results -->

## Known limits
Tables are not parsed. No password reset. Upload progress and error history are lost on restart.
Gemini's free tier may use prompts for training, so do not upload private files.
