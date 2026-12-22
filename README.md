# DocuChati
Ask questions about a PDF and get cited answers.

**Pipeline:** PDF → page-aware chunks → BM25 + vector search (ChromaDB) → rank fusion → cross-encoder re-ranking → Gemini.

## Run
    pip install -r requirements.txt
    export GEMINI_API_KEY=your-key
    uvicorn app:app --reload

`python eval.py` checks retrieval. Deploy on Render with `render.yaml`.

## Settings
`GEMINI_MODEL`, `DAILY_LIMIT` (default 100), `RERANK=0` to save memory.

## Limits
Text PDFs only, up to 5 MB. Documents are held in memory and lost on restart.

Tests: `pip install pytest && pytest`

## Compare search methods
`python compare.py file.pdf questions.json` (see `questions.example.json`).

## Retrieval results
Synthetic 50-question set in `eval/`. Run the **evaluate** workflow to fill this in.
<!-- results -->
<!-- /results -->

## Storage
Set `DATABASE_URL` (Postgres) to keep documents across redeploys. Do not upload private files to a public demo.
