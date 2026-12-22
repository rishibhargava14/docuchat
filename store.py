"""Documents saved in Postgres when DATABASE_URL is set, else in a local SQLite file."""
import json, os, sqlite3, time

URL = os.getenv("DATABASE_URL")


def run(sql, args=()):
    if URL:
        import psycopg
        db, sql = psycopg.connect(URL), sql.replace("?", "%s")
    else:
        db = sqlite3.connect(os.getenv("DB_PATH", "docuchat.db"))
    try:
        with db:  # commits
            db.cursor().execute("CREATE TABLE IF NOT EXISTS docs (id TEXT PRIMARY KEY, data TEXT, created DOUBLE PRECISION)")
            cur = db.cursor()
            cur.execute(sql, args)
            return cur.fetchall() if cur.description else []
    finally:
        db.close()


def save(doc_id, chunks, vectors, keep=20):
    run("INSERT INTO docs VALUES (?, ?, ?)", (doc_id, json.dumps([chunks, vectors]), time.time()))
    run("DELETE FROM docs WHERE id NOT IN (SELECT id FROM docs ORDER BY created DESC LIMIT ?)", (keep,))


def load(doc_id):
    rows = run("SELECT data FROM docs WHERE id = ?", (doc_id,))
    return json.loads(rows[0][0]) if rows else None


def delete(doc_id):
    run("DELETE FROM docs WHERE id = ?", (doc_id,))
