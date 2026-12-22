"""Documents saved in Postgres when DATABASE_URL is set, else in a local SQLite file."""
import json, os, sqlite3, time



def clean(url):
    """Accept what database dashboards hand out: quotes, or a whole `psql '...'` command."""
    url = (url or "").strip().removeprefix("psql").strip().strip("'\"")
    return url or None


URL = clean(os.getenv("DATABASE_URL"))
status = "sqlite"


def run(sql, args=()):
    if URL:
        import psycopg
        db, sql = psycopg.connect(URL, connect_timeout=10), sql.replace("?", "%s")
    else:
        db = sqlite3.connect(os.getenv("DB_PATH", "docuchat.db"))
    try:
        with db:  # commits
            db.cursor().execute("CREATE TABLE IF NOT EXISTS docs (id TEXT PRIMARY KEY, data TEXT, created DOUBLE PRECISION)")
            db.cursor().execute("CREATE TABLE IF NOT EXISTS files (id TEXT PRIMARY KEY, data BYTEA)")
            db.cursor().execute("CREATE TABLE IF NOT EXISTS owners (id TEXT PRIMARY KEY, owner TEXT)")
            db.cursor().execute("CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, salt TEXT, hash TEXT)")
            if URL:
                db.cursor().execute("CREATE EXTENSION IF NOT EXISTS vector")
                db.cursor().execute("CREATE TABLE IF NOT EXISTS vectors (id TEXT, n INTEGER, embedding vector(384), PRIMARY KEY (id, n))")
            cur = db.cursor()
            cur.execute(sql, args)
            return cur.fetchall() if cur.description else []
    finally:
        db.close()


def start():
    """Check the database once. If it is broken, keep the site working on SQLite."""
    global URL, status
    status = "sqlite"
    if not URL:
        return
    try:
        run("SELECT 1")
        status = "postgres"
    except Exception as error:
        print(f"DATABASE_URL failed, using SQLite instead: {type(error).__name__}: {str(error).replace(URL, '<url>')}")
        status = f"sqlite (database failed: {type(error).__name__})"
        URL = None


def save(doc_id, chunks, vectors, keep=20):
    run("INSERT INTO docs VALUES (?, ?, ?)", (doc_id, json.dumps([chunks, vectors]), time.time()))
    run("DELETE FROM docs WHERE id NOT IN (SELECT id FROM docs ORDER BY created DESC LIMIT ?)", (keep,))
    for table in ("files", "owners") + (("vectors",) if URL else ()):
        run(f"DELETE FROM {table} WHERE id NOT IN (SELECT id FROM docs)")
    if URL:
        for n, v in enumerate(vectors):
            run("INSERT INTO vectors VALUES (?, ?, ?::vector)", (doc_id, n, json.dumps(v)))


def nearest(doc_id, vector, limit):
    rows = run("SELECT n FROM vectors WHERE id = ? ORDER BY embedding <=> ?::vector LIMIT ?", (doc_id, json.dumps(vector), limit))
    return [r[0] for r in rows]


def save_file(doc_id, data):
    run("INSERT INTO files VALUES (?, ?)", (doc_id, data))


def load_file(doc_id):
    rows = run("SELECT data FROM files WHERE id = ?", (doc_id,))
    return bytes(rows[0][0]) if rows else None


def load(doc_id):
    rows = run("SELECT data FROM docs WHERE id = ?", (doc_id,))
    return json.loads(rows[0][0]) if rows else None


def delete(doc_id):
    run("DELETE FROM docs WHERE id = ?", (doc_id,))
    for table in ("files", "owners") + (("vectors",) if URL else ()):
        run(f"DELETE FROM {table} WHERE id = ?", (doc_id,))


start()
