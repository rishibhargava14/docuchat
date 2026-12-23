"""Documents saved in Postgres when DATABASE_URL is set, else in a local SQLite file."""
import json, os, sqlite3, time
from contextlib import contextmanager



def clean(url):
    """Accept what database dashboards hand out: quotes, or a whole `psql '...'` command."""
    url = (url or "").strip().removeprefix("psql").strip().strip("'\"")
    return url or None


URL = clean(os.getenv("DATABASE_URL"))
status = "sqlite"


ready = set()
SCHEMA = ["CREATE TABLE IF NOT EXISTS docs (id TEXT PRIMARY KEY, data TEXT, created DOUBLE PRECISION)",
          "CREATE TABLE IF NOT EXISTS files (id TEXT PRIMARY KEY, data BYTEA)",
          "CREATE TABLE IF NOT EXISTS owners (id TEXT PRIMARY KEY, owner TEXT)",
          "CREATE TABLE IF NOT EXISTS users (name TEXT PRIMARY KEY, salt TEXT, hash TEXT)",
          "CREATE TABLE IF NOT EXISTS counters (k TEXT PRIMARY KEY, n INTEGER)",
          "CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)",
          "CREATE TABLE IF NOT EXISTS recovery (name TEXT PRIMARY KEY, hash TEXT)"]
VECTORS = ["CREATE EXTENSION IF NOT EXISTS vector",
           "CREATE TABLE IF NOT EXISTS vectors (id TEXT, n INTEGER, embedding vector(384), PRIMARY KEY (id, n))"]


def connect():
    if URL:
        import psycopg
        return psycopg.connect(URL, connect_timeout=10)
    return sqlite3.connect(os.getenv("DB_PATH", "docuchat.db"))


@contextmanager
def transaction():
    """One connection, committed together. Tables are created once per database."""
    db = connect()
    try:
        with db:
            cur = db.cursor()
            target = URL or os.getenv("DB_PATH", "docuchat.db")
            if target not in ready:
                for statement in SCHEMA + (VECTORS if URL else []):
                    cur.execute(statement)
            yield cur
        ready.add(target)
    finally:
        db.close()


def sql(text):
    return text.replace("?", "%s") if URL else text


def run(text, args=()):
    with transaction() as cur:
        cur.execute(sql(text), args)
        return cur.fetchall() if cur.description else []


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


def hit(key, window):
    """Count one event in the current time window. Survives restarts and expires by itself."""
    slot = f"{key}@{int(time.time() // window)}"
    return run("INSERT INTO counters VALUES (?, 1) ON CONFLICT (k) DO UPDATE SET n = counters.n + 1 RETURNING n", (slot,))[0][0]


def put_cache(key, value):
    run("INSERT INTO cache VALUES (?, ?) ON CONFLICT (k) DO UPDATE SET v = excluded.v", (key, json.dumps(value)))


def get_cache(key):
    rows = run("SELECT v FROM cache WHERE k = ?", (key,))
    return json.loads(rows[0][0]) if rows else None


def save(doc_id, chunks, vectors):
    with transaction() as cur:
        cur.execute(sql("INSERT INTO docs VALUES (?, ?, ?)"), (doc_id, json.dumps([chunks, vectors]), time.time()))
        if URL:
            cur.executemany(sql("INSERT INTO vectors VALUES (?, ?, ?::vector)"),
                            [(doc_id, n, json.dumps(v)) for n, v in enumerate(vectors)])


def prune(user, keep=10, guest_days=7, guest_total=50):
    """Retention: each person keeps their newest `keep` files; guest files also expire.
    One person's uploads never remove another account's files. Returns the removed ids."""
    newest = "SELECT docs.id FROM docs JOIN owners ON owners.id = docs.id WHERE owner = ? ORDER BY created DESC"
    old = [r[0] for r in run(newest, (user,))][keep:]
    guests = run("SELECT docs.id, created FROM docs LEFT JOIN owners ON owners.id = docs.id "
                 "WHERE owner IS NULL OR owner LIKE ? ORDER BY created DESC", ("guest:%",))
    old += [i for n, (i, created) in enumerate(guests) if n >= guest_total or created < time.time() - guest_days * 86400]
    old = list(dict.fromkeys(old))
    for doc_id in old:
        delete(doc_id)
    return old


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
    with transaction() as cur:
        for table in ("docs", "files", "owners") + (("vectors",) if URL else ()):
            cur.execute(sql(f"DELETE FROM {table} WHERE id = ?"), (doc_id,))


start()
