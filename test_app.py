import json

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import app

PASSAGES = [{"page": 2, "text": "Refunds take 14 days."}]


class Stream:
    def __init__(self, status, lines):
        self.status_code, self.lines = status, lines
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def raise_for_status(self): pass
    def iter_lines(self): return iter(self.lines)


def fake(status, lines=(), seen=None):
    def stream(method, url, **kw):
        (seen if seen is not None else {}).update(url=url, **kw)
        return Stream(status, list(lines))
    return stream


def event(text):
    return "data: " + json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}}]})


def test_generate_streams_pieces(monkeypatch):
    seen = {}
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(app.httpx, "stream", fake(200, [event("14 "), "", event("days [1].")], seen))
    assert list(app.generate("How long?", PASSAGES)) == ["14 ", "days [1]."]
    assert "streamGenerateContent" in seen["url"] and seen["headers"]["x-goog-api-key"] == "k"


def test_generate_reports_free_limit(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(app.httpx, "stream", fake(429))
    with pytest.raises(HTTPException) as error:
        list(app.generate("How long?", PASSAGES))
    assert error.value.status_code == 429


def test_generate_reports_missing_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(HTTPException) as error:
        list(app.generate("How long?", PASSAGES))
    assert "GEMINI_API_KEY" in error.value.detail


def test_bad_pdf_is_rejected():
    response = TestClient(app.app).post("/upload", files={"file": ("x.pdf", b"nope")})
    assert response.status_code == 400


def test_unknown_document_is_rejected():
    response = TestClient(app.app).post("/ask", json={"doc_id": "gone", "question": "hello"})
    assert response.status_code == 404


def test_summary_reads_the_whole_document(monkeypatch):
    app.docs["d1"] = {"chunks": [{"page": n, "text": f"part {n}"} for n in range(1, 21)]}
    seen = []
    monkeypatch.setattr(app, "generate", lambda q, p: seen.extend(p) or "Summary [1].")
    response = TestClient(app.app).post("/summary", json={"doc_id": "d1"})
    app.docs.pop("d1")
    assert response.status_code == 200 and len(seen) == 20


def test_chunks_keep_sentences_whole():
    text = "One two three four. Five six seven eight. Nine ten eleven."
    parts = [c["text"] for c in app.chunk([(1, text)], size=10, overlap=0)]
    assert parts == ["One two three four. Five six seven eight.", "Nine ten eleven."]


def test_follow_up_uses_previous_question(monkeypatch):
    seen = {}
    monkeypatch.setattr(app, "retrieve", lambda d, q: seen.update(search=q) or PASSAGES)
    monkeypatch.setattr(app, "generate", lambda q, p: seen.update(prompt=q) or "ok")
    app.docs["d2"] = {}
    response = TestClient(app.app).post("/ask", json={"doc_id": "d2", "question": "And the second?", "previous": "List the roles", "previous_answer": "Intern and developer"})
    app.docs.pop("d2")
    assert "List the roles" in seen["search"] and "List the roles" in seen["prompt"]
    assert "Intern and developer" in seen["prompt"]
    assert "ms" in json.loads(response.text.splitlines()[-1])


def test_one_visitor_cannot_use_the_whole_limit(monkeypatch):
    monkeypatch.setattr(app, "USER_LIMIT", 2)
    app.count_request("a"); app.count_request("a")
    with pytest.raises(HTTPException):
        app.count_request("a")
    app.count_request("b")


def test_document_survives_a_restart_and_can_be_deleted(monkeypatch):
    class F:
        def embed(self, texts, **kw):
            import numpy
            return [numpy.ones(384) for _ in texts]
    monkeypatch.setitem(app._models, "e", F())
    doc_id = app.index([{"page": 1, "text": "kept text"}])
    app.forget(doc_id)  # what a restart does to memory
    assert app.get_doc(doc_id)["chunks"][0]["text"] == "kept text"
    assert TestClient(app.app).delete(f"/doc/{doc_id}").status_code == 200
    with pytest.raises(HTTPException):
        app.get_doc(doc_id)


def test_citation_check_counts_cited_points():
    answer = "Roles:\n* Intern [1].\n* Developer.\n* Lead [9]."
    assert app.citation_check(answer, 2) == {"cited": 1, "points": 3}


def test_stats_report_latency_and_feedback(monkeypatch):
    monkeypatch.setenv("ADMIN_KEY", "secret")
    app.errors.clear(); app.timings.clear(); app.votes.update(up=0, down=0)
    app.timings.extend([100, 200, 900])
    client = TestClient(app.app)
    assert client.post("/feedback", json={"helpful": True}).status_code == 200
    assert client.get("/stats", headers={"x-admin-key": "secret"}).json() == {"answers": 3, "p50_ms": 200, "p95_ms": 900, "up": 1, "down": 0, "errors": []}


def test_stats_are_private(monkeypatch):
    client = TestClient(app.app)
    monkeypatch.delenv("ADMIN_KEY", raising=False)
    assert client.get("/stats").status_code == 403
    monkeypatch.setenv("ADMIN_KEY", "secret")
    assert client.get("/stats", headers={"x-admin-key": "wrong"}).status_code == 403


def test_visitor_is_identified_by_the_real_ip_not_the_proxy():
    from starlette.requests import Request
    request = Request({"type": "http", "client": ("10.0.0.1", 1), "headers": [
        (b"cf-connecting-ip", b"203.0.113.5"), (b"x-forwarded-for", b"1.2.3.4, 10.9.9.9")]})
    assert app.client(request) == "203.0.113.5"


def test_original_pdf_is_served_until_deleted(monkeypatch):
    from reportlab.pdfgen import canvas
    import io, numpy

    class F:
        def embed(self, texts, **kw):
            return [numpy.ones(384) for _ in texts]
    monkeypatch.setitem(app._models, "e", F())
    buffer = io.BytesIO()
    page = canvas.Canvas(buffer)
    page.drawString(60, 750, "Refunds take 14 days.")
    page.save()
    client = TestClient(app.app)
    doc_id = client.post("/upload", files={"file": ("a.pdf", buffer.getvalue())}).json()["doc_id"]
    got = client.get(f"/doc/{doc_id}/pdf")
    assert got.content == buffer.getvalue() and got.headers["content-type"] == "application/pdf"
    client.delete(f"/doc/{doc_id}")
    assert client.get(f"/doc/{doc_id}/pdf").status_code == 404


def test_heading_stays_with_its_text():
    parts = app.chunk([(1, "Leave Policy\nStaff get 18 days.\nTravel Rules\nBook early.")])
    assert [p["text"] for p in parts] == ["Leave Policy: Staff get 18 days.", "Travel Rules: Book early."]


def test_scanned_pdf_is_read_by_gemini(monkeypatch):
    monkeypatch.setattr(app, "gemini", lambda parts: "<<<PAGE 1>>>\nHello.\n<<<PAGE 2>>>\nBye.")
    assert app.ocr(b"%PDF") == [(1, "Hello."), (2, "Bye.")]


def test_two_part_question_searches_each_part(monkeypatch):
    monkeypatch.setattr(app, "gemini", lambda parts: "leave days\nnotice period")
    found = {"leave days": "A", "notice period": "B"}
    monkeypatch.setattr(app, "retrieve", lambda d, q: [{"page": 1, "text": found[q] + d}])
    texts = [p["text"] for p in app.gather(["x", "y"], "leave days and notice period?", "s")]
    assert texts == ["Ax", "Ay", "Bx", "By"]


def test_search_still_works_if_planning_fails(monkeypatch):
    def broken(parts):
        raise RuntimeError("quota")
    monkeypatch.setattr(app, "gemini", broken)
    assert app.plan("compare a and b", "compare a and b") == ["compare a and b"]


@pytest.fixture
def fake_embed(monkeypatch):
    class F:
        def embed(self, texts, **kw):
            import numpy
            return [numpy.ones(384) for _ in texts]
    monkeypatch.setitem(app._models, "e", F())


def pdf_bytes():
    import io
    from reportlab.pdfgen import canvas
    buffer = io.BytesIO()
    page = canvas.Canvas(buffer)
    page.drawString(60, 750, "Private salary note.")
    page.save()
    return buffer.getvalue()


def test_documents_are_private_to_their_owner(fake_embed):
    owner, stranger = TestClient(app.app), TestClient(app.app)
    doc_id = owner.post("/upload", files={"file": ("p.pdf", pdf_bytes())}).json()["doc_id"]
    assert owner.get(f"/doc/{doc_id}/pdf").status_code == 200
    assert stranger.get(f"/doc/{doc_id}/pdf").status_code == 404
    assert stranger.delete(f"/doc/{doc_id}").status_code == 404
    assert stranger.post("/ask", json={"doc_id": doc_id, "question": "salary?"}).status_code == 404


def test_account_keeps_documents_across_devices(fake_embed):
    laptop, phone = TestClient(app.app), TestClient(app.app)
    doc_id = laptop.post("/upload", files={"file": ("p.pdf", pdf_bytes())}).json()["doc_id"]
    name = "u" + doc_id[1:12]
    assert laptop.post("/register", json={"name": name, "password": "longpassword"}).status_code == 200
    assert phone.post("/login", json={"name": name, "password": "wrong-password"}).status_code == 401
    assert phone.post("/login", json={"name": name, "password": "longpassword"}).status_code == 200
    assert [doc_id, "p.pdf"] in phone.get("/me").json()["docs"]


@pytest.mark.parametrize("pasted", [
    "psql 'postgresql://u:p@host/db?sslmode=require'", ' "postgresql://u:p@host/db?sslmode=require" '])
def test_pasted_database_url_is_cleaned(pasted):
    import store
    assert store.clean(pasted) == "postgresql://u:p@host/db?sslmode=require"


def test_broken_database_falls_back_to_sqlite(monkeypatch):
    import store
    monkeypatch.setattr(store, "URL", "postgresql://u:wrong@localhost:1/db")
    monkeypatch.setattr(store, "status", "")
    store.start()
    assert store.URL is None and "database failed" in store.status
    assert store.run("SELECT 1") == [(1,)]
    assert "database failed" in TestClient(app.app).get("/health").json()["storage"]


def test_exact_name_in_question_is_never_ranked_out(monkeypatch):
    import numpy
    class F:
        def embed(self, t, **kw): return [numpy.ones(384) for _ in t]
        def query_embed(self, q): return [numpy.ones(384)]
        def rerank(self, q, t, **kw): return [0.0 if "Upper Valley" in x else 1.0 for x in t]  # a bad ranker
    monkeypatch.setitem(app._models, "e", F()); monkeypatch.setitem(app._models, "r", F())
    texts = [f"The Branch{n} office employs {n} people." for n in range(40)] + ["The Upper Valley office employs 96 people."]
    doc = app.index([{"page": n, "text": t} for n, t in enumerate(texts, 1)])
    found = app.retrieve(doc, "how many people work at upper valley?")
    assert any("96 people" in c["text"] for c in found) and len(found) == 4


def test_page_title_is_kept_above_sub_headings():
    parts = app.chunk([(1, "Upper Valley Branch\nOverview\nStaff number 96.")])
    assert parts[0]["text"] == "Upper Valley Branch, Overview: Staff number 96."


def put(doc_id, owner):
    import store
    store.save(doc_id, [{"text": "x"}], [[0.0] * 384])
    store.run("INSERT INTO owners VALUES (?, ?)", (doc_id, owner))


def test_one_persons_uploads_never_delete_anothers():
    import store, uuid
    mine, other = "user:" + uuid.uuid4().hex, "user:" + uuid.uuid4().hex
    first = uuid.uuid4().hex
    put(first, mine)
    ids = [uuid.uuid4().hex for _ in range(12)]
    for i in ids:
        put(i, other)
    removed = store.prune(other)
    assert store.load(first) and removed and set(removed) <= set(ids)
    assert sum(store.load(i) is not None for i in ids) == 10


def test_saving_a_large_document_uses_one_connection(monkeypatch):
    import store, uuid
    opened, real = [], store.connect
    monkeypatch.setattr(store, "connect", lambda: opened.append(1) or real())
    store.save(uuid.uuid4().hex, [{"text": "x"}] * 300, [[0.0] * 384] * 300)
    assert len(opened) == 1


def test_background_upload_reports_progress(fake_embed):
    import time
    owner, stranger = TestClient(app.app), TestClient(app.app)
    job = owner.post("/upload?background=1", files={"file": ("p.pdf", pdf_bytes())}).json()["job_id"]
    for _ in range(100):
        state = owner.get(f"/jobs/{job}").json()
        if state["state"] != "working":
            break
        time.sleep(0.05)
    assert state["state"] == "done" and state["done"] == state["total"] and state["result"]["doc_id"]
    assert stranger.get(f"/jobs/{job}").status_code == 404


def test_deleting_an_account_removes_its_files(fake_embed):
    import store, uuid
    client, name = TestClient(app.app), "u" + uuid.uuid4().hex[:10]
    account = {"name": name, "password": "longpassword"}
    client.post("/register", json=account)
    doc_id = client.post("/upload", files={"file": ("p.pdf", pdf_bytes())}).json()["doc_id"]
    assert client.request("DELETE", "/account", json={"password": "wrong-password"}).status_code == 401
    assert client.request("DELETE", "/account", json={"password": "longpassword"}).status_code == 200
    assert store.load(doc_id) is None and store.load_file(doc_id) is None
    assert client.post("/login", json=account).status_code == 401


def test_quality_gate():
    import answers
    assert answers.passed(10, 12, 0.8) and not answers.passed(9, 12, 0.8)


@pytest.fixture(autouse=True)
def fresh_limits():
    import store
    store.run("DELETE FROM counters")
    store.run("DELETE FROM cache")


def account(n):
    import uuid
    return {"name": f"t{n}{uuid.uuid4().hex[:8]}", "password": "longpassword"}


def test_signups_are_limited_per_visitor():
    client = TestClient(app.app)
    codes = [client.post("/register", json=account(n)).status_code for n in range(7)]
    assert codes == [200] * 5 + [429] * 2


def test_login_lockout_expires(monkeypatch):
    import store
    client, user, now = TestClient(app.app), account(1), [900 * 1000]
    monkeypatch.setattr(store.time, "time", lambda: now[0])
    client.post("/register", json=user)
    for _ in range(10):
        client.post("/login", json={**user, "password": "wrongpassword"})
    assert client.post("/login", json=user).status_code == 429
    now[0] += 901
    assert client.post("/login", json=user).status_code == 200


def test_security_headers_and_sample_file():
    client = TestClient(app.app)
    headers = client.get("/").headers
    assert "frame-ancestors 'none'" in headers["content-security-policy"] and headers["x-content-type-options"] == "nosniff"
    assert client.get("/sample.pdf").content.startswith(b"%PDF")


def test_tables_become_labelled_rows():
    import io, textsplit
    from reportlab.platypus import SimpleDocTemplate, Table
    buffer = io.BytesIO()
    SimpleDocTemplate(buffer).build([Table([["City", "Limit"], ["Pune", "4000"]], style=[("GRID", (0, 0), (-1, -1), 1, "black")])])
    assert textsplit.table_chunks(buffer.getvalue()) == [{"page": 1, "text": "Table row: City: Pune; Limit: 4000"}]


def test_recovery_code_resets_password_once():
    client, user = TestClient(app.app), account(9)
    code = client.post("/register", json=user).json()["recovery_code"]
    body = {"name": user["name"], "password": "brandnewpass", "code": code}
    assert client.post("/reset", json={**body, "code": "wrong"}).status_code == 401
    assert client.post("/reset", json=body).status_code == 200
    assert client.post("/login", json={"name": user["name"], "password": "brandnewpass"}).status_code == 200
    assert client.post("/reset", json=body).status_code == 401


def test_summary_is_cached(monkeypatch):
    import uuid
    calls, doc = [], "c" + uuid.uuid4().hex
    app.docs[doc] = {"chunks": [{"page": 1, "text": "x"}]}
    monkeypatch.setattr(app, "generate", lambda q, p: calls.append(1) or "Short [1].")
    client = TestClient(app.app)
    first, second = client.post("/summary", json={"doc_id": doc}), client.post("/summary", json={"doc_id": doc})
    app.docs.pop(doc)
    assert len(calls) == 1 and "Short [1]." in second.text.replace('"}\\n{"text": "', "")


def test_upload_lost_in_a_restart_is_reported(fake_embed):
    client = TestClient(app.app)
    job = client.post("/upload?background=1", files={"file": ("p.pdf", pdf_bytes())}).json()["job_id"]
    import time
    time.sleep(1)
    app.jobs.clear()  # a restart
    assert client.get(f"/jobs/{job}").json()["state"] in ("done", "error")


def test_quality_check_needs_a_citation():
    import answers
    assert answers.verdict("18 days [1].", "YES", answerable=True)
    assert not answers.verdict("18 days.", "YES", answerable=True)
    assert not answers.verdict("18 days [1].", "NO", answerable=True)


def test_broad_questions_read_the_whole_document(monkeypatch):
    app.docs["b1"] = {"chunks": [{"page": n, "text": f"part {n}"} for n in range(1, 21)]}
    monkeypatch.setattr(app, "retrieve", lambda d, q: [{"page": 1, "text": "part 1"}])
    assert len(app.gather(["b1"], "What are the key points?", "s")) == 20
    assert len(app.gather(["b1"], "Who is the manager?", "s")) == 1
    app.docs.pop("b1")


def test_signup_errors_are_readable():
    reply = TestClient(app.app).post("/register", json={"name": "two words", "password": "longpassword"})
    assert reply.status_code == 422 and "no spaces" in reply.json()["detail"]


def test_vector_weight_changes_the_fusion():
    assert app.fuse([1, 2], [2, 1], 3)[0] == 1 and app.fuse([1, 2], [2, 1], 0.3)[0] == 2
