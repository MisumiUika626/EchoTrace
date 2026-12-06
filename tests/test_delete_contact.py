import pytest

from fastapi.testclient import TestClient

from echotrace.rag.indexer import embed


def test_delete_contact_removes_owned_data(app, imported):
    cid, _ = imported
    db = app.state.db
    contact = db.one("SELECT slug FROM contacts WHERE id=?", (cid,))
    directory = db.root / "people" / contact["slug"]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SKILL.md").write_text("fictional", encoding="utf-8")
    with TestClient(app) as client:
        response = client.delete(f"/api/contacts/{cid}")
        assert response.status_code == 200
        assert client.get(f"/api/contacts/{cid}").status_code == 404
        assert client.delete(f"/api/contacts/{cid}").status_code == 404
    assert not directory.exists()
    assert not db.one("SELECT id FROM sessions WHERE contact_id=?", (cid,))
    assert not db.one("SELECT id FROM contacts WHERE id=?", (cid,))


def test_delete_contact_rejects_active_job(app, imported):
    cid, _ = imported
    db = app.state.db
    db.execute("INSERT INTO jobs(id,kind,status,payload) VALUES('busy','distill','running',?)", (f'{{"contact_id":{cid}}}',))
    with TestClient(app) as client:
        response = client.delete(f"/api/contacts/{cid}")
    assert response.status_code == 409
    assert db.one("SELECT id FROM contacts WHERE id=?", (cid,))


def test_vector_enabled_fresh_connection_can_delete_vector_rows(app, imported):
    cid, _ = imported
    db = app.state.db
    if not db.vector_available:
        pytest.skip("sqlite-vec is unavailable")
    qid = 987654321
    vector = embed("虚构向量语料")
    with db.connect() as conn:
        db.load_vec(conn)
        conn.execute(
            "INSERT INTO quotes VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (qid, cid, "m000001", "m000001", "虚构向量语料", 1.0, "{}", "user_pick",
             vector, '["m000001"]', 1, "them", "测试", 0),
        )
        conn.execute("INSERT INTO quotes_fts(rowid,tokens,contact_id) VALUES(?,?,?)", (qid, "虚构 向量 语料", cid))
        conn.execute("INSERT INTO quote_vectors(id,embedding) VALUES(?,?)", (qid, vector))

    with db.connect() as conn:
        conn.execute("DELETE FROM quote_vectors WHERE id=?", (qid,))
    with db.connect() as conn:
        db.load_vec(conn)
        assert not conn.execute("SELECT id FROM quote_vectors WHERE id=?", (qid,)).fetchone()
