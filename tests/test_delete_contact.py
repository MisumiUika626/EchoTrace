from fastapi.testclient import TestClient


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
