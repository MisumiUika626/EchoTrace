from echotrace.advisor.self_history import retrieve_self_history


def test_neighboring_self_reply_is_retrieved(app, imported):
    cid, _ = imported
    rows = app.state.db.rows("SELECT m.id,m.sender,m.text FROM messages m JOIN sessions s ON s.id=m.session_id WHERE s.contact_id=? ORDER BY m.sequence,m.id LIMIT 2", (cid,))
    assert rows
    result = retrieve_self_history(app.state.db, cid, rows[0]["text"][:4], set(), limit=2)
    assert all(item["sender"] == "me" for item in result)


def test_short_chinese_hit_expands_to_self_reply_and_respects_budget(app, imported):
    cid, _ = imported
    pair = app.state.db.one(
        "SELECT a.id AS ask_id,b.id AS reply_id,b.evidence_id AS reply_evidence "
        "FROM messages a JOIN messages b ON b.session_id=a.session_id AND b.sequence=a.sequence+1 "
        "JOIN sessions s ON s.id=a.session_id WHERE s.contact_id=? AND a.sender='them' AND b.sender='me' LIMIT 1", (cid,))
    assert pair
    app.state.db.execute("UPDATE messages SET text='你有什么推荐？' WHERE id=?", (pair["ask_id"],))
    app.state.db.execute("UPDATE messages SET text='我推荐《风之名》。' WHERE id=?", (pair["reply_id"],))
    found = retrieve_self_history(app.state.db, cid, "推荐", set(), limit=8)
    assert pair["reply_evidence"] in {row["id"] for row in found}
    assert all(row["sender"] == "me" for row in found)
    assert retrieve_self_history(app.state.db, cid, "推荐", set(), token_budget=1) == []
    long_query = ("我：好多新书，现在书架几乎完全放满。我喜欢科幻奇幻和复杂故事。\n"
                  "对方：有没有愿意推荐的系列？")
    found_with_history = retrieve_self_history(app.state.db, cid, long_query, set())
    assert pair["reply_evidence"] in {row["id"] for row in found_with_history}
