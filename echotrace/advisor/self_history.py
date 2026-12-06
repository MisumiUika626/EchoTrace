"""Bounded, local retrieval of the user's own earlier messages."""

from echotrace.llm.client import estimate_tokens
from echotrace.rag.indexer import tokenize


def retrieve_self_history(db, contact_id: int, query: str, recent_ids: set, *, limit: int = 8,
                          token_budget: int = 2000) -> list[dict]:
    latest = query.strip().splitlines()[-1][-200:] if query.strip() else ""
    terms = list(dict.fromkeys(t for t in tokenize(latest) if len(t) >= 2 and
                               t not in {"对方", "我们", "你们", "什么", "怎么", "最近", "一个", "有没有"}))[:8]
    candidates = {}
    for term_index, term in enumerate(terms):
        if len(term) >= 3:
            rows = db.rows(
                "SELECT m.id,m.session_id,m.sequence,m.evidence_id,m.ts,m.sender,m.text "
                "FROM messages_fts f JOIN messages m ON m.id=f.rowid "
                "JOIN sessions s ON s.id=m.session_id "
                "WHERE s.contact_id=? AND messages_fts MATCH ? LIMIT 24", (contact_id, '"' + term.replace('"', '') + '"'))
        else:
            rows = db.rows(
                "SELECT m.id,m.session_id,m.sequence,m.evidence_id,m.ts,m.sender,m.text "
                "FROM messages m JOIN sessions s ON s.id=m.session_id "
                "WHERE s.contact_id=? AND m.id IN (SELECT id FROM messages WHERE session_id=m.session_id "
                "ORDER BY id DESC LIMIT 5000) AND m.text LIKE ? ORDER BY m.id DESC LIMIT 24",
                (contact_id, '%' + term.replace('%', '\\%').replace('_', '\\_') + '%'))
        for row in rows:
            previous = candidates.get(row["id"])
            weight = term_index + 1
            if previous is None or weight > previous[1]:
                candidates[row["id"]] = (row, weight)
    ranked = []
    for hit, hit_weight in candidates.values():
        if hit["sequence"] is None:
            continue
        neighbors = db.rows(
            "SELECT id,sequence,evidence_id,ts,sender,text FROM messages "
            "WHERE session_id=? AND sequence BETWEEN ? AND ? AND sender='me' ORDER BY sequence",
            (hit["session_id"], hit["sequence"] - 2, hit["sequence"] + 2))
        for row in neighbors:
            identifier = row["evidence_id"] or row["id"]
            if identifier in recent_ids:
                continue
            score = sum(term in row["text"] for term in terms) * 2 + (row["id"] == hit["id"])
            score += hit_weight * 2
            if hit["sender"] == "them" and row["sequence"] > hit["sequence"]:
                score += 3
            score -= abs(row["sequence"] - hit["sequence"]) * .1
            ranked.append((score, row["sequence"], row["id"], row))
    output, seen, used = [], set(), 0
    for _, _, _, row in sorted(ranked, key=lambda item: (-item[0], item[1], item[2])):
        identifier = row["evidence_id"] or row["id"]
        if identifier in seen:
            continue
        item = {"id": identifier, "sequence": row["sequence"], "ts": row["ts"],
                "sender": "me", "text": row["text"]}
        cost = estimate_tokens(item)
        if used + cost > token_budget:
            continue
        output.append(item)
        seen.add(identifier)
        used += cost
        if len(output) >= limit:
            break
    return output
