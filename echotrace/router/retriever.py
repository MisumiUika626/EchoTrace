import hashlib
import math
import struct

from echotrace.util import now

from .ollama import RouterLocalError


class PoliteRetriever:
    def __init__(self, db, polite_library, ollama):
        self.db = db
        self.polite_library = polite_library
        self.ollama = ollama

    @staticmethod
    def _corpus_text(entry):
        return f"场景：{entry['scene']}\n回复：{entry['text']}\n使用提醒：{entry['reminder']}"

    @staticmethod
    def _normalize(vector):
        norm = math.sqrt(sum(value * value for value in vector))
        if not norm:
            raise RouterLocalError("invalid_embedding")
        return [value / norm for value in vector]

    @staticmethod
    def _pack(vector):
        return struct.pack(f"{len(vector)}f", *vector)

    @staticmethod
    def _unpack(blob, dimensions):
        if not blob or len(blob) != dimensions * 4:
            raise RouterLocalError("invalid_embedding")
        return struct.unpack(f"{dimensions}f", blob)

    async def retrieve(self, text, recent_context, limit=5):
        entries = self.polite_library.list_entries(enabled=True)
        if not entries:
            return []
        model = self.ollama.settings["embedding_model"]
        active_ids = {entry["id"] for entry in entries}
        placeholders = ",".join("?" for _ in active_ids)
        with self.db.connect() as conn:
            conn.execute("DELETE FROM polite_embeddings WHERE model<>?", (model,))
            conn.execute(
                f"DELETE FROM polite_embeddings WHERE entry_id NOT IN ({placeholders})",
                tuple(active_ids),
            )

        cached = {row["entry_id"]: row for row in self.db.rows(
            "SELECT * FROM polite_embeddings WHERE model=?", (model,))}
        prepared = []
        stale = []
        for entry in entries:
            content = self._corpus_text(entry)
            fingerprint = hashlib.sha256(content.encode("utf-8")).hexdigest()
            prepared.append((entry, content, fingerprint))
            row = cached.get(entry["id"])
            if not row or row["content_hash"] != fingerprint:
                stale.append((entry, content, fingerprint))

        combined = "\n".join(str(item.get("text", "")) for item in recent_context[-20:] if item.get("text"))
        combined = (combined + "\n" + (text or "")).strip()
        classification = self.polite_library.classify(combined)
        if classification["risk"]:
            raise RouterLocalError("risk_detected")
        query = f"当前场景：{classification['scene'] or 'unknown'}\n最近对话：{combined}"
        requested = [item[1] for item in stale] + [query]
        vectors = await self.ollama.embed(requested)
        if len(vectors) != len(requested):
            raise RouterLocalError("invalid_embedding")
        dimensions = len(vectors[0])
        if not dimensions or any(len(vector) != dimensions for vector in vectors):
            raise RouterLocalError("invalid_embedding")
        normalized = [self._normalize(vector) for vector in vectors]
        query_vector = normalized[-1]

        dimension_changed = any(
            row["dimensions"] != dimensions for row in cached.values()
            if row["entry_id"] in active_ids
        )
        if dimension_changed:
            corpus_vectors = await self.ollama.embed([item[1] for item in prepared])
            if (len(corpus_vectors) != len(prepared)
                    or any(len(vector) != dimensions for vector in corpus_vectors)):
                raise RouterLocalError("invalid_embedding")
            corpus_vectors = [self._normalize(vector) for vector in corpus_vectors]
            with self.db.connect() as conn:
                for (entry, _content, fingerprint), vector in zip(prepared, corpus_vectors):
                    conn.execute(
                        "INSERT OR REPLACE INTO polite_embeddings"
                        "(entry_id,model,content_hash,dimensions,embedding,updated_at) VALUES(?,?,?,?,?,?)",
                        (entry["id"], model, fingerprint, dimensions, self._pack(vector), now()),
                    )
            stale = []
            cached = {row["entry_id"]: row for row in self.db.rows(
                "SELECT * FROM polite_embeddings WHERE model=?", (model,))}

        if stale:
            with self.db.connect() as conn:
                for (entry, _content, fingerprint), vector in zip(stale, normalized[:-1]):
                    conn.execute(
                        "INSERT OR REPLACE INTO polite_embeddings"
                        "(entry_id,model,content_hash,dimensions,embedding,updated_at) VALUES(?,?,?,?,?,?)",
                        (entry["id"], model, fingerprint, dimensions, self._pack(vector), now()),
                    )
            cached = {row["entry_id"]: row for row in self.db.rows(
                "SELECT * FROM polite_embeddings WHERE model=?", (model,))}

        ranked = []
        for entry, _content, fingerprint in prepared:
            row = cached.get(entry["id"])
            if not row or row["content_hash"] != fingerprint or row["dimensions"] != dimensions:
                raise RouterLocalError("invalid_embedding")
            vector = self._unpack(row["embedding"], dimensions)
            scene_bonus = 1.0 if classification["scene"] and entry["scene"] == classification["scene"] else 0.0
            score = scene_bonus + sum(left * right for left, right in zip(query_vector, vector))
            ranked.append((score, entry["id"], entry))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [entry for _score, _entry_id, entry in ranked[:max(1, min(int(limit), 20))]]
