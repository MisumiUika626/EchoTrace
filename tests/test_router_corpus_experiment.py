import json
from pathlib import Path

import pytest

from scripts.benchmark_reply_router_corpus import cache_fingerprint, load_draft_corpus, warm_corpus

HEADER = "seed_key,scene,category,text,reminder,suitable_for,avoid_when,enabled,review_status,author,requires_speaker_confirmation,risk_scope\n"


def test_draft_flags_preserved_and_confirmation_items_excluded(tmp_path):
    p = tmp_path / "draft.csv"
    p.write_text(
        HEADER
        + "a,greeting,问候,你好,问候用途,问候,实质任务,False,ai_draft,AI,False,低风险\n"
        + "b,check_in,问候,我可以听,需确认本人,问候,未确认意愿,False,ai_draft,AI,True,低风险\n"
    )
    rows = load_draft_corpus(p)
    assert len(rows) == 2
    assert rows[0]["enabled"] is True and rows[0]["source_enabled"] is False
    assert rows[0]["review_status"] == "ai_draft" and rows[0]["experiment_only"] is True
    assert rows[1]["enabled"] is False and rows[1]["requires_speaker_confirmation"] is True


@pytest.mark.parametrize("change", ["duplicate", "bad_bool", "missing"])
def test_invalid_corpus_fails_without_silent_coercion(tmp_path, change):
    row = "a,greeting,问候,你好,用途,问候,任务,False,ai_draft,AI,False,低风险\n"
    text = HEADER + row
    if change == "duplicate":
        text += row
    if change == "bad_bool":
        text = text.replace("False", "maybe", 1)
    if change == "missing":
        text = text.replace("你好", "")
    p = tmp_path / "draft.csv"
    p.write_text(text)
    with pytest.raises(ValueError):
        load_draft_corpus(p)


def test_cache_fingerprint_binds_exact_text_instruction_model_and_version():
    entry = {"id": 1, "seed_key": "a", "scene": "greeting", "text": "你好", "reminder": "用于问候"}
    a = cache_fingerprint([entry], {"embedding": "digest1"})
    assert a != cache_fingerprint([{**entry, "reminder": "只用于告别"}], {"embedding": "digest1"})
    assert a != cache_fingerprint([entry], {"embedding": "digest2"})


@pytest.mark.asyncio
async def test_cache_warmup_batches_and_reuses_only_verified_vectors(tmp_path):
    from scripts.benchmark_reply_router import make_experiment, read_json, write_json

    fixture = Path(__file__).parent / "fixtures/router_intent/v1"
    app = make_experiment(tmp_path, fixture)
    requests = []

    async def embed(texts):
        requests.append(list(texts))
        return [[1.0, 0.0] for _ in texts]

    app.state.reply_router.ollama.embed = embed
    path = tmp_path / "vectors.json"
    await warm_corpus(app, path, {"embedding": "digest1"}, batch_size=3)
    assert [len(r) for r in requests] == [3, 3, 3, 1]
    assert len(app.state.db.rows("SELECT * FROM polite_embeddings")) == 10
    requests.clear()
    app.state.db.execute("DELETE FROM polite_embeddings")
    await warm_corpus(app, path, {"embedding": "digest1"}, batch_size=3)
    assert requests == []
    changed = read_json(path)
    changed["fingerprint"] = "wrong"
    write_json(path, changed)
    with pytest.raises(ValueError):
        await warm_corpus(app, path, {"embedding": "digest1"}, batch_size=3)


@pytest.mark.asyncio
async def test_entire_large_corpus_experiment_is_offline_and_keeps_all_arms(tmp_path, monkeypatch):
    import scripts.benchmark_reply_router_corpus as trial
    from scripts.benchmark_reply_router import ExperimentOllama, read_json, read_rows

    source = tmp_path / "500.csv"
    source.write_text(
        HEADER
        + "".join(
            f"key-{i},greeting,问候,你好{i},仅用于问候,问候,任务,False,ai_draft,AI,False,低风险\n" for i in range(500)
        )
    )
    models = {"qwen3:0.6b": "fake-chat-digest", "qwen3-embedding:0.6b": "fake-embedding-digest"}
    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {"models": models, "thresholds": {a: {"score_threshold": 0, "margin_threshold": 0.2} for a in ["B", "C"]}}
        )
    )

    async def identity():
        return models

    async def local_post(self, path, body):
        if path == "/api/embed":
            return {"embeddings": [[1.0, 0.0] for _ in body["input"]]}
        return {"message": {"content": '{"intent":"needs_content"}' if "format" in body else "0"}}

    monkeypatch.setattr(trial, "model_identity", identity)
    monkeypatch.setattr(ExperimentOllama, "_post", local_post)
    out = tmp_path / "result"
    await trial.run(source, baseline, out)
    rows = read_rows(out / "results.jsonl")
    status = read_json(out / "status.json")
    assert len(rows) == 600 and {r["arm"] for r in rows} == {"A", "B", "C"}
    assert status["cloud_calls"] == 0 and status["production_imported"] is False
    assert status["active_entries"] == 500
    assert read_json(out / "corpus-vectors.json")["ids"] == list(range(1, 501))
