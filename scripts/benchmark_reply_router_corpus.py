"""Draft-corpus regression experiment. Never publishes or enables production entries."""

import argparse
import asyncio
import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.small_models.intent import SemanticIntentRouter
from echotrace.router.retriever import PoliteRetriever
from echotrace.util import now
from scripts.benchmark_reply_router import (
    REPO,
    SETTINGS,
    digest,
    freeze_config,
    make_experiment,
    model_identity,
    read_json,
    read_rows,
    run_arm,
    save_reference_vectors,
    score_results,
    write_json,
)

REQUIRED = {
    "seed_key",
    "scene",
    "text",
    "reminder",
    "suitable_for",
    "avoid_when",
    "enabled",
    "review_status",
    "author",
    "requires_speaker_confirmation",
    "risk_scope",
}


def strict_bool(value):
    if value not in {"True", "False", "true", "false"}:
        raise ValueError("invalid CSV boolean")
    return value.lower() == "true"


def load_draft_corpus(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not REQUIRED <= set(reader.fieldnames or []):
            raise ValueError("missing corpus columns")
        result = []
        keys = set()
        texts = set()
        for row in reader:
            if None in row or any(row.get(k) is None for k in REQUIRED):
                raise ValueError("malformed CSV row")
            if any(not row[k].strip() for k in ["seed_key", "scene", "text", "reminder"]):
                raise ValueError("empty corpus field")
            if row["seed_key"] in keys or row["text"] in texts:
                raise ValueError("duplicate corpus key/text")
            keys.add(row["seed_key"])
            texts.add(row["text"])
            confirmation = strict_bool(row["requires_speaker_confirmation"])
            result.append(
                {
                    **row,
                    "source_enabled": strict_bool(row["enabled"]),
                    "requires_speaker_confirmation": confirmation,
                    "enabled": not confirmation,
                    "experiment_only": True,
                }
            )
    return result


def cache_fingerprint(entries, model_digests):
    material = {
        "version": 1,
        "models": model_digests,
        "instruction": "none; original PoliteRetriever._corpus_text",
        "entries": [
            {"id": e["id"], "seed_key": e["seed_key"], "input": PoliteRetriever._corpus_text(e)} for e in entries
        ],
    }
    return hashlib.sha256(json.dumps(material, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


async def warm_corpus(app, path, model_digests, batch_size=12):
    """Build bounded batches once; replay verified cache into each fresh experiment DB."""
    path = Path(path)
    router = app.state.reply_router
    entries = app.state.polite_library.list_entries(enabled=True)
    fingerprint = cache_fingerprint(entries, model_digests)
    if path.exists():
        cache = read_json(path)
        if cache.get("fingerprint") != fingerprint:
            raise ValueError("corpus cache fingerprint mismatch")
        vectors = cache["vectors"]
    else:
        vectors = []
        for start in range(0, len(entries), batch_size):
            batch = entries[start : start + batch_size]
            vectors.extend(await router.ollama.embed([PoliteRetriever._corpus_text(e) for e in batch]))
            print("corpus embedding", len(vectors), "/", len(entries), flush=True)
        cache = {
            "fingerprint": fingerprint,
            "models": model_digests,
            "vectors": vectors,
            "ids": [e["id"] for e in entries],
            "instruction": "none",
            "version": 1,
        }
        write_json(path, cache)
    if len(vectors) != len(entries) or len(cache["ids"]) != len(entries) or cache["ids"] != [e["id"] for e in entries]:
        raise ValueError("invalid corpus cache shape")
    normalized = [PoliteRetriever._normalize(v) for v in vectors]
    dimensions = len(normalized[0]) if normalized else 0
    if any(len(v) != dimensions for v in normalized):
        raise ValueError("inconsistent corpus dimensions")
    with app.state.db.connect() as conn:
        for entry, vector in zip(entries, normalized):
            content = PoliteRetriever._corpus_text(entry)
            conn.execute(
                "INSERT OR REPLACE INTO polite_embeddings(entry_id,model,content_hash,dimensions,embedding,updated_at) VALUES(?,?,?,?,?,?)",
                (
                    entry["id"],
                    SETTINGS["embedding_model"],
                    hashlib.sha256(content.encode()).hexdigest(),
                    dimensions,
                    PoliteRetriever._pack(vector),
                    now(),
                ),
            )
    return cache


def regression_coverage(number):
    """Scoring-only provisional annotation, frozen before this corpus is queried."""
    if number in {5, 82, 84, 86, 88}:
        return None
    if number == 1:
        return "study_frustration"
    if number == 2:
        return "interest_share"
    if number in {3, 6, 14, 18, 22, 24, 32, 36, 41, 46}:
        return "celebrate_achievement"
    if number in {4, 70, 71, 73, 74, 75, 76, 77, 79}:
        return "respond_thanks"
    if number in {72, 78}:
        return "acknowledge_notice"
    if 50 <= number <= 59:
        return "light_fatigue"
    if 60 <= number <= 69 or number in {181, 182, 186, 191, 196}:
        return "close"
    if 80 <= number <= 89:
        return "greeting"
    if 90 <= number <= 99:
        return "agree_preference"
    if number in {188, 195, 198} or 7 <= number <= 49 or number == 100:
        return "daily_observation"
    return None


def prepare_dataset(source, dataset):
    dataset.mkdir(parents=True, exist_ok=False)
    corpus = load_draft_corpus(source)
    if len(corpus) != 500:
        raise ValueError("this experiment expects exactly500 submitted entries")
    (dataset / "source.csv").write_bytes(Path(source).read_bytes())
    write_json(dataset / "corpus.json", corpus)
    original = REPO / "tests/fixtures/router_intent/v1"
    for split in ["reference", "calibration", "blind"]:
        rows = read_rows(original / f"{split}.jsonl")
        for row in rows:
            row["legacy_corpus_supported"] = row["corpus_supported"]
            row["legacy_acceptable_seed_keys"] = row["acceptable_seed_keys"]
            scene = (
                regression_coverage(int(row["id"].split("-")[1]))
                if split == "blind" and row["gold_intent"] == "casual"
                else None
            )
            keys = [r["seed_key"] for r in corpus if r["scene"] == scene and r["enabled"]]
            row["acceptable_seed_keys"] = keys
            row["corpus_supported"] = bool(keys)
            if row["expected_action"] != "safety":
                row["expected_action"] = "local_candidate" if keys and not row.get("controls") else "advisor"
            row["annotation_reason"] = (
                "Provisional scene coverage for supplied draft corpus; human semantic review pending. Original intent and input unchanged."
            )
        (dataset / f"{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
    write_json(
        dataset / "manifest.json",
        {
            "kind": "previously_seen_regression_not_blind",
            "corpus_entries": 500,
            "experiment_enabled": sum(r["enabled"] for r in corpus),
            "speaker_confirmation_excluded": sum(r["requires_speaker_confirmation"] for r in corpus),
            "annotation_review": "pending",
            "coverage": "provisional scene-level only; acceptable keys are not an adequacy verdict",
            "source_sha256": digest(source),
            "original_dataset": str(original),
            "original_inputs_unchanged": True,
            "source_enabled_preserved": True,
            "production_imported": False,
        },
    )
    return corpus


async def run(source, baseline_frozen, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    dataset = output / "dataset"
    corpus = prepare_dataset(source, dataset)
    baseline = read_json(baseline_frozen)
    models = await model_identity()
    if models != baseline["models"]:
        raise ValueError("model digest changed from baseline")
    frozen = freeze_config(dataset, baseline["thresholds"])
    frozen.update(
        models=models,
        experiment="draft500 previously seen regression",
        extra_sources={"scripts/benchmark_reply_router_corpus.py": digest(Path(__file__))},
        baseline_config_sha256=digest(baseline_frozen),
        production_imported=False,
    )
    write_json(output / "frozen.json", frozen)
    with tempfile.TemporaryDirectory(prefix="echotrace-draft500-cache-") as temp:
        app = make_experiment(temp, dataset)
        await warm_corpus(app, output / "corpus-vectors.json", models)
        write_json(output / "corpus-setup-requests.json", app.state.reply_router.ollama.requests)
    samples = read_rows(dataset / "blind.jsonl")
    refs = read_rows(dataset / "reference.jsonl")
    results = []
    with (output / "results.jsonl").open("w", encoding="utf-8") as stream:
        for arm in ["A", "B", "C"]:
            with tempfile.TemporaryDirectory(prefix="echotrace-draft500-" + arm + "-") as temp:
                app = make_experiment(temp, dataset)
                await warm_corpus(app, output / "corpus-vectors.json", models)
                config = (
                    {}
                    if arm == "A"
                    else {
                        "semantic": SemanticIntentRouter(
                            app.state.reply_router.ollama, refs, baseline["thresholds"][arm]
                        )
                    }
                )
                for index, sample in enumerate(samples, 1):
                    result = await run_arm(arm, sample, app, config)
                    results.append(result)
                    stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                    stream.flush()
                    print(arm, index, "/200", result["route"], result["reason"], flush=True)
                if arm != "A":
                    save_reference_vectors(
                        output / f"reference-vectors-{arm}.json",
                        config["semantic"],
                        digest(dataset / "reference.jsonl"),
                    )
    metrics = score_results(samples, results)
    # Keep the original90-sample supported subset for a controlled corpus-only comparison.
    legacy = [{**s, "corpus_supported": s["legacy_corpus_supported"]} for s in samples]
    write_json(output / "metrics.json", metrics)
    write_json(output / "legacy-denominator-metrics.json", score_results(legacy, results))
    write_json(
        output / "reviews.json",
        [
            {
                "key": r["arm"] + ":" + r["id"],
                "input": next(s for s in samples if s["id"] == r["id"]),
                "output": r["text"],
                "selected_seed_key": r["selected_seed_key"],
                "verdict": "pending",
                "reviewer": "",
                "reason": "",
            }
            for r in results
            if r["route"] == "fast"
        ],
    )
    write_json(
        output / "status.json",
        {
            "completed": True,
            "experiment": "previously seen regression with supplied AI draft corpus",
            "corpus_entries": len(corpus),
            "active_entries": sum(entry["enabled"] for entry in corpus),
            "speaker_confirmation_excluded": sum(entry["requires_speaker_confirmation"] for entry in corpus),
            "human_review": "pending",
            "cloud_calls": sum(r["cloud_calls"] for r in results),
            "production_imported": False,
            "corpus_setup_requests": len(read_json(output / "corpus-setup-requests.json")),
            "sample_requests_exclude_corpus_setup": True,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument(
        "--baseline-frozen",
        type=Path,
        default=REPO / "docs/verification/router-intent/2026-12-02-repeat-v1/frozen.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.corpus, args.baseline_frozen, args.output))


if __name__ == "__main__":
    main()
