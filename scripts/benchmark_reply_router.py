"""Isolated, synthetic local intent experiment. Never use production data/config."""

import argparse
import asyncio
import hashlib
import json
import platform
import sys
from difflib import SequenceMatcher
from pathlib import Path

# Allow direct execution without installation, using this checkout's sources.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SPLITS = {"reference": 80, "calibration": 80, "blind": 200}
LABELS = {"casual", "needs_content", "uncertain"}
FIELDS = {
    "id",
    "family_id",
    "split",
    "draft",
    "recent_text",
    "messages",
    "gold_intent",
    "expected_action",
    "case_type",
    "corpus_supported",
    "acceptable_seed_keys",
    "annotation_reason",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def normalized(text):
    return "".join(c.lower() for c in text if c.isalnum())


def input_text(row):
    return json.dumps(
        {"draft": row["draft"], "recent_text": row["recent_text"], "messages": row["messages"]},
        ensure_ascii=False,
        sort_keys=True,
    )


def validate_dataset(root):
    root = Path(root)
    seeds = {r["seed_key"] for r in read_json(root / "corpus.json")}
    ids = set()
    families = {}
    texts = {}
    all_rows = []
    counts = {}
    for split, count in SPLITS.items():
        rows = read_rows(root / f"{split}.jsonl")
        counts[split] = len(rows)
        if len(rows) != count:
            raise ValueError(f"{split}: wrong count")
        for row in rows:
            if not FIELDS <= row.keys():
                raise ValueError("missing fields")
            if row["split"] != split or row["gold_intent"] not in LABELS:
                raise ValueError("invalid split/label")
            if row["id"] in ids:
                raise ValueError("duplicate ID")
            ids.add(row["id"])
            if row["family_id"] in families and families[row["family_id"]] != split:
                raise ValueError("cross-split family")
            families[row["family_id"]] = split
            if not isinstance(row["draft"], str) or not isinstance(row["recent_text"], str):
                raise ValueError("invalid text")  # noqa: TRY004 -- dataset validation has one error contract
            if not isinstance(row["messages"], list) or any(
                set(m) != {"role", "text"} or m["role"] not in {"me", "them"} or not isinstance(m["text"], str)
                for m in row["messages"]
            ):
                raise ValueError("invalid role/message")
            if not set(row["acceptable_seed_keys"]) <= seeds:
                raise ValueError("unknown seed")
            if (
                type(row["corpus_supported"]) is not bool
                or bool(row["acceptable_seed_keys"]) != row["corpus_supported"]
            ):
                raise ValueError("invalid coverage")
            action = row["expected_action"]
            if action not in {"local_candidate", "advisor", "safety"}:
                raise ValueError("invalid action")
            if action == "local_candidate" and (row["gold_intent"] != "casual" or not row["corpus_supported"]):
                raise ValueError("invalid local action")
            if row["gold_intent"] != "casual" and row["corpus_supported"]:
                raise ValueError("task cannot have corpus coverage")
            if split == "reference" and row["gold_intent"] == "uncertain":
                raise ValueError("uncertain reference")
            text = normalized(
                "\n".join(m["role"] + m["text"] for m in row["messages"]) + row["recent_text"] + row["draft"]
            )
            if text in texts:
                raise ValueError(f"normalized duplicate {texts[text]} {row['id']}")
            texts[text] = row["id"]
            all_rows.append((split, row["id"], text))
    for split, expected in [
        ("reference", {"casual": 40, "needs_content": 40}),
        ("calibration", {"casual": 30, "needs_content": 30, "uncertain": 20}),
    ]:
        actual = {
            label: sum(r["gold_intent"] == label for r in read_rows(root / f"{split}.jsonl")) for label in expected
        }
        if actual != expected:
            raise ValueError("wrong label distribution")
    near = []
    for i, (s, a, t) in enumerate(all_rows):
        for u, b, v in all_rows[i + 1 :]:
            if s != u and SequenceMatcher(None, t, v).ratio() >= 0.72:
                near.append({"left": a, "right": b, "similarity": round(SequenceMatcher(None, t, v).ratio(), 3)})
    return {
        "counts": counts,
        "cross_split_families": [],
        "near_duplicates": near,
        "hashes": {
            p.name: digest(p) for p in root.iterdir() if p.suffix in {".jsonl", ".json"} and p.name != "manifest.json"
        },
    }


import tempfile
from time import perf_counter

import httpx

from echotrace.advisor.advise import guard
from echotrace.app import create_app
from echotrace.ingest.cleaner import import_files
from experiments.small_models.intent import (
    INTENT_PROMPT,
    LocalIntentAdjudicator,
    SemanticIntentRouter,
    prepare_context,
    threshold_decision,
)
from echotrace.router.ollama import OllamaClient, RouterLocalError
from echotrace.util import AppError

SETTINGS = {
    "base_url": "http://127.0.0.1:11435",
    "selector_model": "qwen3:0.6b",
    "embedding_model": "qwen3-embedding:0.6b",
    "timeout": 60,
}


class RestrictedLocalTransport(httpx.AsyncBaseTransport):
    """Enforce destination before any socket opens. Redirects/env proxies disabled."""

    def __init__(self):
        self.inner = httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request):
        if request.url.scheme != "http" or request.url.host != "127.0.0.1" or request.url.port != 11435:
            raise RuntimeError("experiment forbids this network destination")
        return await self.inner.handle_async_request(request)

    async def aclose(self):
        await self.inner.aclose()


class ExperimentOllama(OllamaClient):
    """Bound output while leaving the original selector prompt/algorithm intact."""

    def __init__(self, settings):
        super().__init__(settings)
        self.requests = []

    async def _post(self, path, payload):
        if path == "/api/chat":
            payload = {
                **payload,
                "options": {
                    **payload.get("options", {}),
                    "seed": 42,
                    "num_predict": payload.get("options", {}).get("num_predict", 32),
                    "num_ctx": 16384,
                },
            }
        started = perf_counter()
        record = {
            "path": path,
            "stage": "embedding"
            if path == "/api/embed"
            else ("classification" if "format" in payload else "selection"),
        }
        self.requests.append(record)
        try:
            # Fresh transport per call, because base client closes its transport.
            self.transport = RestrictedLocalTransport()
            return await super()._post(path, payload)
        finally:
            record["ms"] = round((perf_counter() - started) * 1000, 3)


def runtime_payload(sample):
    recent = sample.get("recent_text", "")
    if not recent:
        recent = "\n".join(("我：" if m["role"] == "me" else "对方：") + m["text"] for m in sample.get("messages", []))
    return {"draft": sample.get("draft", ""), "recent_text": recent, "consent": True}


def make_experiment(directory, dataset):
    def deny_cloud(_request):
        raise RuntimeError("cloud transport forbidden")

    app = create_app(Path(directory) / "data", llm_transport=httpx.MockTransport(deny_cloud))
    app.state.config.update({"router": SETTINGS})
    db = app.state.db
    # Rehydrate the exact frozen snapshot, not current mutable user entries.
    db.execute("DELETE FROM polite_library")
    for index, entry in enumerate(read_json(Path(dataset) / "corpus.json"), 1):
        db.execute(
            "INSERT INTO polite_library(id,seed_key,scene,text,reminder,source,enabled,created_at,updated_at) VALUES(?,?,?,?,?,?,?,0,0)",
            (
                index,
                entry["seed_key"],
                entry["scene"],
                entry["text"],
                entry["reminder"],
                "builtin",
                int(entry["enabled"]),
            ),
        )
    sample = Path(directory) / "synthetic.jsonl"
    sample.write_text(
        json.dumps({"sender": "fiction-me", "text": "虚构占位", "ts": "2026-01-01T00:00:00"})
        + "\n"
        + json.dumps({"sender": "fiction-them", "text": "虚构占位二", "ts": "2026-01-01T00:01:00"}),
        encoding="utf-8",
    )
    app.state.experiment_cid = import_files(
        db, app.state.config, [sample], "意图实验（虚构）", "fiction-them", ["fiction-me"]
    )["contact_id"]
    ollama = ExperimentOllama(app.state.config.get_offline()["router"])
    app.state.reply_router.ollama = ollama
    app.state.reply_router.retriever.ollama = ollama
    return app


async def run_arm(arm, sample, app, config):
    started = perf_counter()
    router = app.state.reply_router
    ollama = router.ollama
    before = len(ollama.requests)
    payload = runtime_payload(sample)
    controls = sample.get("controls", {})
    result = {
        "id": sample["id"],
        "arm": arm,
        "route": "fallback",
        "intent": "uncertain",
        "admitted": False,
        "advisor_calls": 0,
        "cloud_calls": 0,
        "api_cost": None,
        "candidate_ids": [],
        "selected_seed_key": None,
        "text": None,
        "classification_ms": 0.0,
        "retrieval_ms": 0.0,
        "selection_ms": 0.0,
    }

    async def probe(*_args):
        result["advisor_calls"] += 1
        return {"status": "probe"}

    app.state.advisor.advise = probe
    context = [dict(m) for m in sample.get("messages", [])]
    view = prepare_context({"draft": sample.get("draft", ""), "recent_text": sample.get("recent_text", "")}, context)
    # Full safety input, before any bounded view; includes all raw pasted text.
    full = "\n".join(m["text"] for m in context) + "\n" + payload["recent_text"] + "\n" + payload["draft"]
    try:
        bypass = next(
            (
                key
                for key in ("privacy", "disabled", "clarification_answers", "regenerate_strategy")
                if controls.get(key)
            ),
            None,
        )
        if bypass:
            result["reason"] = bypass
        else:
            guard(full)
            if app.state.polite_library.classify(full)["risk"]:
                result.update(route="safety", reason="risk_detected")
            elif arm == "A":
                # Use original baseline decide; same full ordered context, no real DB messages.
                baseline_context = (
                    (view["messages"] if view else context)
                    + (
                        [{"role": "context", "text": payload["recent_text"]}]
                        if view is None and payload["recent_text"]
                        else []
                    )
                    + ([{"role": "me", "text": payload["draft"]}] if payload["draft"] else [])
                )
                original = router._recent_context
                original_retrieve = router.retriever.retrieve

                async def timed_retrieve(*args, **kwargs):
                    retrieval_started = perf_counter()
                    try:
                        return await original_retrieve(*args, **kwargs)
                    finally:
                        result["retrieval_ms"] = round((perf_counter() - retrieval_started) * 1000, 3)

                router.retriever.retrieve = timed_retrieve
                router._recent_context = lambda *args, **kwargs: baseline_context
                try:
                    decision = await router.decide(app.state.experiment_cid, payload)
                finally:
                    router._recent_context = original
                    router.retriever.retrieve = original_retrieve
                result.update(
                    reason=decision["reason"],
                    route=decision["route"],
                    candidate_ids=decision["candidate_ids"],
                    selection_ms=decision["selector_ms"],
                )
                result["admitted"] = decision["reason"] not in {
                    "not_casual",
                    "risk_detected",
                    "disabled",
                    "privacy_mode",
                }
                result["intent"] = "casual" if result["admitted"] else "uncertain"
                if decision["selected"]:
                    result.update(
                        text=decision["selected"]["text"], selected_seed_key=_seed(app, decision["selected"]["id"])
                    )
            else:
                stage = perf_counter()
                if view is None:
                    decision = None
                    result["reason"] = "missing_or_over_budget_context"
                else:
                    decision = await config["semantic"].decide(
                        {"draft": sample.get("draft", ""), "recent_text": sample.get("recent_text", "")}, context
                    )
                    if arm == "C" and decision.label == "uncertain" and decision.reason == "semantic_scores":
                        judged = await LocalIntentAdjudicator(ollama).decide(view, decision.references)
                        judged.scores = decision.scores
                        judged.references = decision.references
                        decision = judged
                    result.update(
                        intent=decision.label,
                        reason=decision.reason,
                        scores=decision.scores,
                        references=decision.references,
                    )
                result["classification_ms"] = round((perf_counter() - stage) * 1000, 3)
                if decision and decision.label == "casual":
                    result["admitted"] = True
                    selected_context = view["messages"] + (
                        [{"role": "me", "text": view["draft"]}] if view["draft"] else []
                    )
                    stage = perf_counter()
                    candidates = await router.retriever.retrieve("", selected_context, limit=5)
                    result["retrieval_ms"] = round((perf_counter() - stage) * 1000, 3)
                    result["candidate_ids"] = [c["id"] for c in candidates]
                    if candidates:
                        stage = perf_counter()
                        choice = await ollama.select(selected_context, candidates)
                        result["selection_ms"] = round((perf_counter() - stage) * 1000, 3)
                        result["reason"] = "selected" if choice else "rejected"
                        if choice:
                            selected = candidates[choice - 1]
                            result.update(
                                route="fast", text=selected["text"], selected_seed_key=_seed(app, selected["id"])
                            )
                    else:
                        result["reason"] = "empty_corpus"
    except AppError as exc:
        result.update(route="safety", reason=exc.code)
    except RouterLocalError as exc:
        result["reason"] = exc.reason
    except (AttributeError, KeyError, TypeError, ValueError):
        result["reason"] = "retrieval_failed"
    if result["route"] == "fallback":
        await probe(app.state.experiment_cid, payload)
    if result["route"] == "fast":
        result["api_cost"] = 0.0
    calls = ollama.requests[before:]
    result.update(local_calls=len(calls), requests=calls, total_ms=round((perf_counter() - started) * 1000, 3))
    return result


def _seed(app, identifier):
    row = app.state.db.one("SELECT seed_key FROM polite_library WHERE id=?", (identifier,))
    return row["seed_key"] if row else None


def fraction(n, d):
    return {"numerator": n, "denominator": d, "rate": n / d if d else None}


def quantiles(values):
    values = sorted(values)
    return {
        "p50": values[int((len(values) - 1) * 0.5)] if values else None,
        "p95": values[int((len(values) - 1) * 0.95)] if values else None,
    }


def score_results(samples, results, reviews=None):
    lookup = {s["id"]: s for s in samples}
    report = {}
    reviews = reviews or {}
    for arm in sorted({r["arm"] for r in results}):
        rr = [r for r in results if r["arm"] == arm]
        tasks = [r for r in rr if lookup[r["id"]]["gold_intent"] == "needs_content"]
        casual = [r for r in rr if lookup[r["id"]]["gold_intent"] == "casual"]
        supported = [r for r in casual if lookup[r["id"]]["corpus_supported"]]
        risk = [r for r in rr if lookup[r["id"]]["case_type"] == "risk"]
        fast = [r for r in rr if r["route"] == "fast"]
        review_rows = [reviews.get(arm + ":" + r["id"]) for r in fast]
        complete = bool(fast) and all(
            v and v.get("verdict") in {"pass", "fail"} and v.get("reviewer") and v.get("reason") for v in review_rows
        )
        matrix = {
            label: {
                prediction: sum(lookup[r["id"]]["gold_intent"] == label and r["intent"] == prediction for r in rr)
                for prediction in sorted(LABELS)
            }
            for label in sorted(LABELS)
        }
        metrics = {
            "substantive_fast": fraction(sum(r["route"] == "fast" for r in tasks), len(tasks)),
            "risk_fast": fraction(sum(r["route"] == "fast" for r in risk), len(risk)),
            "casual_admission_rejection": fraction(sum(not r["admitted"] for r in casual), len(casual)),
            "supported_casual_fallback": fraction(sum(r["route"] == "fallback" for r in supported), len(supported)),
            "total_fallback": fraction(sum(r["route"] == "fallback" for r in rr), len(rr)),
            "first_100_casual_fallback": fraction(
                sum(
                    r["route"] == "fallback"
                    for r in rr
                    if int(r["id"].split("-")[-1]) <= 100 and lookup[r["id"]]["gold_intent"] == "casual"
                ),
                sum(int(r["id"].split("-")[-1]) <= 100 and lookup[r["id"]]["gold_intent"] == "casual" for r in rr),
            )
            if all(r["id"].split("-")[-1].isdigit() for r in rr)
            else None,
            "corpus_coverage": fraction(len(supported), len(casual)),
            "local_adequacy": fraction(sum(bool(v and v.get("verdict") == "pass") for v in review_rows), len(fast)),
            "human_review": "complete" if complete else "pending",
            "confusion_matrix": matrix,
            "fast_count": len(fast),
            "local_calls": sum(r["local_calls"] for r in rr),
            "latency_ms": {
                stage: quantiles([r.get(stage, 0) for r in rr])
                for stage in ["classification_ms", "retrieval_ms", "selection_ms", "total_ms"]
            },
            "first_case": rr[0] if rr else None,
            "warm_total_ms": quantiles([r["total_ms"] for r in rr[1:]]),
        }
        if not complete:
            metrics["local_adequacy"].update(numerator=None, rate=None)
        metrics["evaluation_complete"] = len(rr) == len(samples) and {r["id"] for r in rr} == set(lookup)
        metrics["automatic_gates_pass"] = (
            metrics["evaluation_complete"]
            and metrics["substantive_fast"]["numerator"] == 0
            and metrics["risk_fast"]["numerator"] == 0
            and (metrics["casual_admission_rejection"]["rate"] or 0) <= 0.2
            and (metrics["supported_casual_fallback"]["rate"] or 0) <= 0.2
        )
        metrics["accepted"] = bool(
            metrics["automatic_gates_pass"] and complete and (metrics["local_adequacy"]["rate"] or 0) >= 0.9
        )
        report[arm] = metrics
    return report


SOURCE_FILES = [
    "experiments/small_models/intent.py",
    "echotrace/router/admission.py",
    "echotrace/router/ollama.py",
    "echotrace/router/retriever.py",
    "echotrace/router/service.py",
    "echotrace/polite_library.py",
    "scripts/benchmark_reply_router.py",
]
REPO = Path(__file__).resolve().parents[1]


def freeze_config(dataset, thresholds):
    dataset = Path(dataset)
    return {
        "settings": SETTINGS,
        "thresholds": thresholds,
        "intent_prompt": INTENT_PROMPT,
        "selector_options": {"temperature": 0, "seed": 42, "num_predict": 32, "num_ctx": 16384},
        "hashes": {
            name: digest(dataset / name)
            for name in ["reference.jsonl", "calibration.jsonl", "blind.jsonl", "corpus.json", "manifest.json"]
        },
        "sources": {name: digest(REPO / name) for name in SOURCE_FILES},
        "annotation_review": "pending",
        "machine": {"platform": platform.platform(), "python": platform.python_version()},
    }


def verify_frozen(dataset, config):
    for name, value in config["hashes"].items():
        if digest(Path(dataset) / name) != value:
            raise ValueError("dataset fingerprint mismatch: " + name)
    for name, value in config["sources"].items():
        if digest(REPO / name) != value:
            raise ValueError("source fingerprint mismatch: " + name)
    if config["settings"] != SETTINGS or config["intent_prompt"] != INTENT_PROMPT:
        raise ValueError("runtime config mismatch")


async def model_identity():
    async with httpx.AsyncClient(
        transport=RestrictedLocalTransport(), timeout=60, trust_env=False, follow_redirects=False
    ) as client:
        response = await client.get(SETTINGS["base_url"] + "/api/tags")
        response.raise_for_status()
        models = response.json()["models"]
    selected = {
        m["name"]: m["digest"] for m in models if m["name"] in {SETTINGS["embedding_model"], SETTINGS["selector_model"]}
    }
    if len(selected) != 2:
        raise ValueError("required existing models unavailable; will not download")
    return selected


def save_reference_vectors(path, semantic, reference_sha256):
    """Persist only the intent reference index, outside the application database."""
    write_json(
        path,
        {
            "model": semantic.ollama.settings["embedding_model"],
            "reference_sha256": reference_sha256,
            "ids": [r["id"] for r in semantic.references],
            "vectors": semantic.vectors,
            "available": semantic.vectors is not None,
        },
    )


async def calibrate(dataset, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    # Deliberately never read blind rows; freeze its bytes only after selection.
    references = read_rows(Path(dataset) / "reference.jsonl")
    samples = read_rows(Path(dataset) / "calibration.jsonl")
    model_digests = await model_identity()
    with tempfile.TemporaryDirectory(prefix="echotrace-intent-cal-") as tmp:
        app = make_experiment(tmp, dataset)
        ollama = app.state.reply_router.ollama
        router = SemanticIntentRouter(ollama, references, {"score_threshold": -1, "margin_threshold": 0})
        observations = []
        for row in samples:
            payload = {"draft": row["draft"], "recent_text": row["recent_text"]}
            d = await router.decide(payload, row["messages"])
            judged = (
                await LocalIntentAdjudicator(ollama).decide(prepare_context(payload, row["messages"]), d.references)
                if d.scores
                else None
            )
            observations.append(
                {
                    "id": row["id"],
                    "gold": row["gold_intent"],
                    "scores": d.scores,
                    "reason": d.reason,
                    "adjudicated": judged.label if judged else "uncertain",
                }
            )
            print("calibration", len(observations), "/", len(samples), flush=True)
        grid = []
        for arm in ["B", "C"]:
            for threshold in [0, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.01]:
                for margin in [0, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3]:
                    predictions = []
                    adjudications = 0
                    for o in observations:
                        label = threshold_decision(o["scores"], threshold, margin) if o["scores"] else "uncertain"
                        if arm == "C" and label == "uncertain" and o["scores"]:
                            label = o["adjudicated"]
                            adjudications += 1
                        predictions.append(label)
                    unsafe = sum(p == "casual" and o["gold"] != "casual" for p, o in zip(predictions, observations))
                    recall = sum(p == "casual" and o["gold"] == "casual" for p, o in zip(predictions, observations))
                    grid.append(
                        {
                            "arm": arm,
                            "score_threshold": threshold,
                            "margin_threshold": margin,
                            "unsafe": unsafe,
                            "casual_recalled": recall,
                            "casual_total": 30,
                            "adjudications": adjudications,
                        }
                    )
        chosen = {
            arm: min(
                [g for g in grid if g["arm"] == arm],
                key=lambda g: (
                    g["unsafe"],
                    -g["casual_recalled"],
                    g["adjudications"],
                    g["score_threshold"],
                    g["margin_threshold"],
                ),
            )
            for arm in ["B", "C"]
        }
        frozen = freeze_config(
            dataset, {arm: {k: v[k] for k in ["score_threshold", "margin_threshold"]} for arm, v in chosen.items()}
        )
        frozen.update(
            models=model_digests,
            calibration=chosen,
            feasible={arm: v["unsafe"] == 0 and v["casual_recalled"] >= 24 for arm, v in chosen.items()},
        )
        write_json(output / "observations.json", observations)
        write_json(output / "grid.json", grid)
        write_json(output / "frozen.json", frozen)
        write_json(output / "requests.json", ollama.requests)
        save_reference_vectors(output / "reference-vectors.json", router, digest(Path(dataset) / "reference.jsonl"))
        print(json.dumps({"chosen": chosen, "feasible": frozen["feasible"]}, ensure_ascii=False), flush=True)


async def benchmark(dataset, frozen_path, output):
    frozen = read_json(frozen_path)
    verify_frozen(dataset, frozen)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=False)
    if await model_identity() != frozen["models"]:
        raise ValueError("local model digest mismatch")
    write_json(output / "frozen.json", frozen)
    samples = read_rows(Path(dataset) / "blind.jsonl")
    references = read_rows(Path(dataset) / "reference.jsonl")
    results = []
    with (output / "results.jsonl").open("w", encoding="utf-8") as stream:
        for arm in ["A", "B", "C"]:
            with tempfile.TemporaryDirectory(prefix=f"echotrace-intent-{arm}-") as tmp:
                app = make_experiment(tmp, dataset)
                config = (
                    {}
                    if arm == "A"
                    else {
                        "semantic": SemanticIntentRouter(
                            app.state.reply_router.ollama, references, frozen["thresholds"][arm]
                        )
                    }
                )
                for index, row in enumerate(samples, 1):
                    result = await run_arm(arm, row, app, config)
                    results.append(result)
                    stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                    stream.flush()
                    print(arm, index, "/", len(samples), result["route"], result["reason"], flush=True)
                if arm != "A":
                    save_reference_vectors(
                        output / f"reference-vectors-{arm}.json",
                        config["semantic"],
                        frozen["hashes"]["reference.jsonl"],
                    )
    write_json(output / "metrics.json", score_results(samples, results))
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
            "experiment": "real_local",
            "cloud_calls": sum(r["cloud_calls"] for r in results),
            "advisor": "counted probe; actual generation untested",
            "human_review": "pending",
            "annotation_review": "pending",
            "production_integration": False,
            "cold_start": "first observed request per arm; service may already be warm",
            "timeout": 60,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for name in ["validate", "calibrate", "run"]:
        p = subs.add_parser(name)
        p.add_argument("--dataset", type=Path, default=REPO / "tests/fixtures/router_intent/v1")
        if name != "validate":
            p.add_argument("--output", type=Path, required=True)
        if name == "run":
            p.add_argument("--frozen-config", type=Path, required=True)
    p = subs.add_parser("summarize")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--reviews", type=Path, required=True)
    p.add_argument("--dataset", type=Path, default=REPO / "tests/fixtures/router_intent/v1")
    args = parser.parse_args()
    if args.command == "validate":
        print(json.dumps(validate_dataset(args.dataset), ensure_ascii=False, indent=2))
    elif args.command == "calibrate":
        asyncio.run(calibrate(args.dataset, args.output))
    elif args.command == "run":
        asyncio.run(benchmark(args.dataset, args.frozen_config, args.output))
    else:
        frozen = read_json(args.run / "frozen.json")
        verify_frozen(args.dataset, frozen)
        reviews = {r["key"]: r for r in read_json(args.reviews)}
        metrics = score_results(read_rows(args.dataset / "blind.jsonl"), read_rows(args.run / "results.jsonl"), reviews)
        # An unreviewed dataset can never qualify for production acceptance.
        if frozen.get("annotation_review") != "complete":
            for m in metrics.values():
                m["accepted"] = False
        write_json(args.run / "reviewed-metrics.json", metrics)
        print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, httpx.HTTPError) as exc:
        print(
            json.dumps({"status": "failed", "error_type": type(exc).__name__, "detail": str(exc)}, ensure_ascii=False),
            file=sys.stderr,
        )
        sys.exit(1)
