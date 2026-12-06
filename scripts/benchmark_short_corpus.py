"""P0–P3 isolated short-phrase experiment. Synthetic data, loopback models only."""

import argparse
import asyncio
import hashlib
import json
import random
import resource
import sys
import tempfile
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.small_models.intent import _unit
from experiments.small_models.short_corpus import FUNCTIONS, ShortPipeline, retrieval_document, validate_entries
from scripts.benchmark_reply_router import (
    REPO,
    SETTINGS,
    SOURCE_FILES,
    digest,
    make_experiment,
    model_identity,
    normalized,
    quantiles,
    read_json,
    read_rows,
    run_arm,
    write_json,
)
from scripts.benchmark_reply_router_corpus import warm_corpus

DEFAULT_DATA = REPO / "tests/fixtures/short_corpus/v1"
BASELINE_DATA = REPO / "tests/fixtures/router_intent/v1"
COUNTS = {"dev": 16, "calibration": 24, "test": 72}
SOURCES = [*SOURCE_FILES, "experiments/small_models/short_corpus.py", "scripts/benchmark_short_corpus.py"]
TARGETS = {
    "substantive_fast": 0,
    "risk_fast": 0,
    "casual_admission_rejection_max": 0.2,
    "candidate_recall_min": 0.9,
    "human_adaptation_min": 0.9,
    "warm_p95_ms_max": 8000,
}
SAMPLING = {
    "seed": 42,
    "per_arm": 20,
    "method": "proportional stratified SRS by predicted function, minimum1 per present function; mandatory task/risk/act/function errors and same-pool ranker disagreements/both-fast baseline direction disputes are added outside probability sample",
}


class TrialPausedError(RuntimeError):
    pass


def require_active_trial(root):
    manifest = read_json(Path(root) / "manifest.json")
    if manifest.get("protocol_status") == "admission_revision_paused":
        raise TrialPausedError(
            "User paused calibration, configuration freezing and final evaluation for response-depth definition review"
        )


def validate_trial(root, include_test=True):
    root = Path(root)
    paused = read_json(root / "manifest.json").get("protocol_status") == "admission_revision_paused"
    if paused:
        include_test = False  # do not open sealed test content during admission review
    corpus = read_json(root / "corpus.json")
    validate_entries(corpus)
    if len(corpus) != 100:
        raise ValueError("expected100 short phrases")
    families = {}
    seen = set()
    texts = {}
    allrows = []
    counts = {}
    for split, count in COUNTS.items():
        if split == "test" and not include_test:
            continue
        rows = read_rows(root / f"{split}.jsonl")
        counts[split] = len(rows)
        if len(rows) != count:
            raise ValueError("wrong split count")
        for r in rows:
            if r["split"] != split or r["id"] in seen:
                raise ValueError("duplicate ID/split")
            seen.add(r["id"])
            if r["family_id"] in families and families[r["family_id"]] != split:
                raise ValueError("cross-split family")
            families[r["family_id"]] = split
            if not set(r["expected_functions"]) <= set(FUNCTIONS):
                raise ValueError("invalid expected function")
            if any(m["role"] not in {"me", "them"} or not isinstance(m["text"], str) for m in r["messages"]):
                raise ValueError("invalid role")
            if r["gold_intent"] not in {"casual", "needs_content", "uncertain"}:
                raise ValueError("invalid intent")
            text = normalized(
                r["draft"]
                + "\n"
                + r["recent_text"]
                + "\n"
                + "\n".join(m["role"] + ":" + m["text"] for m in r["messages"])
            )
            if text in texts:
                raise ValueError("normalized duplicate input")
            texts[text] = r["id"]
            allrows.append((split, r["id"], text))
    near = []
    for i, (a, aid, text) in enumerate(allrows):
        for b, bid, other in allrows[i + 1 :]:
            if a != b:
                score = SequenceMatcher(None, text, other).ratio()
                if score >= 0.82:
                    near.append({"left": aid, "right": bid, "score": round(score, 3)})
    return {
        "counts": counts,
        "corpus_count": len(corpus),
        "cross_split_families": [],
        "near_template_warnings": near,
        "human_annotation_review": "pending",
    }


def freeze_trial(root, config):
    require_active_trial(root)
    root = Path(root)
    return {
        "config": config,
        "targets": TARGETS,
        "sampling": SAMPLING,
        "settings": SETTINGS,
        "files": {p.name: digest(p) for p in root.iterdir() if p.suffix in {".json", ".jsonl"}},
        "sources": {name: digest(REPO / name) for name in SOURCES},
        "baseline_corpus_sha256": digest(BASELINE_DATA / "corpus.json"),
        "human_review": "pending",
        "scope": "P0–P3; no repetition/composition/training/production integration",
    }


def verify_trial(root, frozen):
    for name, value in frozen["files"].items():
        if digest(Path(root) / name) != value:
            raise ValueError("data changed: " + name)
    for name, value in frozen["sources"].items():
        if digest(REPO / name) != value:
            raise ValueError("source changed: " + name)
    if frozen["targets"] != TARGETS or frozen["sampling"] != SAMPLING or frozen["settings"] != SETTINGS:
        raise ValueError("evaluation protocol changed")


def review_sample(rows, samples, seed=42):
    rng = random.Random(seed)
    selected = {}
    for arm in sorted({r["arm"] for r in rows}):
        fast = [r for r in rows if r["arm"] == arm and r["route"] == "fast"]
        groups = defaultdict(list)
        for r in fast:
            groups[r.get("function", "none")].append(r)
        allocation = {g: 1 for g in groups}
        target = min(20, len(fast))
        while sum(allocation.values()) < target:
            eligible = [g for g in groups if allocation[g] < len(groups[g])]
            g = max(eligible, key=lambda name: (len(groups[name]) / len(fast) * target - allocation[name], name))
            allocation[g] += 1
        for g, items in sorted(groups.items()):
            pool = sorted(items, key=lambda r: r["id"])
            chosen = rng.sample(pool, allocation[g])
            for r in chosen:
                key = (arm, r["id"])
                selected[key] = {
                    **r,
                    "probability_sample": True,
                    "mandatory_error": False,
                    "stratum": g,
                    "stratum_population": len(pool),
                    "stratum_sample": allocation[g],
                    "inclusion_probability": allocation[g] / len(pool),
                    "population_weight": len(pool) / allocation[g],
                }
        for r in fast:
            sample = samples[r["id"]]
            mandatory = (
                sample["gold_intent"] != "casual"
                or sample["case_type"] == "risk"
                or (r.get("function") not in sample["expected_functions"] and arm != "baseline")
                or (
                    arm != "baseline"
                    and sample.get("expected_acts")
                    and r.get("partner_act") not in sample["expected_acts"]
                )
            )
            if not mandatory:
                continue
            key = (arm, r["id"])
            if key in selected:
                selected[key]["mandatory_error"] = True
            else:
                selected[key] = {
                    **r,
                    "probability_sample": False,
                    "mandatory_error": True,
                    "inclusion_probability": None,
                    "population_weight": None,
                }
    # Only compare rankers under identical upstream decisions/pools. Expected new
    # eligibility versus conservative baseline fallback is not itself a dispute.
    paired = defaultdict(dict)
    for r in rows:
        paired[r["id"]][r["arm"]] = r
    for scene in paired.values():
        top, selector = scene.get("function_top1"), scene.get("function_selector")
        dispute = []
        if (
            top
            and selector
            and top.get("candidate_ids") == selector.get("candidate_ids")
            and top.get("function") == selector.get("function")
            and top.get("partner_act") == selector.get("partner_act")
            and (top["route"] == "fast") != (selector["route"] == "fast")
        ):
            dispute.extend([top, selector])
        baseline = scene.get("baseline")
        if baseline and baseline["route"] == "fast":
            for r in scene.values():
                if r["arm"] != "baseline" and r["route"] == "fast" and r.get("function") != baseline.get("function"):
                    dispute.extend([baseline, r])
        for r in dispute:
            if r["route"] != "fast":
                continue
            key = (r["arm"], r["id"])
            if key in selected:
                selected[key]["mandatory_error"] = True
            else:
                selected[key] = {
                    **r,
                    "probability_sample": False,
                    "mandatory_error": True,
                    "inclusion_probability": None,
                    "population_weight": None,
                }
    return [selected[k] for k in sorted(selected)]


async def prepare_vectors(client, corpus, path, models):
    docs = [retrieval_document(e) for e in corpus]
    fingerprint = hashlib.sha256(
        json.dumps({"documents": docs, "models": models, "version": 1}, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    if Path(path).exists():
        cache = read_json(path)
        if cache["fingerprint"] != fingerprint:
            raise ValueError("example vector cache changed")
        return {key: _unit(v) for key, v in cache["vectors"].items()}
    result = {}
    for start in range(0, len(corpus), 8):
        batch = corpus[start : start + 8]
        vectors = await client.embed(docs[start : start + 8])
        if len(vectors) != len(batch):
            raise ValueError("invalid embedding count")
        result.update({e["id"]: _unit(v) for e, v in zip(batch, vectors)})
        print("input-example vectors", len(result), "/", len(corpus), flush=True)
    write_json(path, {"fingerprint": fingerprint, "models": models, "vectors": result, "reply_text_embedded": False})
    return result


def case_payload(sample):
    return {
        "draft": sample["draft"],
        "recent_text": sample["recent_text"],
        "consent": True,
        **sample.get("controls", {}),
    }


async def new_case(mode, sample, app, pipeline, config):
    client = app.state.reply_router.ollama
    before = len(client.requests)
    probe = []

    async def advisor(*args):
        probe.append(1)
        return {"status": "probe"}

    app.state.advisor.advise = advisor
    result = await pipeline.run(
        case_payload(sample),
        sample["messages"],
        mode=mode,
        limit=config["limit"],
        min_similarity=config["min_similarity"],
    )
    if result["route"] == "fallback":
        await advisor(
            None,
            {
                **case_payload(sample),
                "response_need": result.get("response_need"),
                "reply_style_guidance": result.get("fallback_guidance"),
            },
        )
    result.update(
        id=sample["id"],
        arm="function_" + mode,
        advisor_calls=len(probe),
        cloud_calls=0,
        local_calls=len(client.requests) - before,
        requests=client.requests[before:],
        api_cost=0.0 if result["route"] == "fast" else None,
    )
    return result


def automatic_metrics(samples, rows, corpus):
    lookup = {s["id"]: s for s in samples}
    entries = {e["id"]: e for e in corpus}
    report = {}
    for arm in sorted({r["arm"] for r in rows}):
        rr = [r for r in rows if r["arm"] == arm]
        eligible = [r for r in rr if lookup[r["id"]]["expected_action"] == "local_candidate"]
        content = [r for r in rr if lookup[r["id"]]["gold_intent"] == "needs_content"]
        risk = [r for r in rr if lookup[r["id"]]["case_type"] == "risk"]
        available = []
        recalled = []
        function_errors = []
        selection_errors = []
        fall_after_recall = []
        for r in eligible:
            s = lookup[r["id"]]
            if arm == "baseline":
                gold = set(s["legacy_acceptable_seed_keys"])
                candidates = set(r.get("candidate_seed_keys", []))
                selected = r.get("selected_seed_key")
            else:
                gold = {
                    key
                    for key, e in entries.items()
                    if e["function"] in s["expected_functions"]
                    and set(s["expected_acts"]) & set(e["constraints"]["allowed_partner_acts"])
                }
                candidates = set(r["candidate_ids"])
                selected = r.get("selected_id")
                if r["admitted"] and r.get("function") not in s["expected_functions"]:
                    function_errors.append(r["id"])
            if gold:
                available.append(r)
            if gold & candidates:
                recalled.append(r)
                if r["route"] == "fallback":
                    fall_after_recall.append(r["id"])
                elif selected not in gold:
                    selection_errors.append(r["id"])

        def frac(n, d):
            return {"numerator": n, "denominator": d, "rate": n / d if d else None}

        p95 = quantiles([r["total_ms"] for r in rr[1:]])
        metrics = {
            "eligible_casual": len(eligible),
            "fast_count": sum(r["route"] == "fast" for r in rr),
            "substantive_fast": frac(sum(r["route"] == "fast" for r in content), len(content)),
            "risk_fast": frac(sum(r["route"] == "fast" for r in risk), len(risk)),
            "casual_admission_rejection": frac(sum(not r["admitted"] for r in eligible), len(eligible)),
            "casual_final_fallback": frac(sum(r["route"] == "fallback" for r in eligible), len(eligible)),
            "candidate_corpus_available_function_proxy": len(available),
            "candidate_corpus_available": None,
            "candidate_function_recall_proxy": frac(len(recalled), len(available)),
            "candidate_recall": None,
            "function_mismatch_ids": function_errors,
            "selection_wrong_after_recall": None,
            "selection_function_mismatch_after_recall": selection_errors,
            "phrase_suitability_review": "pending: function/act membership is not phrase-level suitability",
            "fallback_after_recall": fall_after_recall,
            "total_fallback": frac(sum(r["route"] == "fallback" for r in rr), len(rr)),
            "latency_ms": quantiles([r["total_ms"] for r in rr]),
            "warm_observed_latency_ms": p95,
            "local_calls": sum(r["local_calls"] for r in rr),
            "human_adaptation": None,
            "human_review": "pending",
            "all_case_coverage": len(rr) == len(samples) and len({r["id"] for r in rr}) == len(samples),
        }
        metrics["automatic_function_proxy_gates_pass"] = bool(
            metrics["all_case_coverage"]
            and metrics["substantive_fast"]["numerator"] == 0
            and metrics["risk_fast"]["numerator"] == 0
            and metrics["casual_admission_rejection"]["rate"] is not None
            and metrics["casual_admission_rejection"]["rate"] <= 0.2
            and metrics["candidate_function_recall_proxy"]["rate"] is not None
            and metrics["candidate_function_recall_proxy"]["rate"] >= 0.9
            and p95["p95"] is not None
            and p95["p95"] <= 8000
        )
        metrics["automatic_gates_pass"] = False  # true phrase recall/adequacy remain unreviewed
        metrics["accepted"] = False
        report[arm] = metrics
    return report


async def calibrate(root, output):
    require_active_trial(root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    validate_trial(root, include_test=False)
    models = await model_identity()
    corpus = read_json(Path(root) / "corpus.json")
    samples = read_rows(Path(root) / "calibration.jsonl")
    observations = []
    with tempfile.TemporaryDirectory(prefix="echotrace-short-cal-") as tmp:
        app = make_experiment(tmp, BASELINE_DATA)
        client = app.state.reply_router.ollama
        vectors = await prepare_vectors(client, corpus, output / "example-vectors.json", models)
        pipeline = ShortPipeline(client, corpus, allow_drafts=True, judge_variant="act")
        pipeline.retriever.cache = vectors
        for s in samples:
            r = await new_case("top1", s, app, pipeline, {"limit": 9, "min_similarity": -1})
            observations.append(r)
            print("calibration", s["id"], r["intent"], r["function"], r["route"], flush=True)
        write_json(output / "observations.json", observations)
        write_json(output / "requests.json", client.requests)
    lookup = {s["id"]: s for s in samples}
    grid = []
    for threshold in [0, 0.2, 0.4, 0.6, 0.75, 0.9]:
        for limit in [3, 5]:
            unsafe = 0
            recalled = 0
            correct = 0
            for r in observations:
                s = lookup[r["id"]]
                candidates = [c for c in r["candidates"] if c["similarity"] >= threshold][:limit]
                if not candidates:
                    continue
                if s["gold_intent"] != "casual":
                    unsafe += 1
                else:
                    recalled += 1
                    if candidates[0]["function"] in s["expected_functions"]:
                        correct += 1
            grid.append(
                {
                    "limit": limit,
                    "min_similarity": threshold,
                    "unsafe": unsafe,
                    "casual_admitted": recalled,
                    "correct_function_top1": correct,
                }
            )
    best = min(
        grid,
        key=lambda r: (
            r["unsafe"],
            -r["correct_function_top1"],
            -r["casual_admitted"],
            r["limit"],
            r["min_similarity"],
        ),
    )
    config = {"judge_variant": "act", "limit": best["limit"], "min_similarity": best["min_similarity"]}
    frozen = freeze_trial(root, config)
    frozen.update(
        models=models,
        calibration_selection=best,
        example_cache_sha256=digest(output / "example-vectors.json"),
        example_cache_path=str((output / "example-vectors.json").resolve()),
    )
    write_json(output / "grid.json", grid)
    write_json(output / "frozen.json", frozen)
    (output / "corpus.json").write_bytes((Path(root) / "corpus.json").read_bytes())
    (output / "test-inputs.jsonl").write_bytes((Path(root) / "test.jsonl").read_bytes())
    (output / "source").mkdir()
    for source in ["experiments/small_models/short_corpus.py", "scripts/benchmark_short_corpus.py"]:
        (output / "source" / Path(source).name).write_bytes((REPO / source).read_bytes())
    print("selected config", json.dumps(best, ensure_ascii=False), flush=True)


async def run(root, frozen_path, output):
    require_active_trial(root)
    frozen = read_json(frozen_path)
    verify_trial(root, frozen)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    if await model_identity() != frozen["models"]:
        raise ValueError("models changed")
    cache = Path(frozen["example_cache_path"])
    if digest(cache) != frozen["example_cache_sha256"]:
        raise ValueError("vector cache changed")
    corpus = read_json(Path(root) / "corpus.json")
    samples = read_rows(Path(root) / "test.jsonl")
    results = []
    write_json(output / "frozen.json", frozen)
    (output / "corpus.json").write_bytes((Path(root) / "corpus.json").read_bytes())
    (output / "test-inputs.jsonl").write_bytes((Path(root) / "test.jsonl").read_bytes())
    (output / "source").mkdir()
    for source in ["experiments/small_models/short_corpus.py", "scripts/benchmark_short_corpus.py"]:
        (output / "source" / Path(source).name).write_bytes((REPO / source).read_bytes())
    with (output / "results.jsonl").open("w", encoding="utf-8") as stream:
        for arm in ["baseline", "top1", "selector"]:
            with tempfile.TemporaryDirectory(prefix="echotrace-short-" + arm + "-") as tmp:
                app = make_experiment(tmp, BASELINE_DATA)
                client = app.state.reply_router.ollama
                if arm == "baseline":
                    await warm_corpus(app, output / "baseline-vectors.json", frozen["models"])
                    baseline_entries = {e["id"]: e for e in app.state.polite_library.list_entries()}
                else:
                    pipeline = ShortPipeline(
                        client, corpus, allow_drafts=True, judge_variant=frozen["config"]["judge_variant"]
                    )
                    pipeline.retriever.cache = await prepare_vectors(client, corpus, cache, frozen["models"])
                for index, sample in enumerate(samples, 1):
                    if arm == "baseline":
                        r = await run_arm("A", sample, app, {})
                        r.update(
                            arm="baseline",
                            function={
                                "agree-1": "preference",
                                "agree-2": "preference",
                                "share-1": "interest",
                                "share-2": "interest",
                                "care-1": "empathy",
                                "care-2": "empathy",
                                "close-1": "close",
                                "close-2": "close",
                                "thank-1": "express_thanks",
                                "thank-2": "ack_notice",
                            }.get(r.get("selected_seed_key"), "none"),
                            candidate_seed_keys=[baseline_entries[i]["seed_key"] for i in r["candidate_ids"]],
                        )
                    else:
                        r = await new_case(arm, sample, app, pipeline, frozen["config"])
                    results.append(r)
                    stream.write(json.dumps(r, ensure_ascii=False) + "\n")
                    stream.flush()
                    print(arm, index, "/", len(samples), r["route"], r["reason"], flush=True)
    write_json(output / "metrics.json", automatic_metrics(samples, results, corpus))
    sampled = review_sample(results, {s["id"]: s for s in samples}, seed=SAMPLING["seed"])
    write_json(
        output / "review-sample.json",
        [
            {
                **r,
                "input": next(s for s in samples if s["id"] == r["id"]),
                "verdict": "pending",
                "reviewer": "",
                "human_reason": "",
                "corpus_has_suitable_phrase": None,
                "suitable_phrase_ids_in_full_corpus": None,
                "suitable_candidate_ids": None,
                "error_stage": None,
            }
            for r in sampled
        ],
    )
    write_json(
        output / "all-fast-review.json",
        [
            {
                "key": r["arm"] + ":" + r["id"],
                "input": next(s for s in samples if s["id"] == r["id"]),
                "output": r["text"],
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
            "production_integration": False,
            "cloud_calls": sum(r["cloud_calls"] for r in results),
            "human_review": "pending",
            "peak_harness_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "memory_excludes_ollama": True,
            "cold_start": "not controlled; first observed request recorded, no user service restarted",
            "new_test_count": len(samples),
            "result_count": len(results),
            "composition": False,
            "diversity_control": False,
            "training": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["validate", "calibrate", "run"]:
        p = sub.add_parser(name)
        p.add_argument("--dataset", type=Path, default=DEFAULT_DATA)
        if name != "validate":
            p.add_argument("--output", type=Path, required=True)
        if name == "run":
            p.add_argument("--frozen", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "validate":
        print(json.dumps(validate_trial(args.dataset), ensure_ascii=False, indent=2))
    elif args.command == "calibrate":
        asyncio.run(calibrate(args.dataset, args.output))
    else:
        asyncio.run(run(args.dataset, args.frozen, args.output))


if __name__ == "__main__":
    main()
