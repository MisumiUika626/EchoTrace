"""Own fixed-pool selection/performance and separate original-label Douban ranking."""

import argparse
import asyncio
import hashlib
import itertools
import json
import os
import sys
import threading
import time
import zipfile
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import psutil

from experiments.small_models.intent import _unit, prepare_context
from experiments.small_models.public_experiment import ranking_metrics, read_douban_groups
from experiments.small_models.short_corpus import BoundedSelector, eligible_entries, retrieval_document, retrieval_query
from scripts.benchmark_reply_router import REPO, digest, model_identity, read_json, write_json
from scripts.diagnose_short_corpus import latency_summary
from scripts.diagnose_social_bottlenecks import AuditClient, t1_cases

ROOT = REPO / "docs/verification/short-corpus/2026-12-03-public-round"


class MemorySampler:
    def __enter__(self):
        self.stop = threading.Event()
        self.samples = []
        self.service_pid = None
        try:
            self.service_pid = next(
                c.pid for c in psutil.net_connections(kind="inet") if c.laddr.port == 11435 and c.status == "LISTEN"
            )
        except (psutil.Error, StopIteration):
            pass

        def loop():
            while not self.stop.is_set():
                try:
                    own = psutil.Process(os.getpid()).memory_info().rss
                    service = 0
                    if self.service_pid:
                        p = psutil.Process(self.service_pid)
                        for proc in [p, *p.children(recursive=True)]:
                            try:
                                service += proc.memory_info().rss
                            except psutil.Error:
                                pass
                    self.samples.append(
                        {
                            "time": time.time(),
                            "client_rss": own,
                            "service_tree_rss": service if self.service_pid else None,
                        }
                    )
                except psutil.Error:
                    pass
                self.stop.wait(0.05)

        self.thread = threading.Thread(target=loop, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()

    def report(self):
        return {
            "sample_period_ms": 50,
            "client_peak_rss": max((r["client_rss"] for r in self.samples), default=None),
            "service_tree_peak_rss": max(
                (r["service_tree_rss"] for r in self.samples if r["service_tree_rss"] is not None), default=None
            ),
            "combined_sampled_peak_rss": max(
                (r["client_rss"] + (r["service_tree_rss"] or 0) for r in self.samples), default=None
            ),
            "service_pid": self.service_pid,
            "caveat": "RSS summed over Ollama root+children; shared pages may double count;50ms sampling can miss spikes;not PSS;includes resident service models",
        }


class Encoder:
    def __init__(self, client, models):
        self.client, self.models = client, models
        self.path = ROOT / "selection-vectors.json"
        self.cache = {}
        if self.path.exists():
            data = read_json(self.path)
            if data["models"] != models:
                raise ValueError("ranking cache model changed")
            self.cache = data["vectors"]

    async def encode(self, texts, *, force=False, persist=True):
        key = lambda t: hashlib.sha256(t.encode()).hexdigest()
        missing = list(dict.fromkeys(t for t in texts if force or key(t) not in self.cache))
        for start in range(0, len(missing), 8):
            batch = missing[start : start + 8]
            vectors = await self.client.embed(batch)
            if len(vectors) != len(batch):
                raise ValueError("ranking embedding count mismatch")
            for t, v in zip(batch, vectors):
                self.cache[key(t)] = _unit(v)
            if persist:
                self.save()
        return [self.cache[key(t)] for t in texts]

    def save(self):
        write_json(self.path, {"models": self.models, "vectors": self.cache})


async def own(output=None):
    out = output or ROOT / "own-selection"
    out.mkdir(exist_ok=False)
    models = await model_identity()
    client = AuditClient()
    encoder = Encoder(client, models)
    corpus = read_json(REPO / "tests/fixtures/short_corpus/v1/corpus.json")
    cases = t1_cases()
    # Reuse only documents with identical text and model digest from T1 cache.
    previous = REPO / "docs/verification/short-corpus/2026-12-03-t1-given-function-v1"
    prior = read_json(previous / "example-vector-cache.json")
    if prior["models"] != models:
        raise ValueError("T1 model cache changed")
    docs = {r["id"]: retrieval_document(r) for r in corpus}
    for cid, v in prior["vectors"].items():
        encoder.cache[hashlib.sha256(docs[cid].encode()).hexdigest()] = v
    write_json(
        out / "config.json",
        {
            "kind": "same given-function fixed pools top1 vs selector, not E2E",
            "models": models,
            "warmup": 1,
            "cases": 10,
            "document_cache": "warm identical docs, query reencoded once per paired case and charged to both logical arms",
            "no_background_regression": True,
            "source": digest(Path(__file__)),
            "corpus": digest(REPO / "tests/fixtures/short_corpus/v1/corpus.json"),
        },
    )
    await encoder.encode(["性能预热。"], force=True)
    first = cases[0]
    view = prepare_context({"draft": first["draft"], "recent_text": ""}, first["messages"])
    warm_candidates = [{**r, "similarity": 0.0} for r in eligible_entries(corpus, first["decision"])][:5]
    start = perf_counter()
    before = len(client.trace)
    await BoundedSelector(client).choose(view, warm_candidates)
    warm_ms = (perf_counter() - start) * 1000
    warm_trace = client.trace[before:]
    records = []
    with MemorySampler() as memory, (out / "results.jsonl").open("w") as stream:
        for row in cases:
            view = prepare_context({"draft": row["draft"], "recent_text": ""}, row["messages"])
            entries = eligible_entries(corpus, row["decision"])
            await encoder.encode([retrieval_document(e) for e in entries])
            start = perf_counter()
            q = (await encoder.encode([retrieval_query(view)], force=True, persist=False))[0]
            embedding_ms = (perf_counter() - start) * 1000
            start = perf_counter()
            vv = await encoder.encode([retrieval_document(e) for e in entries])
            ranked = [{**e, "similarity": sum(a * b for a, b in zip(q, v))} for e, v in zip(entries, vv)]
            ranked.sort(key=lambda r: (-r["similarity"], r["id"]))
            pool = ranked[:5]
            retrieval_ms = (perf_counter() - start) * 1000
            allowed = set(row["acceptable_ids_development_AI"])
            for arm in ("top1", "selector"):
                start = perf_counter()
                before = len(client.trace)
                choice = (
                    1 if arm == "top1" and pool else (await BoundedSelector(client).choose(view, pool) if pool else 0)
                )
                selector_ms = (perf_counter() - start) * 1000
                selected = pool[choice - 1] if choice else None
                record = {
                    "id": row["id"],
                    "arm": arm,
                    "ordered_context": row["messages"],
                    "given_function": row["decision"],
                    "available_acceptable": bool(allowed & {e["id"] for e in corpus}),
                    "survives_filter": bool(allowed & {e["id"] for e in entries}),
                    "recalled": bool(allowed & {e["id"] for e in pool}),
                    "candidates": [{"id": e["id"], "text": e["text"], "similarity": e["similarity"]} for e in pool],
                    "selected_id": selected["id"] if selected else None,
                    "text": selected["text"] if selected else None,
                    "in_AI_acceptable_set": bool(selected and selected["id"] in allowed),
                    "human_naturalness": "pending",
                    "embedding_ms": embedding_ms,
                    "retrieval_ms": retrieval_ms,
                    "selector_ms": selector_ms,
                    "logical_total_ms": embedding_ms + retrieval_ms + selector_ms,
                    "trace": client.trace[before:],
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                records.append(record)
            print(row["id"], [(r["arm"], r["text"]) for r in records[-2:]], flush=True)
    encoder.save()  # outside the measurement window
    write_json(
        out / "summary.json",
        {
            "arms": {
                arm: {
                    "n": 10,
                    "selected_in_AI_acceptable_set": sum(r["in_AI_acceptable_set"] for r in records if r["arm"] == arm),
                    "total_ms": latency_summary([r["logical_total_ms"] for r in records if r["arm"] == arm]),
                    "embedding_ms": latency_summary([r["embedding_ms"] for r in records if r["arm"] == arm]),
                    "selector_ms": latency_summary([r["selector_ms"] for r in records if r["arm"] == arm]),
                }
                for arm in ("top1", "selector")
            },
            "first_selector_warmup_ms": warm_ms,
            "first_embedding_api_metadata": {
                k: v for k, v in client.trace[0].get("response", {}).items() if k != "embeddings"
            },
            "warmup_trace": warm_trace,
            "memory": memory.report(),
            "scope": "10 simple same-function AI-allowed pools, not semantic correctness across arbitrary candidates or human naturalness",
        },
    )


def load_smoke_groups(path):
    with path.open(encoding="utf-8") as stream:
        return read_douban_groups(list(itertools.islice(stream, 40)), size=2)


async def douban(stage):
    out = ROOT / "douban"
    out.mkdir(exist_ok=True)
    client = AuditClient()
    models = await model_identity()
    encoder = Encoder(client, models)
    if stage == "dev":
        protocol = {
            "version": 1,
            "ranker": "frozen embedding cosine, context newline join, candidate original text",
            "grouping": {"train": 2, "dev": 2, "test": 10},
            "smoke_train_groups": 20,
            "dev_groups": 20,
            "test_groups": 100,
            "selection": "first eligible groups in original order",
            "eligibility": "0 < positive_count < group_size; all-negative/all-positive counted excluded",
            "metrics": ["MAP", "MRR", "P@1", "R@1", "R@2", "R@5"],
            "ties": "original candidate index",
            "models": models,
            "source": digest(Path(__file__)),
        }
        if (out / "dev-result.json").exists():
            raise ValueError("refuse repeat dev score")
        write_json(out / "protocol-pretest.json", protocol)
        train = await asyncio.to_thread(load_smoke_groups, Path("/tmp/echotrace-public-raw/train.txt"))
        groups = await asyncio.to_thread(load_smoke_groups, Path("/tmp/echotrace-public-raw/dev.txt"))
        write_json(
            out / "train-format-smoke.json", {"groups": len(train), "size": 2, "original_labels_preserved": True}
        )
    else:
        if not (out / "dev-result.json").exists():
            raise ValueError("train/dev smoke must precede public test")
        protocol = read_json(out / "protocol-pretest.json")
        if protocol["models"] != models or protocol["source"] != digest(Path(__file__)):
            raise ValueError("protocol/source/model changed after dev")
        if (out / "test-result.json").exists():
            raise ValueError("refuse repeat public test")
        # Lock is written BEFORE opening any public test content.
        write_json(
            out / "public-test-lock.json",
            {
                "protocol": protocol,
                "protocol_sha256": digest(out / "protocol-pretest.json"),
                "dev_result_sha256": digest(out / "dev-result.json"),
                "lock_utc": time.time(),
            },
        )
        archive = Path("/tmp/echotrace-public-raw/DoubanConversaionCorpus.zip")
        with zipfile.ZipFile(archive) as z:
            lines = z.read("DoubanConversaionCorpus/test.txt").decode("utf-8").splitlines()
        allgroups = read_douban_groups(lines, size=10)
        eligible = [g for g in allgroups if 0 < sum(g["labels"]) < 10]
        groups = eligible[: protocol["test_groups"]]
        write_json(
            out / "test-group-audit.json",
            {
                "total_groups": len(allgroups),
                "eligible_groups": len(eligible),
                "zero_positive": sum(sum(g["labels"]) == 0 for g in allgroups),
                "all_positive": sum(sum(g["labels"]) == 10 for g in allgroups),
                "sampled": len(groups),
                "sample_ids": [g["id"] for g in groups],
            },
        )
    scores = []
    start = perf_counter()
    for batchstart in range(0, len(groups), 8):
        batch = groups[batchstart : batchstart + 8]
        texts = [t for g in batch for t in ["\n".join(g["context"]), *g["candidates"]]]
        vv = await encoder.encode(texts)
        index = 0
        for g in batch:
            q = vv[index]
            index += 1
            values = []
            for _ in g["candidates"]:
                values.append(sum(a * b for a, b in zip(q, vv[index])))
                index += 1
            scores.append(values)
        print("douban", stage, min(batchstart + 8, len(groups)), "/", len(groups), flush=True)
    result = {
        "stage": stage,
        "kind": "independent original-label public ranking, NOT EchoTrace E2E",
        "metrics": ranking_metrics(groups, scores),
        "groups": len(groups),
        "candidate_count": len(groups[0]["candidates"]),
        "ms": (perf_counter() - start) * 1000,
        "scores": [{"id": g["id"], "labels": g["labels"], "scores": v} for g, v in zip(groups, scores)],
        "max_score_tie_groups": sum(sum(abs(x - max(v)) < 1e-12 for x in v) > 1 for v in scores),
        "human_annotation": "original upstream candidate labels; no relabeling",
    }
    write_json(out / f"{stage}-result.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["own", "dev", "test"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    stage = args.stage
    asyncio.run(own(args.out) if stage == "own" else douban(stage))
