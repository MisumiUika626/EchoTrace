"""Offline model adapters. Callers supply only the incoming text."""
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.small_models.lora_pilot import inference_view, render_view
from experiments.small_models.public_experiment import fit_linear
from scripts.benchmark_reply_router import SETTINGS, model_identity
from scripts.diagnose_social_bottlenecks import AuditClient
from scripts.run_lora_c1 import unit

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "docs/verification/short-corpus/2026-12-03-lora-pilot"
EMBEDDING = SETTINGS["embedding_model"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def view(text, settings):
    return inference_view({"messages": [{"role": "them", "text": text}], "draft": ""}, settings)


class Encoder(AuditClient):
    async def _post(self, path, payload):
        # Use the pilot's residency bound and release per-call trace buffers.
        self.trace.clear()
        return await super()._post(path, {**payload, "keep_alive": "30s"})

    @classmethod
    async def verified(cls):
        live = await model_identity()
        if live[EMBEDDING] != read(PILOT / "C1-model.json")["models"][EMBEDDING]:
            raise ValueError("local embedding digest differs from C1")
        return cls()


async def fit_head(rows):
    client = await Encoder.verified()
    vectors = []
    for i in range(0, len(rows), 8):
        batch = await client.embed([r["text"] for r in rows[i:i + 8]])
        vectors.extend(unit(v) for v in batch)
    with threadpool_limits(limits=1):
        model, info = fit_linear(vectors, [[r["label"]] for r in rows], seed=11, weighted=True)
    return {"classes": model.classes_.tolist(), "coef": model.coef_.tolist(),
            "intercept": model.intercept_.tolist(), "fit": info,
            "embedding_digest": read(PILOT / "C1-model.json")["models"][EMBEDDING]}


async def load_predictor(name, output, base_path):
    settings = read(PILOT / "user-settings.json")
    if name in ("C1", "C2"):
        client = await Encoder.verified()
        artifact = read(PILOT / "C1-model.json" if name == "C1" else output / "C2-model.json")
        coef, bias = np.asarray(artifact["coef"]), np.asarray(artifact["intercept"])

        async def linear(text):
            document = render_view(view(text, settings)) if name == "C1" else text
            vector, = await client.embed([document])
            scores = coef @ unit(vector) + bias
            return {"raw": str(artifact["classes"][int(np.argmax(scores))]), "scores": scores.tolist()}

        return linear

    if name != "Q1":
        raise ValueError(name)
    from peft import PeftModel

    from scripts import run_lora_pilot as qwen

    base = read(PILOT / "model-download.json")
    qwen.BASE = str(base_path or base["model_path"])
    adapter_dir = PILOT / "adapter-seed11"
    for entry in base["files"]:
        if digest(Path(qwen.BASE) / entry["file"]) != entry["sha256"]:
            raise ValueError(f"base file changed: {entry['file']}")
    for filename, entry in read(PILOT / "adapter-manifest.json")["files"].items():
        if digest(adapter_dir / filename) != entry["sha256"]:
            raise ValueError(f"adapter file changed: {filename}")
    protocol = read(PILOT / "input-protocol.json")
    if protocol["system"] != qwen.SYSTEM:
        raise ValueError("Q1 system prompt changed")
    tokenizer = qwen.tokenizer()
    model = PeftModel.from_pretrained(qwen.load(), adapter_dir, is_trainable=False).eval()

    async def generate(text):
        incoming = view(text, settings)
        if len(qwen.prefix(tokenizer, incoming)) + 4 > protocol["max_input_plus_answer_tokens"]:
            return {"raw": "", "truncated": True}
        result = qwen.predict(model, tokenizer, incoming)
        return {"raw": result["raw"], "truncated": result["error"] == "truncated",
                "generated_token_ids": result["generated_token_ids"], "input_tokens": result["input_tokens"]}

    return generate
