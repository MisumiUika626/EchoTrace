"""Local inference for the first frozen Q1 checkpoint."""

import asyncio
import hashlib
import json
import logging
import os
import sys
from contextlib import suppress
from pathlib import Path

from .q1_protocol import inference_view, parse_internal, render_view

_LOG = logging.getLogger(__name__)
_PILOT = (Path(__file__).resolve().parents[2] / "docs" / "verification" /
          "short-corpus" / "2026-12-03-lora-pilot")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError("Q1 checkpoint checksum mismatch")


class _Q1Runtime:
    def __init__(self):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(min(4, torch.get_num_threads()))
        pilot = Path(os.environ.get("ECHOTRACE_Q1_PILOT_DIR", str(_PILOT)))
        manifest = _read(pilot / "model-download.json")
        base = Path(os.environ.get("ECHOTRACE_Q1_BASE_DIR", manifest["model_path"]))
        adapter = pilot / "adapter-seed11"
        for entry in manifest["files"]:
            _verify(base / entry["file"], entry["sha256"])
        for name, entry in _read(pilot / "adapter-manifest.json")["files"].items():
            _verify(adapter / name, entry["sha256"])

        protocol = _read(pilot / "input-protocol.json")
        permissions = _read(pilot / "user-settings.json")
        tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
        base_model = AutoModelForCausalLM.from_pretrained(
            base, local_files_only=True, trust_remote_code=False,
            dtype=torch.float32, attn_implementation="sdpa", use_safetensors=True,
        )
        model = PeftModel.from_pretrained(
            base_model, adapter, is_trainable=False, local_files_only=True,
        ).eval()
        self.runtime = torch, model, tokenizer, protocol, permissions

    def classify(self, history, text, draft):
        torch, model, tokenizer, protocol, permissions = self.runtime
        view = inference_view({
            "messages": [*history, {"role": "them", "text": text}],
            "draft": draft,
        }, permissions)
        ids = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": protocol["system"]},
                {"role": "user", "content": render_view(view)},
            ],
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
        )
        max_new = protocol["max_new_tokens"]
        if len(ids) + max_new > protocol["max_input_plus_answer_tokens"]:
            return None
        with torch.inference_mode():
            inputs = torch.tensor([ids])
            output = model.generate(
                input_ids=inputs, attention_mask=torch.ones_like(inputs),
                do_sample=False, max_new_tokens=max_new,
                pad_token_id=tokenizer.eos_token_id, use_cache=True,
            )
        tokens = output[0, len(ids):].tolist()
        eos = model.generation_config.eos_token_id
        eos_ids = eos if isinstance(eos, list) else [eos or tokenizer.eos_token_id]
        result = parse_internal(
            tokenizer.decode(tokens, skip_special_tokens=True),
            truncated=not any(token in eos_ids for token in tokens),
        )
        return result["internal"]


def _worker():
    runtime = None
    for line in sys.stdin.buffer:
        try:
            if runtime is None:
                runtime = _Q1Runtime()
            label = runtime.classify(*json.loads(line))
            print(json.dumps(label), flush=True)
        except Exception as exc:  # noqa: BLE001 - isolate optional model failures
            _LOG.warning("Q1 local inference unavailable (%s)", type(exc).__name__)
            return


class Q1Classifier:
    def __init__(self):
        self._lock = asyncio.Lock()
        self._worker = None
        self._ready = False

    async def _exchange(self, history, text, draft):
        if self._worker is None:
            self._worker = await asyncio.create_subprocess_exec(
                sys.executable, "-c", "from echotrace.router.q1 import _worker; _worker()",
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            )
        worker = self._worker
        worker.stdin.write(json.dumps([history, text, draft]).encode("ascii") + b"\n")
        await worker.stdin.drain()
        label = json.loads(await worker.stdout.readline())
        if label is not None and (type(label) is not int or label not in range(8)):
            raise ValueError("invalid Q1 worker response")
        self._ready = True
        return label

    async def _stop(self):
        worker, self._worker = self._worker, None
        self._ready = False
        if worker is not None:
            worker.stdin.close()
            if worker.returncode is None:
                with suppress(ProcessLookupError):
                    worker.kill()
            await worker.wait()

    async def close(self):
        async with self._lock:
            await self._stop()

    async def classify(self, history, text, draft, timeout):
        if self._lock.locked():
            return None
        async with self._lock:
            # Cold inference also verifies and loads the checkpoint.
            deadline = timeout if self._ready else max(timeout, 60)
            try:
                async with asyncio.timeout(deadline):
                    return await self._exchange(history, text, draft)
            except (OSError, ValueError, TimeoutError):
                await self._stop()
                return None
            except asyncio.CancelledError:
                await self._stop()
                raise
