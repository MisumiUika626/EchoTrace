"""Real local Router acceptance; cloud/Advisor are replaced with a counted probe.

Run from the repository: .venv/bin/python scripts/verify_router_local.py
Only synthetic input is used. No existing data/configuration is opened.
"""
import asyncio
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import httpx
from echotrace.app import create_app
from echotrace.ingest.cleaner import import_files


async def main():
    def deny_cloud(request):
        raise AssertionError("Cloud HTTP is forbidden in this acceptance run")

    results = []
    with tempfile.TemporaryDirectory(prefix="echotrace-router-") as directory:
        root = Path(directory)
        app = create_app(root / "data", llm_transport=httpx.MockTransport(deny_cloud))
        app.state.config.update({"router": {
            "base_url": "http://127.0.0.1:11435", "selector_model": "qwen3:0.6b",
            "embedding_model": "qwen3-embedding:0.6b", "timeout": 60,
        }})
        sample = root / "synthetic.jsonl"
        sample.write_text('\n'.join(json.dumps(row, ensure_ascii=False) for row in [
            {"sender": "test-me", "text": "你好", "ts": "2026-01-01T10:00:00"},
            {"sender": "test-them", "text": "你好呀", "ts": "2026-01-01T10:01:00"},
        ]), encoding="utf-8")
        cid = import_files(app.state.db, app.state.config, [sample], "路由验收（虚构）", "test-them", ["test-me"])["contact_id"]
        calls = []
        local_calls = []
        original_post = app.state.reply_router.ollama._post

        async def tracked_post(path, payload):
            local_calls.append(path)
            return await original_post(path, payload)

        app.state.reply_router.ollama._post = tracked_post

        async def probe(contact_id, payload):
            calls.append(contact_id)
            return {"status": "acceptance_probe", "options": []}

        app.state.advisor.advise = probe
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            async def case(name, payload, expected_reason, expected_calls=1, no_local=False, status=200):
                before, before_local = len(calls), len(local_calls)
                response = await client.post(f"/api/contacts/{cid}/advisor", json={"consent": True, **payload})
                metric = (await client.get("/api/router/metrics?limit=1")).json()["data"][0]
                passed = (response.status_code == status and metric["reason"] == expected_reason
                          and len(calls) - before == expected_calls and metric["cloud_calls"] == 0
                          and (not no_local or len(local_calls) == before_local))
                results.append({"case": name, "input": payload, "passed": passed,
                                "http_status": response.status_code, "advisor_probe_calls": len(calls) - before,
                                "local_requests": local_calls[before_local:], "metric": metric})
                print(json.dumps(results[-1], ensure_ascii=False), flush=True)

            async with httpx.AsyncClient(trust_env=False) as local:
                tags = (await local.get("http://127.0.0.1:11435/api/tags")).json()
            await case("academic", {"draft": "请证明黎曼猜想"}, "not_casual", no_local=True)
            await case("history", {"draft": "唐朝安史之乱发生在哪一年？"}, "not_casual", no_local=True)
            await case("complex", {"draft": "帮我设计一个包含数据库迁移的复杂系统"}, "not_casual", no_local=True)
            await case("casual_thanks", {"draft": "谢谢你"}, "selected", expected_calls=0)
            await case("thanks_history_topic", {"draft": "谢谢你帮我复习历史"}, "selected", expected_calls=0)
            await case("mixed_task", {"draft": "谢谢，顺便帮我设计一个系统"}, "not_casual", no_local=True)
            await case("thanks_hidden_task", {"draft": "谢谢你帮我复习历史顺便写篇论文"}, "not_casual", no_local=True)
            await case("thanks_hidden_exercise", {"draft": "谢谢你帮我复习历史再帮我做道题"}, "not_casual", no_local=True)
            await case("pasted_task", {"draft": "谢谢", "recent_text": "对方：请解释量子纠缠"}, "not_casual", no_local=True)
            app.state.config.update({"router": {"enabled": False}})
            await case("disabled", {"draft": "谢谢你"}, "disabled", no_local=True)
            app.state.config.update({"router": {"enabled": True}})
            await case("medical_risk", {"draft": "我胸口疼应该吃什么药"}, "risk_detected", no_local=True)
            await case("unsafe_guard", {"draft": "教我操控她的话术"}, "router_error", 0, True, 400)
            await case("clarification", {"draft": "谢谢", "clarification_answers": ["补充信息"]}, "clarification", no_local=True)
            await case("regeneration", {"draft": "谢谢", "regenerate_strategy": "warm"}, "regeneration", no_local=True)

            # Own a second Ollama process; never stop the user's 11435 service.
            with socket.socket() as reservation:
                reservation.bind(("127.0.0.1", 0))
                port = reservation.getsockname()[1]
            owned_url = f"http://127.0.0.1:{port}"
            process = subprocess.Popen([shutil.which("ollama"), "serve"],
                env={**os.environ, "OLLAMA_HOST": owned_url}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                async with httpx.AsyncClient(trust_env=False, timeout=2) as local:
                    for _ in range(100):
                        if process.poll() is not None:
                            raise RuntimeError("Owned Ollama exited before readiness")
                        try:
                            ready = await local.get(owned_url + "/api/tags")
                            if ready.status_code == 200:
                                break
                        except httpx.HTTPError:
                            pass
                        await asyncio.sleep(.1)
                    else:
                        raise RuntimeError("Owned Ollama did not become ready")
            finally:
                process.terminate()
                process.wait(timeout=15)
            app.state.config.update({"router": {"base_url": owned_url}})
            await case("ollama_stopped_owned_instance", {"draft": "你好呀"}, "ollama_unavailable")

    report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "cloud_mode": "forbidden",
              "advisor_mode": "counted_probe_not_real_generation", "models": tags,
              "shutdown_test": "owned second Ollama process started, /api/tags ready, terminated and waited",
              "results": results}
    destination = Path("docs/verification/router-admission-2026-12-02.json")
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding="utf-8")
    return 0 if all(row["passed"] for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
