"""A later-stage citation must stay inside the messages supplied for review."""
import asyncio
import hashlib
from types import SimpleNamespace

import pytest

from echotrace.distill.nuwa import NuwaWorkflow, STAGES, method_sources
from echotrace.llm.client import LLMClient
from echotrace.util import AppError, dumps, write_json


async def test_evaluation_cannot_cite_research_id_without_supplied_message(tmp_path):
    class Client:
        async def call(self, stage, context, allowed, *_args, **_kwargs):
            output = {"checks": [{"id": "known", "passed": True, "reason": "虚构评估",
                                  "evidence": ["m000002"]}], "improvements": []}
            LLMClient.validate_evidence(output, set(allowed))
            return output

    workflow = object.__new__(NuwaWorkflow)
    workflow.semaphore = asyncio.Semaphore(1)
    workflow.jobs = SimpleNamespace(check=lambda _job: None)
    workflow.job_id = "fictional-job"
    workflow.root = tmp_path
    workflow.llm = Client()
    workflow.payload = {}
    context = {
        "evidence_messages": [{"id": "m000001", "sender": "them", "text": "虚构原话"}],
        "research": [{"findings": [{"evidence": ["m000002"], "value": "摘要中的引用"}]}],
    }

    with pytest.raises(ValueError, match="未提供"):
        await workflow.request("nuwa_evaluate", "evaluation.json", context)
    assert not (tmp_path / "evaluation.json").exists()


@pytest.mark.parametrize("old_method", ["echotrace-nuwa-local-v1", "echotrace-nuwa-local-v2",
                                        "echotrace-nuwa-local-v3", "echotrace-nuwa-local-v4"])
async def test_old_source_scope_checkpoint_requires_nuwa_rerun(tmp_path, old_method):
    workflow = object.__new__(NuwaWorkflow)
    workflow.root = tmp_path / "nuwa"
    workflow.root.mkdir()
    workflow.target = tmp_path
    workflow.packet = {"evidence_messages": []}
    workflow.dimension_packets = {}
    workflow.legacy = False
    workflow.summary_only = False
    workflow.payload = {}
    workflow.llm = SimpleNamespace(
        settings=lambda _: {"model": "fiction-model", "thinking": "low"},
        template=lambda _: "fiction-template",
    )
    workflow.research = lambda: pytest.fail("旧校验结果不应进入研究阶段")
    old = {
        "method": old_method, "model": "fiction-model", "thinking": "low",
        "summary_only": False, "sources": method_sources(),
        "prompts": {stage: hashlib.sha256(b"fiction-template").hexdigest() for stage in STAGES},
        "packet_sha256": hashlib.sha256(dumps(workflow.packet).encode()).hexdigest(),
        "dimension_packets_sha256": hashlib.sha256(dumps({}).encode()).hexdigest(),
    }
    write_json(workflow.root / "parameters.json", old)

    with pytest.raises(AppError) as error:
        await workflow.run()
    assert error.value.code == "NUWA_METHOD_CHANGED"
