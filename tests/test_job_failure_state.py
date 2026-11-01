"""Failed distillation jobs expose safe state without publishing a candidate."""
import pytest

from echotrace.util import AppError
from echotrace.distill import pipeline


@pytest.mark.parametrize(("code", "category", "recovery"), [
    ("NUWA_QUALITY_INCOMPLETE", "quality_insufficient", "new_full_run"),
    ("NUWA_METHOD_CHANGED", "configuration", "new_full_run"),
    ("PLANNER_VERSION_CHANGED", "configuration", "new_full_run"),
    ("DERIVED_CHECKPOINT_STALE", "configuration", "new_full_run"),
    ("LLM_BAD_REQUEST", "configuration", "new_full_run"),
    ("CANONICAL_EVIDENCE_INVALID", "trust_boundary", "inspect_source"),
    ("LLM_AUTH_FAILED", "configuration", "fix_settings_then_resume"),
])
async def test_failed_job_retains_candidate_state_and_classifies_recovery(app, code, category, recovery):
    state = app.state

    async def fail(job_id, _payload):
        state.jobs.progress(job_id, "候选待验证", .9, candidate={
            "state": "unpublished", "coverage": "full", "complete": False,
        })
        raise AppError(code, "虚构失败")

    state.jobs.handlers["distill"] = fail
    job = state.jobs.create("distill", {"contact_id": 7})
    await state.jobs.tasks[job["id"]]
    result = state.jobs.get(job["id"])

    assert result["status"] == "failed"
    assert result["result"]["candidate"] == {
        "state": "unpublished", "coverage": "full", "complete": False,
    }
    assert result["result"]["failure"] == {
        "code": code, "category": category, "recovery": recovery,
    }
    if recovery in ("new_full_run", "inspect_source"):
        with pytest.raises(AppError) as error:
            state.jobs.resume(job["id"])
        assert error.value.code == "NEW_FULL_RUN_REQUIRED"


def test_full_coverage_with_failed_quality_is_an_unpublished_candidate():
    formal = {"mode": "full", "complete": False,
              "gates": {"coverage_complete": True, "nuwa_quality": False}}
    assert pipeline.unpublished_candidate(formal) == {
        "state": "unpublished", "coverage": "full", "complete": False,
    }
    assert pipeline.unpublished_candidate({**formal, "complete": True}) is None


async def test_resuming_recoverable_job_clears_old_failure_classification(app):
    state = app.state

    async def fail(_job_id, _payload):
        raise AppError("LLM_UNREACHABLE", "虚构网络中断")

    state.jobs.handlers["distill"] = fail
    job = state.jobs.create("distill", {"contact_id": 7})
    await state.jobs.tasks[job["id"]]
    assert state.jobs.get(job["id"])["result"]["failure"]["category"] == "infrastructure"

    async def succeed(_job_id, _payload):
        return {"complete": True}

    state.jobs.handlers["distill"] = succeed
    resumed = state.jobs.resume(job["id"])
    assert "failure" not in (resumed["result"] or {})
    assert resumed["result"]["last_failure"]["code"] == "LLM_UNREACHABLE"
    await state.jobs.tasks[job["id"]]
    assert state.jobs.get(job["id"])["status"] == "succeeded"
