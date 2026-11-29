import hashlib
import json
import shutil
from pathlib import Path

import httpx

from conftest import claim
from echotrace.distill.canonical_skill import REQUIRED_CANONICAL_FILES, validate_canonical_skill
from echotrace.distill.nuwa import DIMENSIONS, select_framework, select_research_anchors, synthesis_context, synthesis_feedback, blocking_checks_passed, evidence_route, nuwa_status, request_evidence_ids


def test_synthesis_allows_only_evidence_ids_actually_sent_as_known_sources():
    context = {"research": [{"findings": [{"evidence": ["m000002"]}]}],
               "known_source_messages": [{"id": "m000159", "text": "已提供原话"}],
               "feedback": []}
    allowed = request_evidence_ids("nuwa_synthesize", context)
    assert allowed == {"m000002", "m000159"}
    assert "m999999" not in allowed


async def test_synthesis_reuses_validated_same_job_review_without_provider(app, model):
    from echotrace.llm.client import build_request
    from echotrace.util import dumps, write_json

    s = app.state
    context = {"research": [{"findings": [{"evidence": ["m000001", "m000003"]}]}],
               "known_source_messages": [{"id": "m000002", "sender": "them", "text": "已提供原话"}],
               "summary_only": False, "expression_statistics": {}, "feedback": []}
    request = build_request(s.llm, "nuwa_synthesize", s.llm.settings(), context)
    response = model(httpx.Request("POST", "http://fiction.invalid", content=dumps(request).encode()))
    output = json.loads(response.json()["choices"][0]["message"]["content"])
    output["candidates"][0]["evidence"] = ["m000001", "m000002"]
    output["candidates"][0]["scenarios"][0]["evidence"] = ["m000002"]
    job_id = "recovered-synthesis"
    s.db.execute("INSERT INTO jobs(id,kind,status,payload) VALUES(?,?,?,?)",
                 (job_id, "distill", "running", dumps({"token_limit": 100000})))
    suffix = hashlib.sha256(dumps(context).encode()).hexdigest()[:12]
    write_json(s.db.root / "review" / f"{job_id}-nuwa_synthesize-{suffix}.json",
               {"raw": dumps(output), "error": "模型输出校验失败：output.candidates[0].evidence 引用了未提供或不属于当前人物的消息 ID"})
    def reject(_):
        raise AssertionError("valid review should not call provider")
    s.llm.transport = httpx.MockTransport(reject)
    recovered = await s.llm.call("nuwa_synthesize", context,
                                 request_evidence_ids("nuwa_synthesize", context), job_id,
                                 validator=lambda result: None)
    assert recovered["candidates"][0]["evidence"] == ["m000001", "m000002"]


def test_sparse_nuwa_checks_are_reported_without_blocking():
    checks = [{"id": "model-coverage", "passed": False}, {"id": "tension-coverage", "passed": False},
              {"id": "known-coverage", "passed": False}, {"id": "primary-coverage", "passed": False},
              {"id": "voice-length", "passed": False}]
    assert blocking_checks_passed(checks)
    assert not blocking_checks_passed(checks + [{"id": "known1", "passed": False}])
    assert not blocking_checks_passed(checks + [{"id": "edge-label", "passed": False}])


def test_evidence_route_identifies_stage_that_dropped_known_source():
    plan = {"known": [{"id": "known1", "expected": {"evidence": ["m000093"]}}]}
    packet = {"evidence_messages": [{"id": "m000093", "sender": "them", "text": "原话"}]}
    route = evidence_route(packet, [], {}, "# Skill\n", plan)
    assert route["known_source_ids"] == ["m000093"]
    assert route["dropped_at"]["m000093"] == "research"
    assert "原话" not in str(route)


def test_nuwa_status_distinguishes_review_from_hard_format_failure():
    assert nuwa_status(False, [{"id": "known1", "passed": False}], True, False) == "needs_review"
    assert nuwa_status(False, [{"id": "known1", "passed": False}], False, False) == "degraded"
    assert nuwa_status(True, [], True, False) == "passed"


def test_failed_known_feedback_includes_source_evidence():
    tested = {"checks": [{"id": "known2", "passed": False, "reason": "漏掉直接立场"}], "improvements": []}
    plan = {"known": [{"id": "known2", "expected": {"evidence": ["m000093"]}}]}
    feedback = synthesis_feedback(tested, {"checks": []}, plan)
    assert any("known2" in item and "m000093" in item for item in feedback)


def test_synthesis_receives_known_test_source_messages_without_expected_answers():
    packet = {"expression_statistics": {}, "summary_only": False,
              "evidence_messages": [{"id": "m000093", "role": "them", "text": "团队要好好沟通"}]}
    plan = {"known": [{"id": "known2", "question": "团队怎么合作？",
                       "expected": {"text": "标准答案不得泄露", "evidence": ["m000093"]}}]}
    context = synthesis_context(packet, [], [], plan)
    assert context["known_source_messages"] == packet["evidence_messages"]
    assert "标准答案不得泄露" not in str(context)
from echotrace.distill.persona import active_dir
from echotrace.distill.skill_writer import citation_ids, quality_check


def test_sparse_skill_format_reports_missing_models_as_advisory(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    skill = tmp_path / "SKILL.md"
    skill.write_text("# 人物\n\n## 表达DNA\n\n## 观察到的张力\n无足够证据，不虚构矛盾。\n\n## 诚实边界\n- 一\n- 二\n- 三\n\n一手来源 evidence: m000001\n", encoding="utf-8")
    quality = quality_check(skill)
    assert quality["passed"] is True
    assert any(x["name"] == "心智模型数量" and not x["passed"] for x in quality["checks"])
from echotrace.llm.client import estimate_tokens
from echotrace.llm.nuwa_skill import DOCUMENTS, load_nuwa_skill
from echotrace.util import AppError, read_json, write_json
from test_workflow import finish


def candidate(**changes):
    return {**claim([1, 2, 3]), "name": "可核查候选", "application": "相似场景", "limitation": "无证据时不适用",
            "scenarios": [{"domain": "工作", "evidence": [1]}, {"domain": "生活", "evidence": [2]}],
            "generative": True, "generative_reason": "预测新问题时优先核查条件", "distinctive": True,
            "distinctive_reason": "有明确的个人优先次序", **changes}


def test_three_tests_downgrade_repeated_scene_and_discard_unfounded_candidate():
    good = candidate()
    repeated = candidate(name="同例换名字", scenarios=[{"domain": "工作", "evidence": [1]}, {"domain": "生活", "evidence": [1]}])
    empty = candidate(name="无依据", scenarios=[], generative=False, distinctive=False)
    synthesis = {"candidates": [good, repeated, empty], "heuristics": [], "expression": [], "values": [], "tensions": [], "lineage": [], "unknowns": []}
    selected = select_framework(synthesis)
    assert [s["action"] for s in selected["selection"]] == ["model", "heuristic", "discard"]
    assert len(selected["models"]) == 1 and len(selected["heuristics"]) == 1
    anonymous = select_framework(synthesis, summary_only=True)
    assert anonymous["models"] == anonymous["heuristics"] == []


def test_research_anchors_keep_one_strong_direct_finding_per_dimension():
    weak = {**claim([1], "推断条目"), "source_kind": "inference", "inferred": True, "note": "样本有限"}
    direct = {**claim([2, 3], "直接事实"), "source_kind": "direct", "confidence": .9}
    lower = {**claim([4], "较低置信直接事实"), "source_kind": "direct", "confidence": .6}
    reported = {**claim([5], "转述事实"), "source_kind": "reported", "inferred": True, "note": "未经独立核实"}
    research = [
        {"dimension": "身份", "findings": [weak, lower, direct], "contradictions": [], "gaps": []},
        {"dimension": "他者", "findings": [weak, reported], "contradictions": [], "gaps": []},
    ]

    anchors = select_research_anchors(research)

    assert [(x["dimension"], x["value"]) for x in anchors] == [
        ("身份", "直接事实"),
        ("他者", "转述事实"),
    ]
    assert anchors[0]["evidence"] == [2, 3]


def test_synthesis_context_bounds_each_research_dimension_without_dropping_categories():
    def item(index):
        return {
            **claim([index + 1], ("具体研究结论" + str(index)) * 40),
            "source_kind": "direct",
        }

    research = [{
        "dimension": label,
        "findings": [item(index) for index in range(12)],
        "contradictions": [item(index + 20) for index in range(8)],
        "gaps": [("信息缺口" + str(index)) * 40 for index in range(10)],
    } for _, label in DIMENSIONS]

    context = synthesis_context(
        {"expression_statistics": {}, "summary_only": False}, research, ["修复建议" * 100]
    )

    assert all(len(x["findings"]) >= 3 for x in context["research"])
    assert all(1 <= len(x["contradictions"]) <= 1 for x in context["research"])
    assert all(1 <= len(x["gaps"]) <= 2 for x in context["research"])
    assert estimate_tokens(context["research"]) <= 11_000


def test_synthesis_context_uses_later_research_when_budget_allows():
    research = [{"dimension": label, "findings": [
        {**claim([index + 1], f"虚构观察 {index}"), "source_kind": "direct"}
        for index in range(8)], "contradictions": [], "gaps": []}
        for _, label in DIMENSIONS]

    context = synthesis_context({"expression_statistics": {}, "summary_only": False}, research, [])

    assert all(len(dimension["findings"]) > 3 for dimension in context["research"])
    assert all(any(item["value"] == "虚构观察 7" for item in dimension["findings"])
               for dimension in context["research"])
    assert estimate_tokens(context["research"]) <= 9_000


def test_synthesis_keeps_all_six_dimensions_when_research_fits_modest_budget():
    research = [{"dimension": label, "findings": [{
        **claim([index + offset for offset in range(4)], "虚构" + str(index) + "甲" * 50),
        "source_kind": "direct", "note": "限制" + "乙" * 40,
    } for index in range(10)], "contradictions": [], "gaps": []} for _, label in DIMENSIONS]

    context = synthesis_context({"expression_statistics": {}, "summary_only": False}, research, [])

    assert all(len(dimension["findings"]) == 10 for dimension in context["research"])
    assert estimate_tokens(context["research"]) <= 11_000


def test_synthesis_retry_receives_failed_model_coverage_before_general_suggestions():
    tested = {"improvements": [f"一般建议 {i}" for i in range(8)], "checks": [
        {"id": "model-coverage", "passed": False, "reason": "1 个模型通过三重检验；标准范围3–7，缺少时诚实降级。"},
        {"id": "known-coverage", "passed": True, "reason": "已通过"},
    ]}
    format_result = {"checks": [{"name": "心智模型数量", "passed": False}]}

    feedback = synthesis_feedback(tested, format_result)
    context = synthesis_context({"expression_statistics": {}, "summary_only": False}, [], feedback)

    assert any("模型" in item and "1" in item for item in context["feedback"])
    assert all("已通过" not in item for item in context["feedback"])
    assert any("一般建议" in item for item in context["feedback"])


def test_synthesis_retry_preserves_all_blocking_reasons_before_general_advice():
    reasons = ["模型覆盖不足 1/3", "已知测试缺失 1/3", "一手来源不足 2/6", "张力证据不足 0/2"]
    tested = {"checks": [{"id": f"gate-{index}", "passed": False, "reason": reason}
                         for index, reason in enumerate(reasons)],
              "improvements": ["一般建议：精简措辞"] * 6}
    context = synthesis_context(
        {"expression_statistics": {}, "summary_only": False}, [],
        synthesis_feedback(tested, {"checks": []}),
    )

    assert all(reason in context["feedback"] for reason in reasons)
    assert context["feedback"][:4] == reasons
    assert estimate_tokens(context["feedback"]) <= 600


def test_distributed_app_uses_bundled_nuwa_without_local_skill(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    skill = load_nuwa_skill()
    assert skill["source"] == "bundled"
    assert "name: huashu-nuwa" in skill["documents"]["SKILL.md"]
    assert "三重验证" in skill["documents"]["references/extraction-framework.md"]
    assert "角色扮演规则" in skill["documents"]["references/skill-template.md"]


async def test_full_nuwa_skill_resolves_every_markdown_citation_from_portable_evidence(app, imported, model):
    cid, _ = imported
    state = app.state
    first_target = state.db.one(
        "SELECT id FROM messages WHERE sender='them' AND session_id IN "
        "(SELECT id FROM sessions WHERE contact_id=?) ORDER BY sequence LIMIT 1",
        (cid,),
    )
    state.db.execute(
        "UPDATE messages SET text=text || ? WHERE id=?",
        ("甲" * 2_000, first_target["id"]),
    )
    def bounded_provider(request):
        response = model(request)
        body = response.json()
        stage = model.calls[-1][0]
        document = json.loads(body["choices"][0]["message"]["content"])
        if stage == "FullMap":
            for finding in document["findings"]:
                finding["value"] = finding["value"][:600]
                finding["quote"] = finding["quote"][:800]
        elif stage == "Quotes":
            for quote in document["quotes"]:
                quote["text"] = quote["text"][:800]
        body["choices"][0]["message"]["content"] = json.dumps(document, ensure_ascii=False)
        return httpx.Response(200, json=body)
    state.llm.transport = httpx.MockTransport(bounded_provider)
    await finish(state, state.jobs.create("distill", {
        "contact_id": cid,
        "consent": True,
        "token_limit": 2_000_000,
        "mode": "full",
        "send_raw": True,
    }))
    root = active_dir(state.db, cid)
    citations = set()
    for relative in REQUIRED_CANONICAL_FILES:
        citations.update(citation_ids((root / relative).read_text(encoding="utf-8")))
    packet = read_json(root / "skill/references/evidence.json")
    messages = {message["id"]: message for message in packet["evidence_messages"]}

    assert citations
    assert citations <= messages.keys()
    for evidence_id in citations:
        message = messages[evidence_id]
        assert {"id", "sequence", "sender", "ts", "text"} <= message.keys()
        assert "fragment_offset" not in message and "source_characters" not in message


async def test_copied_canonical_skill_tree_needs_no_private_database(app, imported, model, tmp_path):
    cid, _ = imported
    state = app.state
    await finish(state, state.jobs.create("distill", {
        "contact_id": cid,
        "consent": True,
        "token_limit": 2_000_000,
        "mode": "full",
        "send_raw": True,
    }))
    source = active_dir(state.db, cid)
    copied = tmp_path / "portable"
    shutil.copytree(source / "skill", copied / "skill")
    packet = read_json(copied / "skill/references/evidence.json")
    quality = read_json(copied / "skill/references/skill-quality.json")
    report = read_json(copied / "skill/references/nuwa-report.json")

    assert quality is not None and report is not None
    result = validate_canonical_skill(
        copied,
        packet["evidence_messages"],
        quality,
        report,
    )
    assert result["gates"]["canonical_files"] is True
    assert result["gates"]["evidence_valid"] is True
    assert result["gates"]["nuwa_quality"] is True
    assert report["provenance"]["prompts"]
    assert report["validation"]["skill_sha256"] == hashlib.sha256(
        (copied / "skill/SKILL.md").read_bytes()
    ).hexdigest()


async def test_research_artifacts_and_blind_independent_validation(app, imported, model):
    cid, _ = imported
    s = app.state
    await finish(s, s.jobs.create("distill", {"contact_id": cid, "consent": True, "token_limit": 2000000}))
    root = active_dir(s.db, cid)
    report = read_json(root / "nuwa_report.json")
    assert report["status"] == "passed" and report["repair_rounds"] == 0
    calls = [(stage, context) for stage, context, _ in model.calls]
    research = [ctx for stage, ctx in calls if stage == "NuwaResearch"]
    assert {ctx["file"] for ctx in research} == {d[0] for d in DIMENSIONS}
    assert len(research) == 6
    for ctx in research:
        targets = {m["id"] for m in ctx["evidence_messages"] if m["sender"] == "them"}
        assert targets and any(set(ob["evidence"]) <= targets for ob in ctx["observations"])
    for stage, ctx in calls:
        if stage == "NuwaSynthesis":
            assert set(ctx) == {"research", "known_source_messages", "expression_statistics", "summary_only", "feedback"}
            assert "observations" not in ctx and "evidence_messages" not in ctx
            research_ids = {
                evidence_id
                for dimension in ctx["research"]
                for field in ("findings", "contradictions")
                for item in dimension[field]
                for evidence_id in item["evidence"]
            }
            assert research_ids
        if stage == "NuwaResponses":
            assert set(ctx) == {"skill_markdown", "questions"}
            assert all(set(q) == {"id", "question"} for q in ctx["questions"])
        if stage == "NuwaEvaluation":
            assert ctx["evidence_messages"] and len(ctx["plan"]["known"]) == 3
    for stage, _, body in model.calls:
        if stage.startswith("Nuwa") and stage != "NuwaResponses":
            instruction = body["messages"][0]
            assert instruction["role"] == "system"
            assert all(text in instruction["content"] for text in load_nuwa_skill()["documents"].values())
            assert all(name in instruction["content"] for name in DOCUMENTS)
        elif stage == "NuwaResponses":
            assert len(body["messages"]) == 1 and body["messages"][0]["role"] == "user"
    assert report["provenance"]["sources"]["delivery"] == "system_message"
    assert set(report["checkpoints"]) == {"research", "synthesis", "validation"}
    assert {r["perspective"] for r in report["refinement"]["reviews"]} == {"optimizer", "creator"}
    assert report["validation"]["skill_sha256"] == hashlib.sha256((root / "skill/SKILL.md").read_bytes()).hexdigest()
    skill_markdown = (root / "skill/SKILL.md").read_text(encoding="utf-8")
    assert "## 研究事实锚点" in skill_markdown
    assert all(label in skill_markdown for _, label in DIMENSIONS)
    for filename, _ in DIMENSIONS:
        text = (root / "skill/references/research" / filename).read_text(encoding="utf-8")
        assert "信息缺口" in text and "evidence:" in text
    assert (root / "skill/references/evidence.json").is_file()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        result = (await client.post(f"/api/contacts/{cid}/skill/quality-check")).json()["data"]
        assert result["semantic_passed"]
        with (root / "skill/SKILL.md").open("a", encoding="utf-8") as file:
            file.write("\n手动改动后的版本\n")
        result = (await client.post(f"/api/contacts/{cid}/skill/quality-check")).json()["data"]
        assert result["nuwa_status"] == "stale" and not result["semantic_passed"]


async def test_optional_human_checkpoints_resume_without_repeating_completed_roles(app, imported, model):
    cid, _ = imported
    s = app.state
    job = s.jobs.create("distill", {"contact_id": cid, "consent": True, "token_limit": 2000000, "nuwa_review": True})
    await s.jobs.tasks[job["id"]]
    for checkpoint in ("research", "synthesis", "validation"):
        paused = s.jobs.get(job["id"])
        assert paused["status"] == "paused" and paused["payload"]["nuwa_pending"] == checkpoint
        assert checkpoint in paused["result"]["nuwa"]["checkpoints"]
        assert not s.db.one("SELECT version FROM personas WHERE contact_id=?", (cid,))
        before = len(model.calls)
        await s.jobs.startup()
        assert len(model.calls) == before and s.jobs.get(job["id"])["status"] == "paused"
        resumed = s.jobs.resume(job["id"])
        await s.jobs.tasks[resumed["id"]]
    assert s.jobs.get(job["id"])["status"] == "succeeded"
    assert sum(stage == "NuwaResearch" for stage, _, _ in model.calls) == 6
    assert sum(stage == "NuwaSynthesis" for stage, _, _ in model.calls) == 1
    assert sum(stage == "NuwaRefinement" for stage, _, _ in model.calls) == 2


async def test_local_rebuild_cannot_inherit_validation_for_changed_character(app, imported, model):
    cid, _ = imported
    s = app.state
    await finish(s, s.jobs.create("distill", {
        "contact_id": cid,
        "consent": True,
        "token_limit": 2000000,
        "mode": "full",
        "send_raw": True,
    }))
    source = active_dir(s.db, cid)
    original_report = (source / "nuwa_report.json").read_bytes()
    skill = read_json(source / "skill_model.json")
    skill["heuristics"][0]["value"] = "本地编辑的观点尚未经过人物测试。"
    write_json(source / "skill_model.json", skill)
    calls = len(model.calls)
    await finish(s, s.jobs.create("distill", {"contact_id": cid, "skill_only": True, "local_only": True, "base_version": 1}))
    rebuilt = active_dir(s.db, cid)
    assert len(model.calls) == calls
    assert "本地编辑的观点" in (rebuilt / "skill/SKILL.md").read_text(encoding="utf-8")
    assert read_json(rebuilt / "skill_quality.json")["semantic_passed"] is False
    assert read_json(rebuilt / "nuwa_report.json")["status"] == "stale"
    assert read_json(rebuilt / "skill/references/nuwa-report.json")["status"] == "stale"
    assert read_json(rebuilt / "skill/references/skill-quality.json")["semantic_passed"] is False
    assert read_json(rebuilt / "metadata.json")["complete"] is False
    assert read_json(rebuilt / "metadata.json")["complete_eligible"] is False
    assert read_json(rebuilt / "distill_manifest.json")["complete"] is False
    assert read_json(rebuilt / "distill_manifest.json")["gates"]["skill_only_revalidated"] is False
    assert read_json(rebuilt / "distill_manifest.json")["nuwa"]["status"] == "stale"
    assert (source / "nuwa_report.json").read_bytes() == original_report


async def test_research_interruption_reuses_each_saved_dimension(app, imported, model, monkeypatch):
    cid, _ = imported
    s = app.state
    original = s.llm.call
    async def stop(stage, context, *args, **kwargs):
        if stage == "nuwa_research" and context["file"].startswith("03-"):
            raise AppError("TOKEN_BUDGET_EXCEEDED", "模拟阶段预算耗尽")
        return await original(stage, context, *args, **kwargs)
    monkeypatch.setattr(s.llm, "call", stop)
    job = s.jobs.create("distill", {"contact_id": cid, "consent": True, "token_limit": 2000000})
    await s.jobs.tasks[job["id"]]
    assert s.jobs.get(job["id"])["status"] == "failed"
    root = next((s.db.root / "people").glob("*/versions/v1"))
    saved = {p.name: p.read_bytes() for p in (root / "nuwa").glob("0*.json")}
    assert saved
    seen = len(model.calls)
    monkeypatch.setattr(s.llm, "call", original)
    await finish(s, s.jobs.resume(job["id"]))
    assert all((root / "nuwa" / name).read_bytes() == data for name, data in saved.items())
    new_files = {ctx["file"].replace(".md", ".json") for stage, ctx, _ in model.calls[seen:] if stage == "NuwaResearch"}
    assert not new_files & saved.keys()
    assert not any(stage in ("Chunk", "Persona", "Radar") for stage, _, _ in model.calls[seen:])


async def test_semantic_failures_stop_after_two_repairs_and_format_recheck_preserves_them(app, imported, model):
    cid, _ = imported
    s = app.state
    def failing(request):
        response = model(request)
        body = response.json()
        output = json.loads(body["choices"][0]["message"]["content"])
        if "checks" in output:
            output["checks"][0].update(passed=False, reason="回答与实际立场相反，必须保留失败")
            output["improvements"] = ["重审证据而非改写真实立场"]
        body["choices"][0]["message"]["content"] = json.dumps(output, ensure_ascii=False)
        return httpx.Response(200, json=body)
    s.llm.transport = httpx.MockTransport(failing)
    await finish(s, s.jobs.create("distill", {"contact_id": cid, "consent": True, "token_limit": 2000000}))
    root = active_dir(s.db, cid)
    report = read_json(root / "nuwa_report.json")
    assert report["repair_rounds"] == 2 and report["status"] == "needs_review"
    assert sum(stage == "NuwaSynthesis" for stage, _, _ in model.calls) == 3
    assert read_json(root / "skill_quality.json")["passed"]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
        quality = (await client.post(f"/api/contacts/{cid}/skill/quality-check")).json()["data"]
        assert quality["passed"] and not quality["semantic_passed"]
        assert any(not c["passed"] for c in quality["validation"])


async def test_third_synthesis_length_gets_one_compact_full_regeneration(app, imported, model):
    cid, _ = imported
    state = app.state
    synthesis_calls = 0
    evaluation_calls = 0

    def provider(request):
        nonlocal synthesis_calls, evaluation_calls
        response = model(request)
        body = response.json()
        stage, _, sent = model.calls[-1]
        if stage == "NuwaEvaluation":
            evaluation_calls += 1
            if evaluation_calls <= 2:
                output = json.loads(body["choices"][0]["message"]["content"])
                output["checks"][0].update(passed=False, reason="模拟前两轮失败以进入第三轮")
                output["improvements"] = ["只保留证据充分且互不重复的条目"]
                body["choices"][0]["message"]["content"] = json.dumps(output, ensure_ascii=False)
        if stage == "NuwaSynthesis":
            synthesis_calls += 1
            if synthesis_calls == 3:
                body["choices"][0]["finish_reason"] = "length"
                body["usage"] = {
                    "prompt_tokens": 20_000,
                    "completion_tokens": 8_192,
                    "total_tokens": 28_192,
                    "completion_tokens_details": {"reasoning_tokens": 6_982},
                }
            if synthesis_calls == 4:
                retry = sent["messages"][-1]
                assert retry["role"] == "user"
                assert "从头完整重生成" in retry["content"]
                assert "不要续写或修补截断内容" in retry["content"]
                assert "candidates 不超过3项" in retry["content"]
                assert "30个中文字符以内" in retry["content"]
                assert len(sent["messages"]) == 2
                assert "5–10启发式" not in retry["content"]
                assert sent["max_tokens"] == 8_192
        return httpx.Response(200, json=body)

    state.config.update({"llm": {"max_tokens": 8_192}})
    state.llm.transport = httpx.MockTransport(provider)
    await finish(state, state.jobs.create("distill", {
        "contact_id": cid,
        "consent": True,
        "token_limit": 2_000_000,
        "mode": "full",
        "send_raw": True,
    }))

    assert synthesis_calls == 4
    target = active_dir(state.db, cid)
    synthesis = read_json(target / "nuwa/synthesis-2.json")
    assert synthesis is not None
    assert set(synthesis["candidates"][0]["evidence"])


async def test_summary_mode_delivers_honest_degraded_framework(app, imported, model):
    cid, _ = imported
    s = app.state
    s.config.update({"privacy": {"summary_only": True}})
    await finish(s, s.jobs.create("distill", {"contact_id": cid, "consent": True, "token_limit": 2000000}))
    root = active_dir(s.db, cid)
    report = read_json(root / "nuwa_report.json")
    assert report["status"] == "degraded" and report["models"] == report["heuristics"] == 0
    assert report["validation"]["plan"]["known"] == [] and report["repair_rounds"] == 0
    sent = json.dumps([context for _, context, _ in model.calls], ensure_ascii=False)
    assert "林间" not in sent and "窗边的橘子" not in sent


async def test_refinement_is_integrated_retested_and_reverted_on_regression(app, imported, model):
    cid, _ = imported
    s = app.state
    def refine(request):
        response = model(request)
        body = response.json()
        output = json.loads(body["choices"][0]["message"]["content"])
        stage, context, _ = model.calls[-1]
        if stage == "NuwaRefinement":
            output["suggestions"] = [{"section": "protocol", "text": "先复核日期再解释变化。", "reason": "避免混淆时序"}]
        if stage == "NuwaEvaluation" and "先复核日期再解释变化" in next(c for st, c, _ in reversed(model.calls) if st == "NuwaResponses")["skill_markdown"]:
            output["checks"][0].update(passed=False, reason="模拟精炼后回归")
        body["choices"][0]["message"]["content"] = json.dumps(output, ensure_ascii=False)
        return httpx.Response(200, json=body)
    s.llm.transport = httpx.MockTransport(refine)
    await finish(s, s.jobs.create("distill", {"contact_id": cid, "consent": True, "token_limit": 2000000}))
    root = active_dir(s.db, cid)
    report = read_json(root / "nuwa_report.json")
    assert sum(stage == "NuwaIntegration" for stage, _, _ in model.calls) == 1
    assert sum(stage == "NuwaEvaluation" for stage, _, _ in model.calls) == 2
    assert report["refinement"]["rejected"] and not report["refinement"]["applied"]
    assert "先复核日期再解释变化" not in (root / "skill/SKILL.md").read_text(encoding="utf-8")
