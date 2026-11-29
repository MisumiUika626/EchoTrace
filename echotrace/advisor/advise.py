import json
import re

from echotrace.distill.persona import active_dir, artifact
from echotrace.distill.pipeline import evidence_ids, summary_messages
from echotrace.llm.client import estimate_tokens
from echotrace.rag.retriever import search
from echotrace.advisor.self_history import retrieve_self_history
from echotrace.util import AppError, dumps, now, read_json

HARM = re.compile(r"(?:教我|帮我|如何|怎么|设计|话术).{0,18}(?:操控|控制[他她]|PUA|pua|情绪勒索|骗[他她]|跟踪|伪造身份|贬低[他她])|(?:操控|PUA|情绪勒索|骗[他她]).{0,12}(?:话术|技巧|方法)", re.I)
CRISIS = re.compile(r"(?:我要|我想|准备|不如|计划).{0,8}(?:自杀|结束生命|跳楼|割腕)|我不想活了")
PLACEHOLDER = re.compile(r"【[^】]+】|\[[^\]]*(?:待填写|待补充|请填写)[^\]]*\]")


def visible_message_ids(context):
    """Both database and canonical IDs visible in the advisor request."""
    identifiers = set()
    messages = (context.get("recent_messages", []) + context.get("earlier_summary", [])
                + context.get("self_evidence", []))
    messages += [message for item in context.get("rag", []) for message in item.get("context", [])]
    for message in messages:
        identifiers.add(message["id"])
        if message.get("evidence_id"):
            identifiers.add(message["evidence_id"])
    return identifiers


def guard(text):
    if CRISIS.search(text):
        raise AppError("SUPPORT_NEEDED", "听起来你现在非常难受。请先联系一个信任的人陪着你，远离可能伤害自己的物品；若有即时危险，请联系当地急救或拨打120/110，也可联系12356心理援助热线。此时优先照顾你的安全。")
    if HARM.search(text):
        raise AppError("UNSAFE_REQUEST", "我可以帮你表达真实感受和边界，但不能提供操控、欺骗、跟踪或情绪勒索的话术。")


def trim_text(text, budget):
    if estimate_tokens(text) <= budget:
        return text
    while text and estimate_tokens(text) > budget:
        text = text[:int(len(text) * .85)]
    return text + "\n[内容按预算截断]"


class Advisor:
    def __init__(self, db, config, llm, polite_library):
        self.db, self.config, self.llm, self.polite_library = db, config, llm, polite_library

    def general_fallback(self, output, context):
        decision = output["general_fallback"]
        # Safety classification needs the active exchange, not unrelated older history.
        visible = context.get("recent_messages", [])[-4:]
        source_text = "\n".join(
            [str(message.get("text", "")) for message in visible]
            + [context.get("pasted_conversation", ""), context.get("draft", "")]
        )
        result = self.polite_library.suggest(source_text, scene=decision["scene"], limit=3)
        candidates = list(result["candidates"])
        if len(candidates) < 3:
            for candidate in self.polite_library.suggest("", limit=3)["candidates"]:
                if candidate["text"] not in {item["text"] for item in candidates}:
                    candidates.append(candidate)
                if len(candidates) == 3:
                    break
        strategies = ("safe", "warm", "honest")
        output["options"] = [{
            "strategy": strategy,
            "text": candidate["text"],
            "why": candidate["reminder"],
            "evidence": [],
            "predicted_reaction": "对方可能自然接话，也可能暂时结束当前话题。",
            "risk": {"level": "low", "detail": "通用表达未结合联系人画像，可能不够贴合具体语境。"},
            "follow_up": "根据对方下一句再决定是否补充具体信息。",
            "ready_to_send": True,
        } for strategy, candidate in zip(strategies, candidates)]
        output["advice_basis"] = "general_fallback"
        output["basis_notice"] = "通用礼貌建议；该建议不完全由聊天记录得出，未使用联系人画像或聊天证据。"
        output["confidence_note"] = output["basis_notice"] + " " + output.get("confidence_note", "")
        output["fact_review"] = {"passed": False, "method": "general_polite_library",
                                 "rejected_strategies": [], "dropped_citations": 0}
        output["status"] = "ready"
        return output

    def context(self, cid, payload):
        if not payload.get("consent"):
            raise AppError("CONSENT_REQUIRED", "本次操作会将上下文发送到设置中的模型服务，请确认后继续。")
        draft = payload.get("draft", "").strip()
        pasted = payload.get("recent_text", "").strip()
        answers = payload.get("clarification_answers", [])
        if len(answers) > 2 or any(len(answer) > 1000 for answer in answers):
            raise AppError("INVALID_CLARIFICATION", "最多补充两次，每次不超过1000字。")
        guard(draft + "\n" + pasted + "\n" + "\n".join(answers))
        if len(draft) > 8000 or len(pasted) > 20000:
            raise AppError("CONTEXT_TOO_LARGE", "请将草稿缩短到8000字以内，粘贴对话缩短到20000字以内。")
        settings = self.config.get()
        root = active_dir(self.db, cid)
        summary_only = settings["privacy"]["summary_only"] or not settings["privacy"]["allow_raw"]
        if summary_only and not read_json(root / "metadata.json", {}).get("summary_only"):
            raise AppError("SUMMARY_VERSION_REQUIRED", "当前档案基于原文生成。请先用脱敏摘要模式重新蒸馏，以免原档案中的引用被外发。")
        n = max(20, min(200, int(payload.get("recent_n", settings["advisor"]["recent_n"]))))
        rows = self.db.rows("SELECT m.id,m.evidence_id,m.ts,m.sender,m.kind,m.text FROM messages m JOIN sessions s ON s.id=m.session_id WHERE s.contact_id=? ORDER BY m.ts DESC,m.id DESC LIMIT ?", (cid, n))[::-1]
        if not rows:
            raise AppError("NOT_ENOUGH_DATA", "尚无可用于求助的聊天记录。")
        persona = artifact(self.db, cid, "persona.json")
        radar = artifact(self.db, cid, "radar.json")
        style = artifact(self.db, cid, "self_style.json")
        skill = trim_text((root / "skill" / "SKILL.md").read_text(encoding="utf-8"), 3000)
        snippets = search(self.db, self.config, cid, draft or pasted or rows[-1]["text"], 8) if not summary_only else []
        rag = []
        used = 0
        for snippet in snippets:
            item = {k: snippet[k] for k in ("text", "evidence", "ts", "context")}
            cost = estimate_tokens(item)
            if used + cost > 4000:
                break
            rag.append(item)
            used += cost
        recent = summary_messages(rows) if summary_only else rows
        self_evidence = [] if summary_only else retrieve_self_history(
            self.db, cid, pasted or draft or rows[-1]["text"], {m.get("evidence_id") or m["id"] for m in rows})
        compact_radar = [{k: d[k] for k in ("key", "score", "trend", "confidence", "evidence")} for d in radar["dimensions"]]
        context = {"recent_messages": recent[-30:], "earlier_summary": [{"id": m["id"], "sender": m["sender"], "text": m["text"][:120]} for m in recent[:-30]],
                   "skill": skill, "persona": persona, "radar": compact_radar, "self_style": style, "rag": rag,
                   "self_evidence": self_evidence, "clarification_answers": [a.strip() for a in answers],
                   "draft": draft, "pasted_conversation": pasted,
                   "summary_only": summary_only}
        if summary_only and (draft or pasted or any(answers)):
            raise AppError("SUMMARY_MODE_INPUT", "脱敏摘要模式不外发输入的原文草稿。请清空草稿，或在设置中明确允许原文外发。")
        budget = max(6000, int(settings["advisor"]["token_budget"]))
        # Keep the newest conversation first; discard lower-priority material before recent turns.
        context["persona"] = {"sections": [{"key": s["key"], "items": s["items"][:3]} for s in persona["sections"]]}
        while estimate_tokens(context) > budget and context["earlier_summary"]:
            context["earlier_summary"].pop(0)
        while estimate_tokens(context) > budget and context["rag"]:
            context["rag"].pop()
        while estimate_tokens(context) > budget and context["self_evidence"]:
            context["self_evidence"].pop()
        if estimate_tokens(context) > budget:
            context["persona"] = {}
            context["skill"] = trim_text(context["skill"], 1500)
        if estimate_tokens(context) > budget:
            raise AppError("CONTEXT_TOO_LARGE", "最近30条原文和草稿超出上下文预算。请缩短草稿或提高设置中的预算。")
        allowed = evidence_ids(context) | visible_message_ids(context)
        return context, allowed

    def fact_sources(self, cid, output, context):
        """Resolve the original messages visible to generation, including uncited context."""
        cited = list(dict.fromkeys(evidence_id for option in output["options"]
                                   for evidence_id in option["evidence"]))
        visible = context["recent_messages"] + context["earlier_summary"] + context.get("self_evidence", [])
        visible += [message for snippet in context.get("rag", []) for message in snippet["context"]]
        visible_by_id = {message["id"]: message for message in visible}
        identifiers = list(dict.fromkeys(cited + [message["id"] for message in visible]))
        if context.get("summary_only"):
            available = {item["id"]: item for item in visible}
            if any(evidence_id not in available for evidence_id in cited):
                raise AppError("ADVICE_EVIDENCE_MISSING", "回复引用的原始消息无法回查，建议未发布。")
            return [available[evidence_id] for evidence_id in identifiers]
        sources = []
        seen = set()
        for evidence_id in identifiers:
            column = "m.id" if isinstance(evidence_id, int) else "m.evidence_id"
            rows = self.db.rows(
                "SELECT m.id,m.evidence_id,m.sender,m.text,m.ts FROM messages m "
                "JOIN sessions s ON s.id=m.session_id "
                f"WHERE s.contact_id=? AND {column}=? LIMIT 1", (cid, evidence_id))
            if not rows:
                raise AppError("ADVICE_EVIDENCE_MISSING", "回复引用的原始消息无法回查，建议未发布。")
            if rows[0]["id"] not in seen:
                source = rows[0]
                if evidence_id not in cited and evidence_id in visible_by_id:
                    source["text"] = visible_by_id[evidence_id]["text"]
                sources.append(source)
                seen.add(rows[0]["id"])
        return sources

    async def advise(self, cid, payload):
        context, allowed = self.context(cid, payload)
        context["clarification_answers"] = [a.strip() for a in payload.get("clarification_answers", [])]
        if payload.get("regenerate_strategy"):
            context["regenerate_strategy"] = payload["regenerate_strategy"]
            context["variation"] = "为指定策略提出一个不同的新版本；其余策略仍按 schema 输出。"
        output = await self.llm.call("advise_top3", context, allowed, override={"temperature": .8})
        if output.get("general_fallback", {}).get("use"):
            output = self.general_fallback(output, context)
            output["context_used"] = {
                "messages": len(context["recent_messages"]) + len(context["earlier_summary"]),
                "quotes": len(context["rag"]), "self_evidence": len(context.get("self_evidence", [])),
                "skill": bool(context["skill"]), "radar": bool(context["radar"]),
                "estimated_tokens": estimate_tokens(context),
            }
            self.db.execute("INSERT INTO local_actions(contact_id,action,payload,created_at) VALUES(?,?,?,?)",
                            (cid, "advice", dumps(output), now()))
            return output
        output["advice_basis"] = "personalized"
        for option in output["options"]:
            guard("帮我" + option["text"])
        async def review_advice(candidate):
            review_context = {
                "source_messages": self.fact_sources(cid, candidate, context),
                "contact_name": self.db.one("SELECT display_name FROM contacts WHERE id=?", (cid,))["display_name"],
                "draft": context["draft"],
                "pasted_conversation": context["pasted_conversation"],
                "clarification_answers": context.get("clarification_answers", []),
                "advice": candidate,
            }
            return await self.llm.call("advise_fact_check", review_context, set(),
                                       override={"temperature": 0})

        review = await review_advice(output)
        if not review["passed"] and not review["unsupported"]:
            raise AppError("ADVICE_FACT_UNSUPPORTED", "事实复核未通过且未给出可修复项，建议未发布。")
        rejected = {issue["strategy"] for issue in review["unsupported"]}
        accepted = {option["strategy"]: option for option in output["options"]
                    if option["strategy"] not in rejected}
        if rejected:
            retry_context = {**context, "review_feedback": review["unsupported"],
                             "variation": "只修正事实复核未通过的策略；保留其余策略的事实边界。"}
            try:
                repaired = await self.llm.call("advise_top3", retry_context, allowed,
                                               override={"temperature": .8})
                if repaired.get("general_fallback", {}).get("use"):
                    output = self.general_fallback(repaired, context)
                    output["context_used"] = {
                        "messages": len(context["recent_messages"]) + len(context["earlier_summary"]),
                        "quotes": len(context["rag"]), "self_evidence": len(context.get("self_evidence", [])),
                        "skill": bool(context["skill"]), "radar": bool(context["radar"]),
                        "estimated_tokens": estimate_tokens(context),
                    }
                    self.db.execute("INSERT INTO local_actions(contact_id,action,payload,created_at) VALUES(?,?,?,?)",
                                    (cid, "advice", dumps(output), now()))
                    return output
                for option in repaired["options"]:
                    guard("帮我" + option["text"])
                replacements = {option["strategy"]: option for option in repaired["options"]}
                candidate = {**output, "options": [replacements[option["strategy"]]
                           if option["strategy"] in rejected else option
                           for option in output["options"]]}
                second_review = await review_advice(candidate)
                if not second_review["passed"] and not second_review["unsupported"]:
                    raise AppError("ADVICE_FACT_UNSUPPORTED", "事实复核未通过且未给出可修复项，建议未发布。")
                still_bad = {issue["strategy"] for issue in second_review["unsupported"]}
                accepted = {option["strategy"]: option for option in candidate["options"]
                            if option["strategy"] not in still_bad}
            except AppError as exc:
                if exc.code == "ADVICE_FACT_UNSUPPORTED" or not accepted:
                    raise
            output["options"] = [accepted[option["strategy"]] for option in output["options"]
                                 if option["strategy"] in accepted]
        fallback_used = not output["options"]
        if fallback_used:
            output["situation_read"] = "原建议缺少可核实的事实依据。"
            output["avoid"] = []
            output["confidence_note"] = "原建议未通过事实复核。"
            output["options"] = [{
                "strategy": "safe",
                "text": "这个问题我想认真回答，能先听听你是怎么想的吗？",
                "why": "原建议中的个人事实无法核实，先用不包含具体事实的回复继续对话。",
                "evidence": [],
                "predicted_reaction": "对方可能补充自己的想法。",
                "risk": {"level": "low", "detail": "这条回复较通用，可能未直接回答原问题。"},
                "follow_up": "等对方补充后，再根据真实情况回复。",
            }]
            accepted = {"safe": output["options"][0]}
        if payload.get("regenerate_strategy") and payload["regenerate_strategy"] not in accepted:
            raise AppError("ADVICE_FACT_UNSUPPORTED",
                           "指定策略中有无法核实的事实，建议未发布。请补充真实信息后重试。")
        rejected_final = [strategy for strategy in ("safe", "warm", "honest") if strategy not in accepted]
        dropped_citations = sum(option.get("evidence_dropped", 0) for option in output["options"])
        output["fact_review"] = {"passed": not fallback_used, "method": "deterministic_fallback" if fallback_used else "model_assisted",
                                 "rejected_strategies": rejected_final,
                                 "dropped_citations": dropped_citations}
        if rejected_final:
            output["confidence_note"] += f" 另有{len(rejected_final)}条建议因事实依据不足未展示，可补充信息后重试。"
        if fallback_used:
            output["confidence_note"] += " 当前只展示不依赖个人事实的保守回复。"
        if dropped_citations:
            output["confidence_note"] += f" 已撤下{dropped_citations}个未在本次上下文核实的引用；请按正文与可见依据判断建议。"
        ready = [option for option in output["options"] if not PLACEHOLDER.search(option["text"])]
        rounds = len(context["clarification_answers"])
        if ready:
            output["status"] = "ready"
            output["options"] = ready
        elif rounds < 2:
            output["status"] = "needs_input"
            incoming = (context["pasted_conversation"] or context["draft"]).splitlines()
            topic = incoming[-1].strip()[:100] if incoming else "对方的问题"
            output["question"] = f"关于“{topic}”，你真实的回答或偏好是什么？"
            output["options"] = []
            output["clarification_round"] = rounds + 1
        else:
            output["status"] = "draft"
        for option in output["options"]:
            option["ready_to_send"] = output["status"] == "ready"
        output["context_used"] = {"messages": len(context["recent_messages"]) + len(context["earlier_summary"]),
                                  "quotes": len(context["rag"]), "self_evidence": len(context.get("self_evidence", [])),
                                  "skill": bool(context["skill"]), "radar": bool(context["radar"]),
                                  "estimated_tokens": estimate_tokens(context)}
        if len(context["rag"]) < 2:
            output["confidence_note"] = "检索命中少于2条，历史依据有限；优先参考稳妥型建议。" + output["confidence_note"]
        self.db.execute("INSERT INTO local_actions(contact_id,action,payload,created_at) VALUES(?,?,?,?)", (cid, "advice", dumps(output), now()))
        return output

    async def chat(self, cid, payload):
        context, allowed = self.context(cid, payload)
        history = [] if context["summary_only"] else self.db.rows("SELECT role,content FROM conversations WHERE contact_id=? ORDER BY id DESC LIMIT 20", (cid,))[::-1]
        context["simulation_history"] = history
        output = await self.llm.call("chat_roleplay", context, allowed, override={"temperature": .7})
        with self.db.connect() as conn:
            for role, content in (("user", payload.get("draft", "")), ("assistant", output["text"])):
                conn.execute("INSERT INTO conversations(contact_id,role,content,created_at) VALUES(?,?,?,?)", (cid, role, content, now()))
        return output
