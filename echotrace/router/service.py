import re
from time import perf_counter

from echotrace.advisor.advise import guard
from echotrace.llm.usage import collect_usage
from echotrace.util import AppError, dumps, now

from .admission import fallback_reason
from .ollama import RouterLocalError
from .q1 import Q1Classifier


class ReplyRouter:
    def __init__(self, db, config, polite_library, ollama, retriever):
        self.db = db
        self.config = config
        self.polite_library = polite_library
        self.ollama = ollama
        self.retriever = retriever
        self.q1 = Q1Classifier()

    def _settings(self):
        settings = self.config.get_offline()["router"]
        self.ollama.settings = dict(settings)
        return settings

    def _recent_context(self, cid, payload, settings, *, bounded=True):
        rows = self.db.rows(
            "SELECT m.sender,m.text FROM messages m JOIN sessions s ON s.id=m.session_id "
            "WHERE s.contact_id=? ORDER BY m.ts DESC,m.id DESC LIMIT ?",
            (cid, settings["recent_messages"]),
        )[::-1]
        context = [{"role": row["sender"], "text": row["text"] or ""}
                   for row in rows]
        if payload.get("recent_text", "").strip():
            context.append({"role": "context", "text": payload["recent_text"].strip()})
        if payload.get("draft", "").strip():
            context.append({"role": "me", "text": payload["draft"].strip()})
        if bounded:
            return [{**item, "text": item["text"][-4000:]} for item in context]
        return context

    async def decide(self, cid, payload):
        settings = self._settings()
        if not payload.get("consent"):
            raise AppError("CONSENT_REQUIRED", "本次操作会将上下文发送到本机 Ollama 服务，请确认后继续。")
        privacy = self.config.get_offline()["privacy"]
        if privacy["summary_only"] or not privacy["allow_raw"]:
            return {"route": "fallback", "reason": "privacy_mode", "candidate_ids": [],
                    "selector_ms": 0.0, "selected": None}
        if not self.db.one("SELECT id FROM contacts WHERE id=?", (cid,)):
            raise AppError("NOT_FOUND", "未找到此联系人。", 404)
        if not settings["enabled"]:
            return {"route": "fallback", "reason": "disabled", "candidate_ids": [],
                    "selector_ms": 0.0, "selected": None}
        guard(payload.get("draft", "") + "\n" + payload.get("recent_text", ""))
        context = self._recent_context(cid, payload, settings, bounded=False)
        use_q1 = settings.get("q1_enabled", False)
        reason = fallback_reason(payload, context, self.polite_library, use_q1=use_q1)
        if reason is None and use_q1:
            reason = await self._q1_fallback_reason(payload, context, settings["timeout"])
        if reason:
            return {"route": "fallback", "reason": reason, "candidate_ids": [],
                    "selector_ms": 0.0, "selected": None}
        context = [{**item, "text": item["text"][-4000:]} for item in context]
        candidates = []
        try:
            candidates = await self.retriever.retrieve("", context, limit=5)
            if not candidates:
                return {"route": "fallback", "reason": "empty_corpus", "candidate_ids": [],
                        "selector_ms": 0.0, "selected": None}
            selector_started = perf_counter()
            choice = await self.ollama.select(context, candidates)
        except RouterLocalError as exc:
            return {"route": "fallback", "reason": exc.reason,
                    "candidate_ids": [item["id"] for item in candidates],
                    "selector_ms": round((perf_counter() - selector_started) * 1000, 3)
                    if candidates else 0.0,
                    "selected": None}
        except Exception:
            return {"route": "fallback", "reason": "retrieval_failed",
                    "candidate_ids": [item["id"] for item in candidates], "selector_ms": 0.0,
                    "selected": None}
        candidate_ids = [candidate["id"] for candidate in candidates]
        return {
            "route": "fast" if choice else "fallback",
            "reason": "selected" if choice else "rejected",
            "candidate_ids": candidate_ids,
            "selector_ms": round((perf_counter() - selector_started) * 1000, 3),
            "selected": candidates[choice - 1] if choice else None,
        }

    async def _q1_fallback_reason(self, payload, context, timeout):
        draft = payload.get("draft", "").strip()
        current = payload.get("recent_text", "").strip()
        # A pasted message is usable only when its speaker and boundary are unambiguous.
        if current:
            if len(current.splitlines()) != 1 or re.match(r"^(?:我|本人)\s*[:：]", current):
                return "q1_no_input"
            current = re.sub(r"^对方\s*[:：]\s*", "", current)
        history = context
        if draft:
            history = history[:-1]
        if payload.get("recent_text", "").strip():
            history = history[:-1]
        elif draft and history and history[-1]["role"] == "them":
            current = history[-1]["text"].strip()
            history = history[:-1]
        if not current:
            return "q1_no_input"
        history = [item for item in history if item["role"] in {"me", "them"}]
        label = await self.q1.classify(history, current, draft, timeout)
        if label is None:
            return "q1_unavailable"
        return None if label in range(5) else "q1_deferred"

    @staticmethod
    def _fast_response(candidate):
        return {
            "status": "ready",
            "situation_read": "当前输入可由本地通用礼貌语料直接承接。",
            "options": [{
                "strategy": "safe",
                "text": candidate["text"],
                "why": candidate["reminder"],
                "evidence": [],
                "predicted_reaction": "对方可能自然接话，也可能暂时结束当前话题。",
                "risk": {"level": "low", "detail": "通用表达未使用人物画像，可能不够贴合具体语境。"},
                "follow_up": "根据对方下一句再决定是否补充具体信息。",
                "ready_to_send": True,
            }],
            "avoid": ["不要把通用表达当作对方的个性化偏好。"],
            "confidence_note": "通用礼貌建议，未使用联系人画像或聊天证据。",
            "general_fallback": {"use": True, "scene": candidate["scene"], "reason": "本地路由命中"},
            "advice_basis": "router_fast_path",
            "basis_notice": "本地通用语料快速路径；未调用云端模型。",
        }

    async def route_or_fallback(self, cid, payload, fallback):
        started = perf_counter()
        decision = {"route": "error", "reason": "router_error", "candidate_ids": [],
                    "selector_ms": 0.0, "selected": None}
        usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "actual": True}
        try:
            privacy = self.config.get_offline()["privacy"]
            bypass_reason = None
            if not payload.get("consent"):
                bypass_reason = "consent_required"
            elif privacy["summary_only"] or not privacy["allow_raw"]:
                bypass_reason = "privacy_mode"
            elif payload.get("clarification_answers"):
                bypass_reason = "clarification"
            elif payload.get("regenerate_strategy"):
                bypass_reason = "regeneration"
            if bypass_reason:
                decision = {"route": "fallback", "reason": bypass_reason, "candidate_ids": [],
                            "selector_ms": 0.0, "selected": None}
                with collect_usage() as collector:
                    try:
                        return await fallback(cid, payload)
                    finally:
                        usage = collector.snapshot()
            decision = await self.decide(cid, payload)
            if decision["route"] == "fast":
                return self._fast_response(decision["selected"])
            with collect_usage() as collector:
                try:
                    return await fallback(cid, payload)
                finally:
                    usage = collector.snapshot()
        finally:
            self._save_metric(cid, decision, usage, (perf_counter() - started) * 1000)

    def _save_metric(self, cid, decision, usage, latency_ms):
        settings = self.config.get_offline()["router"]
        prompt_tokens = usage["prompt_tokens"]
        completion_tokens = usage["completion_tokens"]
        if decision["route"] == "fast":
            cost = 0.0
        elif (usage["actual"] and settings["input_cost_per_million"] is not None
              and settings["output_cost_per_million"] is not None):
            cost = (prompt_tokens * settings["input_cost_per_million"]
                    + completion_tokens * settings["output_cost_per_million"]) / 1_000_000
        else:
            cost = None
        try:
            self.db.execute(
                "INSERT INTO router_metrics(contact_id,route,reason,candidate_ids,selector_ms,cloud_calls,"
                "cloud_prompt_tokens,cloud_completion_tokens,api_cost,latency_ms,created_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (cid, decision["route"], decision["reason"], dumps(decision["candidate_ids"]),
                 decision["selector_ms"], usage["calls"], prompt_tokens, completion_tokens,
                 cost, round(latency_ms, 3), now()),
            )
        except Exception:
            # Metrics must never break the reply path.
            return
