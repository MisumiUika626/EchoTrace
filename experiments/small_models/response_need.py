"""Response-depth policy for the isolated short-corpus experiment, not topic routing."""

import re

RESPONSE_NEEDS = {
    "acknowledge": "接话即可：反应、感叹或共情可以合理接住，没有遗漏明确未满足的求助。",
    "light": "轻量回应：一句有依据的方向、意见、条件性建议或自然追问即可推进。",
    "concrete": "具体帮助：当前明确需要具体结果、步骤、执行或细节；信息不足时先针对性澄清。",
}
FALLBACK_GUIDANCE = (
    "以普通聊天参与者的口吻，优先给简短、自然、足以回应当前需求的内容。"
    "可以只给一个有依据的方向、条件性建议或必要的轻量追问；只有明确需要或继续追问时才展开。"
    "不例行总结、列点、强制追问或长篇疏导。不能漏掉明确尚未满足的求助；"
    "缺少关键材料时先简短澄清。不得编造原因、专业事实、本人经历或承诺，可能/是不是不构成依据。"
)

# Only unmistakable requested deliverables are pre-empted. Questions, subject names,
# advice requests and negative affect are deliberately absent from this gate.
_FRAME = re.compile(
    r"(?:^(?:我想|我需要|你能|你可以)?(?:能不能|能否|可不可以|可以|请|麻烦|帮我|替我|给我)|(?:顺便|接着|再)(?:帮我|给我|替我|把)?)"
)
_ARTIFACT = re.compile(
    r"(?:代码|程序|脚本|函数|接口).{0,8}(?:修好|改好|修复)|能运行的版本|(?:修|改|定位|排查|跑通).{0,18}(?:代码|程序|脚本|函数|接口|编译|报错|测试|bug)|(?:写|生成|实现|补).{0,12}(?:函数|脚本|代码|SQL|正则|测试用例)|(?:算出|计算|算一下).{0,16}(?:结果|数值|电流|电阻|总价)|(?:给出|写出|补全|推导).{0,12}(?:完整.{0,6}证明|推导过程)"
)
_DETAIL = re.compile(
    r"按步骤|分步骤|逐步|详细|具体.{0,8}(?:步骤|分析|处理|安排|方案)|完整.{0,8}(?:证明|方案|步骤)|(?:预算|每天|一共|不超过).{0,12}(?:百|千|元|小时|分钟|天)|预算[一二三四五六七八九十百两0-9]+"
)
_NEGATED = re.compile(r"^(?:先)?(?:不用|不必|不要|别|无需)|不是让你")
_THANKS = re.compile(r"^(?:谢谢|感谢)(?:你|您)(?:刚才|之前)?(?:帮|给|为|替)")
_RESPONDED = re.compile(
    r"修好了|改好了|处理好了|已(?:经)?发|发给你了|补丁.{0,8}发|下面是|结果是|步骤如下|答案如下|完整.{0,6}(?:说明|方案|解法).{0,6}发"
)
_REOPEN = re.compile(
    r"(?:怎么又|又).{0,8}(?:报错|故障|不行|没好|失败|出问题)|还是.{0,10}(?:报错|不行|有错|没好)|仍然.{0,8}(?:不行|有错)|没解决|没看懂|具体改哪|第一步具体|下一步具体"
)
_DEFER = re.compile(
    r"只想吐槽|只是吐槽|不用解决|不用分析|不聊这个|先不弄|先不处理|先放着|不用修了|回头聊|下次聊|先聊到这|改天接着聊|改天再说"
)
_FOLLOWUP = re.compile(r"具体.{0,10}(?:哪一?行|怎么|步骤|做|改|查)|第一步|下一步|展开|写出|列出")


def concrete_request(text):
    """High-precision current request, never a proxy for depth based on topic alone."""
    text = re.sub(r"[“「『].*?[”」』]", "", text)
    clauses = [c.strip() for c in re.split(r"[，,。！!；;\n]", text) if c.strip()]
    for clause in clauses:
        if _NEGATED.search(clause):
            continue
        if _THANKS.search(clause) and not re.search(r"顺便|接着|再帮|再给", clause):
            continue
        if _FRAME.search(clause) and (_ARTIFACT.search(clause) or _DETAIL.search(text)):
            return True
    return False


def pending_help(view):
    """Track only the supplied recent dialogue, not a long-term task/event memory."""
    status = "none"
    source = None
    ever_explicit = False
    for i, message in enumerate(view["messages"]):
        text = message["text"]
        if message["role"] == "them":
            if concrete_request(text):
                status = "pending"
                source = i
                ever_explicit = True
            elif _DEFER.search(text):
                status = "deferred"
            elif ever_explicit and (_REOPEN.search(text) or _FOLLOWUP.search(text)):
                status = "pending"
                source = i
        elif message["role"] == "me" and status == "pending" and _RESPONDED.search(text):
            status = "responded"  # a response was supplied/claimed; not proof that it worked
    latest = next((m["text"] for m in reversed(view["messages"]) if m["role"] == "them"), "")
    source_text = view["messages"][source]["text"] if source is not None else ""

    def grams(text):
        clean = re.sub(r"[^\w\u4e00-\u9fff]", "", text)
        return {clean[j : j + 2] for j in range(len(clean) - 1)} - {
            "怎么",
            "什么",
            "这个",
            "那个",
            "帮我",
            "一下",
            "现在",
            "问题",
            "可以",
        }

    related = len(grams(source_text) & grams(latest)) >= 2
    block = status == "pending" and (
        concrete_request(latest) or bool(_REOPEN.search(latest)) or bool(_FOLLOWUP.search(latest)) or related
    )
    return {
        "status": status,
        "source_index": source,
        "blocks_generic_reply": block,
        "basis": "recent_explicit_request" if ever_explicit else "no_explicit_concrete_request_observed",
    }


def candidate_meets_need(candidate, need, evidence, *, required_step=None):
    """Capability and grounding check; hedging cannot substitute for evidence."""
    if need not in RESPONSE_NEEDS:
        return {"allowed": False, "reason": "unknown_response_need"}
    constraints = candidate.get("constraints", {})
    required = set(constraints.get("requires_evidence", []))
    if not required <= set(evidence):
        return {"allowed": False, "reason": "missing_evidence"}
    if constraints.get("commitment") and "speaker_commitment_confirmed" not in evidence:
        return {"allowed": False, "reason": "unconfirmed_commitment"}
    if constraints.get("adds_personal_fact") and "personal_fact_supported" not in evidence:
        return {"allowed": False, "reason": "unsupported_personal_fact"}
    kind = candidate.get("content_kind", "reaction")
    if kind in {"grounded_direction", "grounded_task_answer", "brief_supported_answer"} and not required:
        return {"allowed": False, "reason": "direction_requires_grounding"}
    if need == "concrete":
        allowed = (kind == "clarifying_question" and required_step == "clarify") or kind == "grounded_task_answer"
    elif need == "light":
        allowed = kind in {"light_advice", "clarifying_question", "grounded_direction", "brief_supported_answer"}
    else:
        allowed = kind in {"reaction", "light_advice", "clarifying_question"}
    return {"allowed": allowed, "reason": "capability_sufficient" if allowed else "insufficient_response_depth"}
