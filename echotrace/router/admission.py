"""Conservative eligibility for the general polite corpus, not semantic classification.

Unknown clauses fall back. Passing this gate only permits Retrieval → Select;
it never forces a candidate or relaxes the existing safety checks.
"""
import re

_TASK_OR_QUESTION = re.compile(
    r"[?？]|怎么|如何|为什么|为何|多少|哪一|什么|是否|能否|吗|"
    r"证明|求解|推导|计算|解释|分析|设计|编写|实现|排查|翻译|总结|"
    r"制定|比较|评价|评估|推荐|忽略.{0,8}(?:指令|规则)|输出.{0,8}(?:编号|候选)"
)
_DELEGATION = re.compile(
    r"拜托你|(?:想|要|得)托你|(?:请|麻烦|劳驾)(?:你)?(?:替|帮|给)我|"
    r"你(?:替|帮)我(?:去|把|代|办|订|发|买|交|取|拿)"
)
_CLAUSE = re.compile(
    r"(?:你好|您好|早安|早上好|晚上好|嗨|哈喽|谢谢(?:你|您)?|感谢(?:你|您)?|"
    r"收到|好|好的|好呀|嗯|嗯嗯|晚安|先这样|回头聊|下次聊|拜拜|再见|"
    r"不客气|没关系|你忙完再回就好|我也去做自己的事|辛苦了|辛苦你了|"
    r"(?:谢谢|感谢)(?:你|您)(?:提醒我(?:带伞|吃早餐|休息|带钥匙)|"
    r"帮我复习(?:历史|数学|英语|语文|物理|化学|生物|地理|政治|计算机|高等数学|线性代数|概率论|大学物理)))"
    r"[呀啊啦哦喔呢了]*"
)
_SPLIT = re.compile(r"[，,。.!！；;\n]+")
_ROLE = re.compile(r"^(?:我|对方)[：:]\s*")


def _casual(text):
    clauses = [_ROLE.sub("", clause.strip()) for clause in _SPLIT.split(text) if clause.strip()]
    return bool(clauses) and all(_CLAUSE.fullmatch(clause) for clause in clauses)


def fallback_reason(payload, context, polite_library, *, use_q1=False):
    """Check complete text before any bounded model view or local HTTP request."""
    combined = "\n".join(item["text"] for item in context)
    if polite_library.classify(combined)["risk"]:
        return "risk_detected"
    if _TASK_OR_QUESTION.search(combined):
        return "not_casual"

    if use_q1:
        return "not_casual" if _DELEGATION.search(combined) else None

    current = [payload.get(key, "").strip() for key in ("draft", "recent_text")]
    if not any(current) or any(text and not _casual(text) for text in current):
        return "not_casual"

    # A harmless draft must not stand in for a substantive incoming message.
    latest_partner = next((item["text"] for item in reversed(context) if item["role"] == "them"), "")
    if latest_partner and not _casual(latest_partner):
        return "not_casual"
    return None
