"""A reply's embedded citation is not the sender's own words."""
import json

import pytest

from echotrace.distill.extraction import validate_observations
from echotrace.distill.full_reduce import validate_findings
from echotrace.distill.quotes import validate_quotes


def messages():
    return [{"id": "m000001", "sender": "them", "text": json.dumps({
        "text": "我想先核对时间", "elements": [{"type": "reply", "data": {"content": "我同意立刻出发"}}]
    }, ensure_ascii=False)}]


def test_embedded_reply_cannot_be_promoted_to_subject_quote():
    source = messages()
    with pytest.raises(ValueError):
        validate_quotes({"quotes": [{"text": "我同意立刻出发", "evidence": ["m000001"]}]}, source)
    with pytest.raises(ValueError):
        validate_observations({"observations": [{"quote": "我同意立刻出发", "evidence": ["m000001"],
                                                  "inferred": False}]}, source)
    with pytest.raises(ValueError):
        validate_findings({"findings": [{"evidence": ["m000001"], "source_kind": "direct",
                                         "quote": "我同意立刻出发"}]}, source, {"m000001"})


def test_subject_words_in_structured_message_remain_citable():
    source = messages()
    validate_quotes({"quotes": [{"text": "我想先核对时间", "evidence": ["m000001"]}]}, source)
    validate_observations({"observations": [{"quote": "我想先核对时间", "evidence": ["m000001"],
                                             "inferred": False}]}, source)
    validate_findings({"findings": [{"evidence": ["m000001"], "source_kind": "direct",
                                    "quote": "我想先核对时间"}]}, source, {"m000001"})
